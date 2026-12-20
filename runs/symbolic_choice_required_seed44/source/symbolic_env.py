"""Two hares must communicate private information about a safe feeding site."""
from dataclasses import dataclass
import torch
from torch.nn.functional import one_hot

from config import research, MOVE_OFFSETS
from env import SpeciesObservation
from models import PreyNet


@dataclass(frozen=True)
class SymbolicConfig:
    batch_size:int=256
    device:str='cuda'
    seed:int=42
    task:str='choice'
    geometry:str='none'
    horizon:int=20
    symbols:int=3
    sound_radius:float=10.
    signal_cost:float=0.
    require_message:bool=False
    start_y:int=11

    def __post_init__(self):
        if self.task not in ('choice','maze') or self.geometry not in ('none','bearing','exact'):
            raise ValueError('Unknown symbolic task or geometry')
        if min(self.batch_size,self.horizon)<1 or self.symbols<3 or self.sound_radius<=0:
            raise ValueError('Invalid symbolic configuration')
        if not 8<=self.start_y<=13 or self.symbols>8 or self.horizon<2:
            raise ValueError('Invalid start position, horizon or vocabulary size')

    def network_config(self):
        return research(batch_size=self.batch_size,device=self.device,seed=self.seed,
                        symbols=self.symbols,prey_vision=2)


class SymbolicEnv:
    """A clocked one-message trial. No movement, timing or geometry reveals the cue.

    Sender stays at (7,3), receiver starts at (7,11). Only the sender sees which
    of two identical sites is safe. Phase 0 sends; phase 1 acts on that packet.
    The maze task requires a physical walk to (4,7) or (10,7).
    """
    def __init__(self,c):
        self.config=c
        self.device=torch.device(c.device)
        self.rng=torch.Generator(device=self.device).manual_seed(c.seed)
        self.moves=torch.tensor(MOVE_OFFSETS,device=self.device)
        a=torch.arange(-2,3,device=self.device)
        y,x=torch.meshgrid(a,a,indexing='ij')
        self.offsets=torch.stack((x,y),-1)
        self._rows=torch.arange(c.batch_size,device=self.device)
        self.reset()

    def reset(self):
        b=self.config.batch_size
        self.target=torch.randint(2,(b,),generator=self.rng,device=self.device)
        self.positions=torch.tensor([[7,3],[7,self.config.start_y]],device=self.device).expand(b,-1,-1).clone()
        self.tick=torch.zeros(b,device=self.device,dtype=torch.long)
        self.sent=torch.zeros(b,device=self.device,dtype=torch.long)
        self.prev=torch.zeros((b,2),device=self.device,dtype=torch.long)
        return self.observe()

    def observe(self,mode='normal'):
        c=self.config
        b=c.batch_size
        vision=torch.zeros((b,2,4,5,5),device=self.device)
        # A private cue uses the existing food channel and stays out of listener vision.
        vision[self._rows,0,1,2,1+2*self.target]=1
        points=self.positions[:,:,None,None]+self.offsets
        x,y=points[...,0],points[...,1]
        corridor=((x==7)&(y>=7)&(y<=max(c.start_y,11)))|((y==7)&(x>=4)&(x<=10))
        vision[:,1,0]=~corridor[:,1]
        vision[:,1,1]=((y[:,1]==7)&((x[:,1]==4)|(x[:,1]==10)))
        if c.task=='choice':
            vision[:,1]=0
            vision[:,1,1,2,0]=1
            vision[:,1,1,2,4]=1
        role=torch.tensor([1.,0.],device=self.device).expand(b,2)
        state=torch.cat((one_hot(self.prev,5).float(),
                         one_hot(torch.stack((self.sent,torch.zeros_like(self.sent)),1),c.symbols).float(),
                         torch.stack((role,self.tick[:,None].expand(-1,2)/c.horizon,
                                      torch.ones_like(role)),2)),2)
        packets=torch.zeros((b,2,1,c.symbols+3),device=self.device)
        mask=torch.zeros((b,2,1),device=self.device,dtype=torch.bool)
        symbol=self.sent
        if mode=='swapped':
            symbol=torch.where(symbol==1,2,torch.where(symbol==2,1,symbol))
        elif mode=='permuted':
            symbol=(symbol+1)%c.symbols
        elif mode=='constant':
            symbol=torch.where(symbol!=0,1,0)
        elif mode=='shuffled':
            symbol=torch.randint(1,c.symbols,symbol.shape,device=self.device,generator=self.rng)
        # A message is delivered once, independently of the private context.
        rel=torch.tensor([0.,3.-c.start_y],device=self.device).expand(b,-1)
        distance=rel.norm(dim=-1)
        heard=(self.tick==1)&(symbol!=0)&(distance<=c.sound_radius)
        if mode=='muted':
            heard.zero_()
        mask[:,1,0]=heard
        packets[:,1,0,:c.symbols]=one_hot(symbol,c.symbols).float()
        if c.geometry=='exact' and mode!='no_geometry':
            packets[:,1,0,c.symbols:]=torch.cat((rel,distance[:,None]),1)/c.sound_radius
        elif c.geometry=='bearing' and mode!='no_geometry':
            packets[:,1,0,c.symbols:c.symbols+2]=rel/distance[:,None]
        packets.masked_fill_(~mask[...,None],0)
        return SpeciesObservation(vision,state,packets,mask)

    @torch.no_grad()
    def step(self,move,msg):
        c=self.config
        sending=self.tick==0
        self.sent=torch.where(sending,msg[:,0],self.sent)
        if c.task=='choice':
            side=(move[:,1]==4).long()
            reached=~sending
        else:
            candidate=self.positions[:,1]+self.moves[move[:,1]]
            x,y=candidate[:,0],candidate[:,1]
            allowed=((x==7)&(y>=7)&(y<=max(c.start_y,11)))|((y==7)&(x>=4)&(x<=10))
            self.positions[:,1]=torch.where((allowed&~sending)[:,None],candidate,self.positions[:,1])
            reached=(self.positions[:,1,1]==7)&((self.positions[:,1,0]==4)|(self.positions[:,1,0]==10))
            side=(self.positions[:,1,0]==10).long()
        success=reached&(side==self.target)
        ended=reached|(self.tick>=c.horizon-1)
        reward=torch.zeros((c.batch_size,2),device=self.device)
        reward[:,1]=torch.where(ended,torch.where(success,1.,-1.),-.005)
        reward[:,0]=torch.where(ended,torch.where(success,2.,-2.),0.)-sending*(msg[:,0]!=0)*c.signal_cost
        info=dict(ended=ended.clone(),success=success.clone(),target=self.target.clone(),symbol=self.sent.clone(),
                  side=side.clone(),length=self.tick+1)
        self.tick+=1
        self.prev=move.clone()
        # Each world's next private context is independently drawn.
        fresh=torch.randint(2,(c.batch_size,),generator=self.rng,device=self.device)
        self.target=torch.where(ended,fresh,self.target)
        self.positions[ended]=torch.tensor([[7,3],[7,c.start_y]],device=self.device)
        self.tick.masked_fill_(ended,0)
        self.sent.masked_fill_(ended,0)
        self.prev.masked_fill_(ended[:,None],0)
        return self.observe(),reward,ended[:,None].expand(-1,2),info


class SymbolicPolicy(PreyNet):
    """The existing CNN/attention/GRU policy with task-valid action masks."""
    def __init__(self,c):
        super().__init__(2,True,c.network_config())
        self.task=c.task
        self.require_message=c.require_message

    def constrain(self,outputs,obs):
        move,msg,value,*memory=outputs
        sender=obs.self_state[...,-3]>.5
        first=obs.self_state[...,-2]==0
        immobile=sender|first
        movement=torch.ones_like(move,dtype=torch.bool)
        if self.task=='choice':
            movement[...,0:3]=False
        else:
            for action,(dx,dy) in enumerate(MOVE_OFFSETS):
                movement[...,action]=obs.vision[...,0,2+dy,2+dx]==0
        movement=torch.where(immobile[...,None],
                             torch.arange(5,device=move.device)==0,movement)
        speech=torch.where((sender&first)[...,None],torch.ones_like(msg,dtype=torch.bool),
                           torch.arange(msg.size(-1),device=msg.device)==0)
        if self.require_message:
            speech[...,0]&=~(sender&first)
        return (move.masked_fill(~movement,-1e9),msg.masked_fill(~speech,-1e9),value,*memory)

    def forward(self,obs,hidden):
        return self.constrain(super().forward(obs,hidden),obs)

    def forward_sequence(self,obs,hidden,reset):
        return self.constrain(super().forward_sequence(obs,hidden,reset),obs)
