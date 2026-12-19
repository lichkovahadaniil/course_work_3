"""One-packet interventions with paired policy and world RNG streams."""
from copy import copy
from dataclasses import replace
import numpy as np
import torch
from config import MOVE_OFFSETS
from env import BatchedPredatorPreyEnv


def clone_world(env):
    branch = copy(env)
    for name, value in vars(env).items():
        if isinstance(value, torch.Tensor):
            setattr(branch,name,value.clone())
    branch.generator = torch.Generator(device=env.device)
    branch.generator.set_state(env.generator.get_state())
    return branch


def interval(x, episode, count):
    # Cluster the uncertainty by independent evaluation world.
    if not len(x):
        return None
    if count < 2 or len(np.unique(episode)) < 2:
        return dict(mean=float(x.mean()),se=None,ci95=None)
    total = np.bincount(episode,weights=x-x.mean(),minlength=count)
    se = np.sqrt((total**2).sum()*count/(count-1))/len(x)
    return dict(mean=float(x.mean()),se=float(se),
                ci95=[float(x.mean()-1.96*se),float(x.mean()+1.96*se)])


@torch.no_grad()
def paired(policy,c, *, return_samples=False):
    """Sample one eligible packet per world per 15 decisions, without crossing lives."""
    b,n = c.batch_size,c.n_prey
    torch.manual_seed(c.seed)
    env = BatchedPredatorPreyEnv(c,trace_messages=True)
    obs = env.reset(c.seed)
    policy.reset_memory(b)
    d = env.device
    ids = torch.arange(b,device=d)
    moves = torch.tensor(MOVE_OFFSETS,device=d)
    sampler = torch.Generator(device=d).manual_seed(c.seed+999)
    rows = []
    # The first decision has no received packets.
    def act(world,view):
        action,signal = policy.act(view)
        after,_,_,info = world.step(action,signal)
        policy.clear_memory(info.rnn_reset)
        return after,info

    def context(world,view):
        food_dist = world._distance_to_food(world.positions)
        food,patch = food_dist.min(-1)
        invite = (world.age<c.satiety)&(food[:,:n]<=min(c.invite_radius,c.prey_vision))
        alarm = view.prey.vision[:,:,3].flatten(2).any(-1)
        return (invite,alarm,food[:,n:]>c.pred_vision,patch,
                world.food_cells.clone(),world.food_alive.clone(),world.food_generation.clone())

    previous = context(env,obs)
    obs,_ = act(env,obs)
    for _ in range((c.max_steps-2)//15):
        invite,alarm,false_food,patch,food_cells,food_alive,generation = previous
        senders = env.message_senders[:,:n]
        tx = senders.clamp_min(0)
        world = ids[:,None,None]
        hidden = ~obs.prey.vision[:,:,3].flatten(2).any(-1)
        no_food = ~obs.prey.vision[:,:,1].flatten(2).any(-1)
        stable = (env.food_generation==generation).gather(1,patch[:,:n])
        is_food = torch.cat((invite & stable,torch.zeros_like(false_food)),1)[world,tx] & no_food[...,None]
        is_alarm = torch.cat((alarm,torch.zeros_like(false_food)),1)[world,tx] & hidden[...,None]
        is_bait = torch.cat((torch.zeros_like(invite),false_food),1)[world,tx] & hidden[...,None]
        kind = torch.where(is_food,1,torch.where(is_bait,2,3*is_alarm.long()))
        eligible = (kind>0)&(senders>=0)
        scores = torch.rand(eligible.shape,generator=sampler,device=d)
        pick = scores.masked_fill(~eligible,-1).flatten(1).argmax(1)
        r,s = pick//senders.size(2),pick%senders.size(2)
        key = (ids,r,s)
        sender = tx[key]
        origin = env.origin[ids,sender]
        target_patch = patch[ids,sender]
        target = food_cells[ids,target_patch]
        alive_target = food_alive[ids,target_patch]
        target_generation = generation[ids,target_patch]
        state = env.health[ids,r]/(10*c.hp)
        group = torch.where(env.age[ids,r]<c.satiety,0,1+(state<=.7).long()+(state<=.3).long())
        symbol = obs.prey.messages[key][:,:c.symbols].argmax(-1)
        covariates = torch.stack((obs.prey.msg_mask[ids,r].sum(-1)-1,
                                 (~hidden[ids,r]).long()),1)
        pos = env.positions[ids,r]
        distance = (pos-origin).square().sum(-1)
        toward = ((pos[:,None]+moves).clamp(0,c.grid_size-1)-origin[:,None]).square().sum(-1)<distance[:,None]
        memory = policy.prey_memory,policy.predator_memory
        rng = torch.cuda.get_rng_state(d) if d.type=='cuda' else torch.get_rng_state()
        results = []
        for variant in ('delete','swap','original'):
            if d.type=='cuda':
                torch.cuda.set_rng_state(rng,d)
            else:
                torch.set_rng_state(rng)
            policy.prey_memory,policy.predator_memory = memory
            branch = env if variant=='original' else clone_world(env)
            view = obs
            if variant!='original':
                packets = obs.prey.messages.clone()
                mask = obs.prey.msg_mask.clone()
                if variant=='delete':
                    packets[key]=0
                    mask[key]=False
                else:
                    # Rotate active codes only. Keep the silence dimension zero.
                    active = obs.prey.messages[key][:,1:c.symbols].roll(1,1)
                    packets[key] = torch.cat((active[:,:1]*0,active,packets[key][:,c.symbols:]),1)
                view = replace(obs,prey=replace(obs.prey,messages=packets,msg_mask=mask))
            logits = policy.prey(view.prey,policy.prey_memory)[0][ids,r]
            prob = (logits.softmax(-1)*toward).sum(-1)
            alive = torch.ones_like(r,dtype=torch.bool)
            captured = torch.zeros_like(alive)
            fed = torch.zeros_like(alive)
            remaining = alive_target.clone()
            for t in range(15):
                if t==14 and variant=='original':
                    previous = context(branch,view)
                same_generation = branch.food_generation[ids,target_patch]==target_generation
                view,info = act(branch,view)
                cell = branch._ids(branch.positions[ids,r])
                if t<10:
                    captured |= alive & info.caught[ids,r]
                fed |= (alive & same_generation & info.food_eaten[ids,r].bool()
                        & ((cell[:,None]==target)&remaining).any(1))
                alive &= ~info.rnn_reset[ids,r]
                if t==2:
                    change = distance.sqrt()-(branch.positions[ids,r]-origin).float().norm(dim=1)
                    change = change.masked_fill(~alive,float('nan'))
            results.append(torch.stack((prob,change,captured.float(),fed.float()),1))
        obs = view
        meta = torch.stack((ids,eligible[key].long(),kind[key],group,symbol,distance),1)
        rows.append(torch.cat((meta,*results,covariates),1))
    data = torch.cat(rows).cpu().numpy() if rows else np.empty((0,20))
    data = data[data[:,1]>0]
    report = summarize_samples(data,b,c.symbols)
    return (report,data) if return_samples else report


def summarize_samples(data,b,symbols):
    """Unadjusted group means. Independent uncertainty clusters are episodes."""
    report = {}
    for kind_id,name in enumerate(('food','hidden_wolf_no_food','alarm'),1):
        for symbol_id in range(1,symbols):
            for gid,level in enumerate(('full','high','mid','low','all')):
                selected = (data[:,2]==kind_id)&(data[:,4]==symbol_id)
                if gid!=4:
                    selected &= data[:,3]==gid
                x = data[selected]
                record = dict(count=len(x),episodes=len(np.unique(x[:,0])),
                              distance_mean=float(np.sqrt(x[:,5]).mean()) if len(x) else None)
                for i,metric in enumerate(('approach','distance3','capture10','target_food15')):
                    if i==3 and kind_id!=1:
                        continue
                    for j,control in enumerate(('deleted','swapped')):
                        diff = x[:,14+i]-x[:,6+j*4+i]
                        ok = np.isfinite(diff)
                        record[metric+'_'+control] = interval(diff[ok],x[ok,0].astype(int),b)
                report[f'{name}.{symbol_id}.{level}']=record
    return report


def distance_standardized(data,symbols,episodes,minimum=5):
    """Match distance bands, other-packet count and visible-predator status.

    Only common strata with at least minimum examples in every hunger group
    enter the comparison. This remains a comparison of observed hunger states.
    """
    report = {}
    for symbol in range(1,symbols):
        x = data[(data[:,2]==1)&(data[:,4]==symbol)]
        # cols 2,3,4 are context kind, hunger group and symbol.
        bands = np.digitize(np.sqrt(x[:,5]),[3.,6.,10.])
        strata = bands*6 + np.minimum(x[:,18].astype(int),2)*2 + x[:,19].astype(int)
        common = []
        for s in np.unique(strata):
            if all(((strata==s)&(x[:,3]==g)).sum()>=minimum for g in range(4)):
                common.append(s)
        record = dict(status="ok" if common else "insufficient_overlap",strata=len(common),
                      minimum_per_group_per_stratum=minimum)
        total = np.isin(strata,common).sum()
        for g,level in enumerate(('full','high','mid','low')):
            selected = (x[:,3]==g)&np.isin(strata,common)
            group = x[selected]
            if not len(group):
                record[level] = dict(count=0,effect=None)
                continue
            group_s = strata[selected]
            diff = group[:,14]-group[:,6]
            weights = np.zeros(len(group))
            residual = np.zeros(len(group))
            for s in common:
                keep = group_s==s
                w = (strata==s).sum()/total
                weights[keep] = w/keep.sum()
                residual[keep] = diff[keep]-diff[keep].mean()
            effect = float(np.sum(weights*diff))
            cluster = np.bincount(group[:,0].astype(int),weights=weights*residual,minlength=episodes)
            se = float(np.sqrt(np.square(cluster).sum()*episodes/max(episodes-1,1)))
            record[level] = dict(count=len(group),effect=effect,se=se,
                                 ci95=[effect-1.96*se,effect+1.96*se])
        report[f"food.{symbol}"] = record
    return report
