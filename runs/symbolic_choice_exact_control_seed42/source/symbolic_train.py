"""Train an unlabelled discrete protocol using the existing recurrent IPPO."""
import argparse
import csv
from dataclasses import asdict,replace
import json
import math
import time
from pathlib import Path
from time import perf_counter
import torch

from config import PPOConfig
from history import track_run
from ppo import IPPO,RolloutBuffer,sample_action
from symbolic_env import SymbolicConfig,SymbolicEnv,SymbolicPolicy


def save(path,model,trainer,c,p,steps,updates,runtime=None):
    temporary=path.with_suffix('.tmp')
    torch.save(dict(format_version='symbolic-v1',config=asdict(c),ppo_config=asdict(p),
                    model=model.state_dict(),optimizer=trainer.optimizer.state_dict(),
                    world_steps=steps,updates=updates,runtime=runtime),temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate(model,c,trials=4096,seed=1729,stochastic=False):
    """Fixed balanced starting trials for every channel intervention."""
    result={}
    mode_before=model.training
    model.eval()
    for mode in ('normal','muted','swapped','permuted','constant','shuffled','no_geometry'):
        correct=0
        emitted=torch.zeros((2,c.symbols),dtype=torch.long,device=c.device)
        choices=torch.zeros((2,2),dtype=torch.long,device=c.device)
        length=0
        for start in range(0,trials,512):
            b=min(512,trials-start)
            cfg=replace(c,batch_size=b,seed=seed+start)
            env=SymbolicEnv(cfg)
            env.target=torch.arange(b,device=c.device)%2
            truth=env.target.clone()
            memory=model.initial_hidden(b,2)
            alive=torch.ones(b,dtype=torch.bool,device=c.device)
            torch.manual_seed(seed+start)
            for tick in range(2 if c.task=='choice' else c.horizon):
                view=env.observe(mode if mode!='shuffled' else 'normal')
                if mode=='shuffled' and tick==1:
                    order=torch.randperm(b,device=c.device)
                    # Shuffle entire packets, including silence. Geometry is constant.
                    view.messages[:,1]=view.messages[order,1]
                    view.msg_mask[:,1]=view.msg_mask[order,1]
                move,msg,_,after=model(view,memory)
                move=sample_action(move)[0] if stochastic else move.argmax(-1)
                msg=sample_action(msg)[0] if stochastic else msg.argmax(-1)
                if tick==0:
                    emitted.view(-1).scatter_add_(0,truth*c.symbols+msg[:,0],torch.ones_like(truth))
                _,_,reset,info=env.step(move,msg)
                finish=alive&info['ended']
                correct+=int((finish&info['success']).sum())
                length+=int((finish*info['length']).sum())
                choices.view(-1).scatter_add_(0,truth*2+info['side'],finish.long())
                alive&=~info['ended']
                memory=after.masked_fill(reset[...,None],0)
        result[mode]=dict(success=correct/trials,trials=trials,
                          mean_steps=length/trials,context_symbol_counts=emitted.tolist(),
                          context_choice_counts=choices.tolist())
    normal=result['normal']['success']
    # Presence-vs-absence is a possible code. A full code permutation tests that too.
    result['acceptance']=dict(passed=normal>=.95 and result['muted']['success']<=.60
                              and result['shuffled']['success']<=.60
                              and normal-result['swapped']['success']>=.25
                              and normal-result['permuted']['success']>=.25,
                              required_normal=.95,maximum_blind=.60,minimum_permutation_drop=.25)
    model.train(mode_before)
    return result


def train(c,folder,total_steps=20_000_000,source=None,ppo_overrides=None,resume=False,max_updates=None,
          anneal_entropy=True):
    if total_steps<1:
        raise ValueError('Training budget must be positive')
    p=PPOConfig(rollout_steps=32,sequence_length=2 if c.task=='choice' else 8,
                minibatches=8,ppo_epochs=4,ent_coef_move=.01,ent_coef_msg=.02)
    if ppo_overrides:
        p=replace(p,**ppo_overrides)
    folder=Path(folder).resolve()
    if not folder.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Keep runs inside the project')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'checkpoints').mkdir()
    name=f"Символьный протокол · {'выбор участка' if c.task=='choice' else 'проход к грядке'} · {c.geometry} · seed {c.seed}"
    profile=dict(name=name,symbolic=asdict(c),ppo=asdict(p),total_steps=total_steps,
                 source=str(source) if source else None,resume=resume)
    profile['anneal_entropy']=anneal_entropy
    (folder/'profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf8')
    (folder/'source').mkdir()
    for f in ('symbolic_env.py','symbolic_train.py','models.py','ppo.py','config.py'):
        (folder/'source'/f).write_bytes(Path(f).read_bytes())
    torch.manual_seed(c.seed)
    if c.device=='cpu':
        torch.set_num_threads(1)
    else:
        torch.set_float32_matmul_precision('high')
    model=SymbolicPolicy(c).to(c.device)
    if source:
        saved=torch.load(source,map_location=c.device,weights_only=True)
        if saved.get('format_version')!='symbolic-v1':
            raise ValueError('Select a model from the symbolic experiment, not the archived ecosystem')
        model.load_state_dict(saved['model'])
    trainer=IPPO(model,p,amp=c.device.startswith('cuda'))
    env=SymbolicEnv(c)
    obs=env.reset()
    memory=model.initial_hidden(c.batch_size,2)
    reset=torch.ones((c.batch_size,2),dtype=torch.bool,device=c.device)
    steps=updates=0
    entropy_budget=total_steps
    if resume:
        if not source or not saved.get('runtime'):
            raise ValueError('This checkpoint has no complete continuation state')
        if SymbolicConfig(**saved['config'])!=c or PPOConfig(**saved['ppo_config'])!=p:
            raise ValueError('Exact continuation needs the original environment and PPO parameters')
        trainer.optimizer.load_state_dict(saved['optimizer'])
        state=saved['runtime']
        vars(env).update(state['world'])
        env.rng.set_state(state['rng'].cpu())
        memory,reset=state['memory'],state['reset']
        torch.set_rng_state(state['cpu'].cpu())
        if c.device.startswith('cuda'):
            torch.cuda.set_rng_state(state['cuda'].cpu())
        steps,updates=saved['world_steps'],saved['updates']
        entropy_budget=state['entropy_budget']
        obs=env.observe()
        if total_steps<=steps:
            raise ValueError('Increase the total training budget')
    buffer=RolloutBuffer(obs,memory,p)
    save(folder/'checkpoints/initial.pt',model,trainer,c,p,steps,updates)
    def snapshot():
        return dict(world={key:getattr(env,key) for key in ('target','positions','tick','sent','prev')},
                    rng=env.rng.get_state(),memory=memory,reset=reset,cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if c.device.startswith('cuda') else None,
                    entropy_budget=entropy_budget)
    start=perf_counter()
    with track_run('symbolic_train',folder,profile) as outcome, (folder/'training.csv').open('w',newline='',encoding='utf8') as log:
        writer=None
        while steps<total_steps:
            update_start=perf_counter()
            totals=torch.zeros(2,device=c.device)
            for t in range(p.rollout_steps):
                with torch.no_grad(),trainer.autocast():
                    ml,sl,value,after=model(obs,memory)
                move,lp=sample_action(ml)
                msg,sp=sample_action(sl)
                with torch.no_grad():
                    next_obs,reward,next_reset,info=env.step(move,msg)
                    buffer.write(t,obs,memory,reset,move,msg,lp+sp,value,reward,next_reset)
                    memory=after.masked_fill(next_reset[...,None],0)
                    reset=next_reset
                    obs=next_obs
                    totals+=torch.stack((info['ended'].sum(),(info['ended']&info['success']).sum()))
            with torch.no_grad(),trainer.autocast():
                last=model(obs,memory)[2]
            # Entropy anneals over the first 80% of the budget.
            trainer.config=replace(p,ent_coef_msg=(min(.001,p.ent_coef_msg)
                                   +max(0.,p.ent_coef_msg-.001)*max(0.,1-steps/(.8*entropy_budget)))
                                   if anneal_entropy else p.ent_coef_msg)
            metrics=trainer.update(buffer,last)
            steps+=c.batch_size*p.rollout_steps
            updates+=1
            completed,successes=totals.tolist()
            row=dict(update=updates,world_steps=steps,elapsed_seconds=perf_counter()-start,
                     world_steps_per_second=c.batch_size*p.rollout_steps/(perf_counter()-update_start),
                     peak_allocated_cuda_mib=torch.cuda.max_memory_allocated()/1024**2 if c.device.startswith('cuda') else 0.,
                     success=successes/max(completed,1),trials=completed,
                     signal_entropy_coefficient=trainer.config.ent_coef_msg,**metrics)
            if not all(math.isfinite(float(v)) for v in row.values()):
                raise FloatingPointError(row)
            if writer is None:
                writer=csv.DictWriter(log,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            if updates%10==0 or steps>=total_steps:
                save(folder/'checkpoints/latest.pt',model,trainer,c,p,steps,updates,snapshot())
                print(f'{c.task} seed={c.seed} steps={steps:,} success={row["success"]:.3f} time={row["elapsed_seconds"]:.1f}',flush=True)
            if updates%100==0:
                cpu_rng=torch.get_rng_state()
                cuda_rng=torch.cuda.get_rng_state() if c.device.startswith('cuda') else None
                check=evaluate(model,c,trials=2048,seed=91751)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng)
                with (folder/'stability.jsonl').open('a',encoding='utf8') as out:
                    out.write(json.dumps(dict(world_steps=steps,**check))+'\n')
            while (folder/'pause').exists() and not (folder/'stop').exists():
                time.sleep(.3)
            if (folder/'stop').exists() or (max_updates is not None and updates>=max_updates):
                save(folder/'checkpoints/latest.pt',model,trainer,c,p,steps,updates,snapshot())
                break
        report=evaluate(model,c,trials=10_000)
        report['stochastic']=evaluate(model,c,trials=4096,seed=23071,stochastic=True)
        if c.task=='maze':
            report['different_start_positions']={str(y):evaluate(model,replace(c,start_y=y),trials=4096,
                                                               seed=33481+y)
                                                 for y in (10,12)}
        report['world_steps']=steps
        (folder/'evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        outcome.update(world_steps=steps,normal=report['normal']['success'],passed=report['acceptance']['passed'])
    print(json.dumps(report['acceptance']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--task',choices=['choice','maze'],default='choice')
    parser.add_argument('--geometry',choices=['none','bearing','exact'],default='none')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--steps',type=int,default=20_000_000)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--require-message',action='store_true')
    parser.add_argument('--ppo-json')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--config-json')
    parser.add_argument('--fixed-entropy',action='store_true')
    args=parser.parse_args()
    c=SymbolicConfig(**json.loads(args.config_json)) if args.config_json else SymbolicConfig(
        batch_size=args.batch_size,seed=args.seed,device=args.device,task=args.task,
        geometry=args.geometry,require_message=args.require_message)
    train(c,args.folder,args.steps,args.source,
          json.loads(args.ppo_json) if args.ppo_json else None,args.resume,
          anneal_entropy=not args.fixed_entropy)
