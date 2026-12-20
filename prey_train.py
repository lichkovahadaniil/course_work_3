"""Train freely moving hungry hares with optional communication and no predator."""
import argparse
import csv
from dataclasses import asdict, replace
import json
import hashlib
import math
from pathlib import Path
import time

import torch

from config import EnvConfig, PPOConfig, research
from env import BatchedPredatorPreyEnv
from history import track_run
from models import PreyNet
from ppo import IPPO, RolloutBuffer, sample_action


def message_entropy_coefficient(initial, final, world_steps, budget):
    if final is None:
        return initial
    if not math.isfinite(final) or not 0 <= final <= initial or budget < 1:
        raise ValueError('Invalid message entropy schedule')
    return final + (initial-final)*max(0.,1-world_steps/(.8*budget))


def load_initial_weights(model, cfg, ppo, source, root, device):
    source=Path(source).resolve()
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError('Initial checkpoint must be inside the project')
    saved=torch.load(source,map_location=device,weights_only=True)
    if saved.get('format_version')=='prey-only-v1':
        old=EnvConfig(**saved['env_config'])
        weights=saved['prey_model']
    elif saved.get('format_version')=='symbolic-v1':
        from symbolic_env import SymbolicConfig
        old=SymbolicConfig(**saved['config']).network_config()
        weights=saved['model']
    else:
        raise ValueError('Weights-only initialization requires a prey-only or symbolic checkpoint')
    for name in ('version','symbols','prey_vision','hidden_size'):
        if getattr(old,name)!=getattr(cfg,name):
            raise ValueError(f'Incompatible initial weights: {name}')
    if saved['ppo_config']['use_attention']!=ppo.use_attention:
        raise ValueError('Incompatible initial weights: attention')
    model.load_state_dict(weights)


def train(folder, seed, steps, batch, muted, geometry, resume_from=None,
          scenario='standard', max_steps=600, message_entropy_final=None, initial_help_feedback=0.,
          initialize_from=None, prey_vision=3):
    if steps < 1:
        raise ValueError('Total steps must be positive')
    if resume_from and initialize_from:
        raise ValueError('Choose either exact continuation or weights-only initialization')
    root=Path(__file__).resolve().parent
    folder=Path(folder).resolve()
    if not folder.is_relative_to(root/'runs'):
        raise ValueError('Run must be inside the project runs directory')
    cfg=research(batch_size=batch, seed=seed, n_pred=0, channel_mode='closed',
                 stage='joint', muted=muted, message_geometry=geometry,
                 scenario=scenario, max_steps=max_steps, initial_help_feedback=initial_help_feedback,
                 prey_vision=prey_vision)
    p=PPOConfig(rollout_steps=128,sequence_length=32,minibatches=12,ppo_epochs=4)
    message_entropy_coefficient(p.ent_coef_msg,message_entropy_final,0,steps)
    entropy_budget=steps
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    env=BatchedPredatorPreyEnv(cfg)
    obs=env.reset().prey
    model=PreyNet(cfg.prey_vision,True,cfg).to(env.device)
    trainer=IPPO(model,p,True)
    hidden=model.initial_hidden(batch,cfg.n_prey)
    reset=torch.ones((batch,cfg.n_prey),device=env.device,dtype=torch.bool)
    world_steps=updates=0
    if initialize_from:
        load_initial_weights(model,cfg,p,initialize_from,root,env.device)
    if resume_from:
        if not Path(resume_from).resolve().is_relative_to(root):
            raise ValueError('Checkpoint must be inside the project')
        saved=torch.load(resume_from,map_location=env.device,weights_only=True)
        if saved.get('format_version')!='prey-only-v1' or not saved.get('runtime'):
            raise ValueError('Checkpoint has no complete continuation state')
        if EnvConfig(**saved['env_config'])!=cfg or PPOConfig(**saved['ppo_config'])!=p:
            raise ValueError('Resume requires the original environment and PPO parameters')
        schedule=saved.get('entropy_schedule') or {'final':None,'budget':steps}
        if schedule['final'] != message_entropy_final:
            raise ValueError('Resume requires the original message entropy schedule')
        entropy_budget=schedule['budget']
        model.load_state_dict(saved['prey_model'])
        trainer.optimizer.load_state_dict(saved['prey_optimizer'])
        state=saved['runtime']
        vars(env).update(state['world'])
        env.generator.set_state(state['generator'].cpu())
        torch.set_rng_state(state['cpu'].cpu())
        torch.cuda.set_rng_state(state['cuda'].cpu())
        hidden,reset=state['hidden'],state['reset']
        obs=env._observe(state['origin'],env._prev_msg).prey
        world_steps,updates=saved['world_steps'],saved['updates']
        if steps<=world_steps:
            raise ValueError('Increase total step budget before resuming')
    buffer=RolloutBuffer(obs,hidden,p)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'checkpoints').mkdir()
    title=f"Зайцы и голод · {scenario} · {'без связи' if muted else 'связь'} · {geometry} · feedback {initial_help_feedback:g} · seed {seed}"
    if initialize_from:
        title += ' · перенос весов'
    elif resume_from:
        title += ' · продолжение'
    schedule=dict(final=message_entropy_final,budget=entropy_budget)
    profile=dict(name=title,environment=asdict(cfg),ppo=asdict(p),total_steps=steps,entropy_schedule=schedule,
                 source=str(resume_from or initialize_from) if (resume_from or initialize_from) else None,
                 initialization=('resume' if resume_from else 'weights_only' if initialize_from else 'random'))
    (folder/'profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf8')
    (folder/'source').mkdir()
    names=('prey_train.py','config.py','env.py','models.py','ppo.py')
    hashes={}
    for name in names:
        data=(root/name).read_bytes()
        hashes[name]=hashlib.sha256(data).hexdigest()
        (folder/'source'/name).write_bytes(data)
    (folder/'code.json').write_text(json.dumps(hashes),encoding='utf8')
    def save(world_steps,updates,name='latest'):
        target=folder/f'checkpoints/{name}.pt'
        tmp=target.with_suffix('.tmp')
        keys=('positions','food_cells','food_alive','food_generation','age','health','wolf_age',
              'just_born','ttl','owner','paid','initial_feedback_paid','elapsed_steps','_prev_move','_prev_msg')
        runtime=dict(world={k:getattr(env,k) for k in keys},origin=env.origin,
                     generator=env.generator.get_state(),hidden=hidden,reset=reset,
                     cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
        torch.save(dict(format_version='prey-only-v1',env_config=asdict(cfg),ppo_config=asdict(p),
                        prey_model=model.state_dict(),prey_optimizer=trainer.optimizer.state_dict(),
                        world_steps=world_steps,updates=updates,runtime=runtime,entropy_schedule=schedule),tmp)
        tmp.replace(target)
    start=time.perf_counter()
    save(world_steps,updates,'initial')
    with track_run('prey_train',folder,profile) as result, (folder/'training.csv').open('w',encoding='utf8',newline='') as log:
        writer=None
        while world_steps<steps:
            update_start=time.perf_counter()
            totals=torch.zeros(5,device=env.device)
            for tick in range(p.rollout_steps):
                with torch.no_grad(),trainer.autocast():
                    move_logits,msg_logits,value,next_hidden=model(obs,hidden)
                    move,move_lp=sample_action(move_logits)
                    msg,msg_lp=sample_action(msg_logits)
                    next_observation,reward,_,info=env.step(move,msg)
                    next_reset=info.rnn_reset
                    buffer.write(tick,obs,hidden,reset,move,msg,move_lp+msg_lp,value,reward,next_reset)
                    hidden=next_hidden.masked_fill(next_reset[...,None],0)
                    reset=next_reset
                    obs=next_observation.prey
                    totals+=torch.stack((reward.mean(),info.food_eaten.sum()/batch,
                                         info.starved.sum()/batch,info.helped.sum()/batch,
                                         (msg!=0).float().mean()))
            with torch.no_grad(),trainer.autocast():
                last=model(obs,hidden)[2]
            coefficient=message_entropy_coefficient(p.ent_coef_msg,message_entropy_final,world_steps,entropy_budget)
            trainer.config=replace(p,ent_coef_msg=coefficient)
            metrics=trainer.update(buffer,last)
            world_steps+=batch*p.rollout_steps
            updates+=1
            names=('prey_reward','food_per_world_step','prey_starved','help','prey_active_msg_rate')
            row=dict(update=updates,world_steps=world_steps,elapsed_seconds=time.perf_counter()-start,
                     world_steps_per_second=batch*p.rollout_steps/(time.perf_counter()-update_start),
                     peak_allocated_cuda_mib=torch.cuda.max_memory_allocated()/1024**2,
                     message_entropy_coefficient=coefficient,
                     **dict(zip(names,(totals/p.rollout_steps).tolist())),**{'prey_'+k:v for k,v in metrics.items()})
            if not all(math.isfinite(float(value)) for value in row.values()):
                raise FloatingPointError(f'Non-finite training values: {row}')
            if writer is None:
                writer=csv.DictWriter(log,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            if updates%5==0 or world_steps>=steps or (folder/'stop').exists():
                save(world_steps,updates)
                print(f"{folder.name}: {world_steps:,} reward={row['prey_reward']:.4f} food={row['food_per_world_step']:.3f} hunger={row['prey_starved']:.3f} help={row['help']:.3f}",flush=True)
            while (folder/'pause').exists() and not (folder/'stop').exists():
                time.sleep(.3)
            if (folder/'stop').exists():
                save(world_steps,updates)
                break
        result.update(world_steps=world_steps,elapsed_seconds=row['elapsed_seconds'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=10_000_000)
    parser.add_argument('--batch',type=int,default=384)
    parser.add_argument('--muted',action='store_true')
    parser.add_argument('--geometry',choices=('exact','bearing','none'),default='exact')
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--scenario', choices=('standard','information_gap','information_gap_blind','information_gap_blind_fixed',
                                              'information_gap_blind_urgent','information_gap_blind_fixed_urgent',
                                              'information_gap_blind_fixed_shifted_urgent','information_gap_fixed_urgent'), default='standard')
    parser.add_argument('--max-steps', type=int, default=600)
    parser.add_argument('--message-entropy-final',type=float)
    parser.add_argument('--initial-help-feedback',type=float,default=0.)
    parser.add_argument('--initialize-from',type=Path)
    parser.add_argument('--prey-vision',type=int,default=3)
    args=parser.parse_args()
    train(args.folder,args.seed,args.steps,args.batch,args.muted,args.geometry,args.resume_from,
          args.scenario,args.max_steps,args.message_entropy_final,args.initial_help_feedback,args.initialize_from,
          args.prey_vision)
