"""Intervene on the first source-to-listener packet in paired world continuations."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from config import MOVE_OFFSETS
from env import BatchedPredatorPreyEnv
from eval import Policies
from trust import clone_world, interval


def packet_interval(delta, indices, episodes):
    result=interval(delta,indices,episodes)
    if result and len(indices)>=2 and np.all(delta==0):
        # One selected event per episode, with an absolute difference <= 1.
        bound=1.0-0.05**(1.0/len(indices))
        result['ci95']=[-bound,bound]
        result['se']=None
        result['interval_method']='conservative exact bound with zero observed changes'
    return result


@torch.no_grad()
def evaluate(policy, episodes, seed, horizon):
    cfg=replace(policy.config,batch_size=episodes,seed=seed)
    if not cfg.scenario.startswith('information_gap') or cfg.muted or horizon > 25 or horizon >= cfg.max_steps-1:
        raise ValueError('Expected a communicating information-gap model and no episode crossing')
    torch.manual_seed(seed)
    env=BatchedPredatorPreyEnv(cfg,trace_messages=True)
    obs=env.reset(seed)
    policy.reset_memory(episodes)
    origin_sender=env.positions[:,0].clone()
    origin_listener=env.positions[:,1].clone()
    target=env.food_cells[:,0].clone()
    target_generation=env.food_generation[:,0].clone()
    food_center=env._xy(target).float().mean(1)
    direction=(origin_sender-origin_listener).float()
    side=food_center-origin_sender
    cross_side=direction[:,0]*side[:,1]-direction[:,1]*side[:,0]
    offsets=torch.tensor(MOVE_OFFSETS,device=env.device).float()
    action_cross=direction[:,0,None]*offsets[None,:,1]-direction[:,1,None]*offsets[None,:,0]
    informative=(action_cross*cross_side[:,None])>0
    move,msg=policy.act(obs)
    obs,_,_,info=env.step(move,msg)
    policy.clear_memory(info.rnn_reset)
    slots=env.message_senders[:,1]
    matching=slots.eq(0)
    eligible=matching.any(-1) & ~info.rnn_reset[:,1]
    selected=matching.long().argmax(-1)
    ids=torch.arange(episodes,device=env.device)
    symbol=obs.prey.messages[ids,1,selected,:cfg.symbols].argmax(-1)
    eligible &= symbol.gt(0)
    initial_memory=(policy.prey_memory.clone(),policy.predator_memory.clone())
    rng=torch.get_rng_state()
    results={}
    for variant in ('original','deleted','swapped'):
        torch.set_rng_state(rng)
        policy.prey_memory,policy.predator_memory=(x.clone() for x in initial_memory)
        branch=clone_world(env)
        view=obs
        if variant!='original':
            packets=obs.prey.messages.clone()
            mask=obs.prey.msg_mask.clone()
            rows=ids[eligible]
            col=selected[eligible]
            if variant=='deleted':
                packets[rows,1,col]=0
                mask[rows,1,col]=False
            else:
                previous=packets[rows,1,col].clone()
                packets[rows,1,col,1]=previous[:,2]
                packets[rows,1,col,2]=previous[:,1]
            view=replace(obs,prey=replace(obs.prey,messages=packets,msg_mask=mask))
        logits=policy.prey(view.prey,policy.prey_memory)[0][:,1]
        probability=(logits.softmax(-1)*informative).sum(-1)
        fed=torch.zeros(episodes,dtype=torch.bool,device=env.device)
        alive=torch.ones_like(fed)
        for tick in range(horizon):
            move,msg=policy.act(view)
            next_position=(branch.positions[:,1]+offsets[move[:,1]].long()).clamp(0,cfg.grid_size-1)
            same=branch.food_generation[:,0].eq(target_generation)
            at_target=(branch._ids(next_position[:,None])==target).any(-1)
            view,_,_,info=branch.step(move,msg)
            fed |= alive & same & at_target & info.food_eaten[:,1].bool()
            alive &= ~info.rnn_reset[:,1]
            policy.clear_memory(info.rnn_reset)
        results[variant]=(probability.cpu().numpy(),fed.float().cpu().numpy())
    indices=ids[eligible].cpu().numpy()
    report={'eligible':len(indices),'episodes':episodes,'seed':seed,'horizon':horizon,
            'selection':'Only first-step active packets from agent 0 heard by listener 1.',
            'interpretation':'Original minus counterfactual; same state and random streams at intervention. '
                             'Action is probability of moving toward the correct lateral side, '
                             'not proof of food acquisition. Intervals cluster by episode; '
                             'all-zero differences use a conservative exact bound.',
            'comparisons':{},'by_original_symbol':{}}
    for variant in ('deleted','swapped'):
        report['comparisons'][variant]={}
        for i,name in enumerate(('correct_side_action_probability','target_food')):
            delta=results['original'][i][indices]-results[variant][i][indices]
            report['comparisons'][variant][name]=packet_interval(delta,indices,episodes)
    symbol_values=symbol.cpu().numpy()
    for code in range(1,cfg.symbols):
        group=indices[symbol_values[indices]==code]
        report['by_original_symbol'][str(code)]={'eligible':len(group),'comparisons':{}}
        for variant in ('deleted','swapped'):
            report['by_original_symbol'][str(code)]['comparisons'][variant]={}
            for i,name in enumerate(('correct_side_action_probability','target_food')):
                delta=results['original'][i][group]-results[variant][i][group]
                report['by_original_symbol'][str(code)]['comparisons'][variant][name]=packet_interval(delta,group,episodes)
    samples={'eligible':eligible.cpu().numpy(),'symbol':symbol.cpu().numpy(),
             'target_side_sign':cross_side.sign().cpu().numpy(),
             **{f'{variant}.{name}':values[i] for variant,values in results.items()
                for i,name in enumerate(('correct_side_action_probability','target_food'))}}
    return report,samples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=512)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--horizon',type=int,help='Default: min(15, episode length minus two)')
    p.add_argument('--visible-holdout',action='store_true',help='Restore listener vision of hares')
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix('.npz').exists() or args.episodes<2 or (args.horizon is not None and args.horizon<1):
        p.error('Use a new output, at least two episodes and a positive horizon')
    torch.set_num_threads(1)
    policy=Policies(args.checkpoint,'cpu')
    if args.visible_holdout:
        if policy.config.scenario!='information_gap_blind_fixed_urgent':
            p.error('Visible holdout requires fixed isolated urgent checkpoint')
        policy.config=replace(policy.config,scenario='information_gap_fixed_urgent')
    horizon=args.horizon if args.horizon is not None else min(15,policy.config.max_steps-2)
    if horizon<1:
        p.error('Episode too short for packet evaluation')
    report,samples=evaluate(policy,args.episodes,args.seed,horizon)
    report.update(checkpoint=str(args.checkpoint),world_steps=policy.world_steps,visible_holdout=args.visible_holdout)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(args.output.with_suffix('.npz'),**samples)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
