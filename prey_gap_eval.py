"""Evaluate food discovery in the information-gap curriculum."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from env import BatchedPredatorPreyEnv
from eval import EvaluationChannel, Policies
from prey_report import episode_delta


def swap_active(species):
    """Swap active codes only, leaving packet masks and geometry unchanged."""
    messages = species.messages.clone()
    messages[...,1], messages[...,2] = species.messages[...,2], species.messages[...,1]
    return replace(species,messages=messages)


@torch.no_grad()
def collect(policies, episodes, seed, mode, horizon):
    cfg = replace(policies.config, batch_size=episodes, seed=seed)
    if not cfg.scenario.startswith('information_gap') or horizon >= cfg.max_steps:
        raise ValueError('Expected information_gap and horizon below episode length')
    torch.manual_seed(seed)
    env = BatchedPredatorPreyEnv(cfg,trace_messages=(mode=='shuffled'))
    obs = env.reset(seed)
    policies.reset_memory(episodes)
    channel = EvaluationChannel(mode if mode in ('muted','no_geometry','shuffled') else 'normal', episodes, env.device, seed)
    last = torch.zeros((episodes,cfg.n_agents),dtype=torch.long,device=env.device)
    original = env.food_cells[:,0].clone()
    center = env._xy(original).float().mean(1)
    source = env.positions[:,0].float()
    direction = source-env.positions[:,1].float()
    relative = center-source
    side = (direction[:,0]*relative[:,1]-direction[:,1]*relative[:,0]).sign().long()
    generation = env.food_generation[:,0].clone()
    found = torch.zeros(episodes,dtype=torch.bool,device=env.device)
    dead = torch.zeros_like(found)
    ate_all = torch.zeros(episodes,dtype=torch.long,device=env.device)
    audible = torch.zeros(episodes,dtype=torch.long,device=env.device)
    steps_to_food = torch.full((episodes,),horizon+1,dtype=torch.long,device=env.device)
    for tick in range(horizon):
        view = channel.apply(obs,env.message_senders,last)
        if mode == 'swapped':
            view = replace(view,prey=swap_active(view.prey))
        audible += view.prey.msg_mask[:,1].any(-1)
        move, msg = policies.act(view)
        move_offsets = torch.tensor(((0,0),(0,-1),(0,1),(-1,0),(1,0)),device=env.device)
        location = (env.positions[:,1] + move_offsets[move[:,1]]).clamp(0,cfg.grid_size-1)
        is_target = ((env._ids(location[:,None]) == original).any(-1)
                     & (env.food_generation[:,0] == generation))
        env.mute_delivery = mode == 'muted'
        obs, _, _, info = env.step(move,msg)
        got = (info.food_eaten[:,1] > 0) & is_target & ~dead & ~found
        found |= got
        steps_to_food[got] = tick+1
        ate_all += info.food_eaten[:,1]
        dead |= info.starved[:,1]
        policies.clear_memory(info.rnn_reset)
        last = msg
    return {k: v.cpu().numpy() for k,v in dict(initial_patch_eaten=found.long(),
            listener_ate=ate_all, listener_starved=dead.long(),
            steps_to_initial_patch_censored=steps_to_food, audible_ticks=audible,
            initial_target_side=side).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=512)
    parser.add_argument('--seed',type=int,default=1729)
    parser.add_argument('--horizon',type=int,help='Default: min(40, episode length minus one)')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--rotated-holdout',action='store_true',
                        help='Evaluate a fixed-orientation model on the rotated scenario')
    parser.add_argument('--shifted-holdout',action='store_true',
                        help='Evaluate fixed urgent model on translated local layouts')
    parser.add_argument('--visible-holdout',action='store_true',
                        help='Restore the listener vision of other hares')
    parser.add_argument('--food-vision-holdout',action='store_true',
                        help='Restore listener food vision to the normal radius')
    args = parser.parse_args()
    if args.episodes < 2 or (args.horizon is not None and args.horizon < 1) or args.output.exists():
        parser.error('Need at least two episodes, positive horizon and a new output directory')
    if args.device == 'cpu':
        torch.set_num_threads(1)
    policies = Policies(args.checkpoint,args.device)
    if sum((args.rotated_holdout,args.shifted_holdout,args.visible_holdout,args.food_vision_holdout))>1:
        parser.error('Choose one holdout')
    if args.food_vision_holdout:
        if policies.config.scenario != 'information_gap_blind_fixed_urgent':
            parser.error('Food vision holdout requires fixed isolated urgent checkpoint')
        policies.config = replace(policies.config,gap_listener_food_vision=policies.config.prey_vision)
    if args.visible_holdout:
        if policies.config.scenario != 'information_gap_blind_fixed_urgent':
            parser.error('Visible holdout requires fixed isolated urgent checkpoint')
        policies.config = replace(policies.config,scenario='information_gap_fixed_urgent')
    if args.shifted_holdout:
        if policies.config.scenario != 'information_gap_blind_fixed_urgent':
            parser.error('Shifted holdout requires fixed urgent checkpoint')
        policies.config = replace(policies.config,scenario='information_gap_blind_fixed_shifted_urgent')
    if args.rotated_holdout:
        if policies.config.scenario not in ('information_gap_blind_fixed','information_gap_blind_fixed_urgent'):
            parser.error('Rotated holdout requires an information_gap_blind_fixed checkpoint')
        rotated = ('information_gap_blind_urgent' if policies.config.scenario.endswith('_urgent')
                   else 'information_gap_blind')
        policies.config = replace(policies.config,scenario=rotated,exclude_zero_rotation=True)
    horizon=args.horizon if args.horizon is not None else min(40,policies.config.max_steps-1)
    if horizon < 1:
        parser.error('Episode too short for evaluation')
    results = {}
    for mode in ('normal','muted','swapped','shuffled','no_geometry'):
        results[mode] = collect(policies,args.episodes,args.seed,mode,horizon)
        print(f'{mode}: {args.episodes} episodes',flush=True)
    report = dict(checkpoint=str(args.checkpoint), checkpoint_world_steps=policies.world_steps,
                  scenario=policies.config.scenario, rotated_holdout=args.rotated_holdout,
                  shifted_holdout=args.shifted_holdout, visible_holdout=args.visible_holdout,
                  food_vision_holdout=args.food_vision_holdout, evaluation_seed=args.seed,
                  episodes=args.episodes, horizon=horizon,
                  caveat='Same random initialization; trajectories diverge after interventions. '
                         'Intervals describe episodes of one trained model, not training seeds. '
                         'All-zero differences use an exact conservative bound based on each metric range.',
                  modes={mode:{k:float(v.mean()) for k,v in values.items() if k!='initial_target_side'}
                         for mode,values in results.items()}, comparisons={})
    for mode in ('muted','swapped','shuffled','no_geometry'):
        report['comparisons']['normal_minus_'+mode] = {
            k:dict(zip(('mean','ci95_low','ci95_high'),episode_delta(
                v,results[mode][k],max_abs_delta=1 if k in ('initial_patch_eaten','listener_starved') else horizon)))
            for k,v in results['normal'].items() if k!='initial_target_side'}
    report['by_initial_side']={}
    for side in (-1,1):
        selected=results['normal']['initial_target_side']==side
        if not selected.any():
            continue
        if any(not np.array_equal(values['initial_target_side'],results['normal']['initial_target_side'])
               for values in results.values()):
            raise ValueError('Intervention initial target sides differ')
        report['by_initial_side'][str(side)]={
            'episodes':int(selected.sum()),
            'modes':{mode:float(values['initial_patch_eaten'][selected].mean())
                     for mode,values in results.items()},
            'comparisons':{f'normal_minus_{mode}':dict(zip(('mean','ci95_low','ci95_high'),
                episode_delta(results['normal']['initial_patch_eaten'][selected],
                              results[mode]['initial_patch_eaten'][selected],max_abs_delta=1)))
                           for mode in ('muted','swapped','shuffled')}}
    args.output.mkdir(parents=True)
    (args.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    np.savez_compressed(args.output/'episodes.npz',**{f'{mode}.{k}':v
                        for mode,values in results.items() for k,v in values.items()})
    print(json.dumps(report['comparisons'],indent=2),flush=True)


if __name__ == '__main__':
    main()
