"""Check whether side-dependent physical behavior reaches the listener with channel muted."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from env import BatchedPredatorPreyEnv
from eval import EvaluationChannel, Policies


@torch.no_grad()
def audit(policies, pairs, seed, horizon):
    cfg = replace(policies.config,batch_size=2*pairs,seed=seed,muted=True)
    if not cfg.scenario.startswith('information_gap') or not 1 <= horizon <= 25:
        raise ValueError('Use information_gap and horizon 1..25')
    torch.manual_seed(seed)
    env = BatchedPredatorPreyEnv(cfg)
    env.reset(seed)
    for name in ('age','health','_prev_move','_prev_msg','just_born'):
        tensor = getattr(env,name)
        tensor[1::2] = tensor[::2].clone()
    sides = torch.tensor([0,1],device=env.device).repeat(pairs)
    rotations = torch.arange(pairs,device=env.device).remainder(4).repeat_interleave(2)
    env._setup_information_gap(sides,rotations)
    # Match the environment's random placement draws too, so a later food
    # respawn cannot create an unrelated difference between paired worlds.
    def paired_scores(count):
        return torch.rand((pairs,count),device=env.device,generator=env.generator).repeat_interleave(2,0)
    env._random_scores = paired_scores
    sent = torch.zeros((2*pairs,cfg.n_agents),device=env.device,dtype=torch.long)
    obs = env._observe(env.positions.clone(),sent)
    policies.reset_memory(2*pairs)
    eligible = torch.ones(pairs,dtype=torch.bool,device=env.device)
    divergent = torch.zeros_like(eligible)
    saw_food = torch.zeros_like(eligible)
    divergence_tick = torch.full((pairs,),horizon+1,device=env.device,dtype=torch.long)
    channels = torch.zeros((pairs,4),dtype=torch.bool,device=env.device)
    for tick in range(horizon):
        listener = obs.prey.vision[:,1]
        food_visible = listener[:,1].flatten(1).bool().any(1).reshape(pairs,2).any(1)
        new_food = eligible & food_visible
        saw_food |= new_food
        eligible &= ~new_food
        # Until the first mismatch the listener has received the same inputs and
        # paired policy draws; a vision mismatch reveals a physical side channel.
        diffs = (listener[::2] != listener[1::2]).flatten(2).any(-1)
        state = obs.prey.self_state[:,1]
        state_diff = (state[::2] != state[1::2]).flatten(1).any(-1)
        physical = diffs.any(-1) | state_diff
        new = eligible & physical
        divergent |= new
        divergence_tick[new] = tick
        channels[new] = diffs[new]
        eligible &= ~new
        move_logits,msg_logits,_,hidden = policies.prey(obs.prey,policies.prey_memory)
        policies.prey_memory = hidden
        def paired_sample(logits):
            uniform = torch.rand((pairs,cfg.n_agents,1),device=env.device).repeat_interleave(2,0)
            cdf = logits.softmax(-1).cumsum(-1)
            return (cdf[...,:-1] <= uniform).sum(-1)
        move,msg = paired_sample(move_logits),paired_sample(msg_logits)
        obs,_,_,info = env.step(move,msg)
        if info.rnn_reset.any():
            raise RuntimeError('Life reset within audit horizon; shorten the horizon')
        policies.clear_memory(info.rnn_reset)
    return {'pairs':pairs,'horizon':horizon,'seed':seed,
            'physical_mismatch_before_food_visible':int(divergent.sum()),
            'fraction_physical_mismatch':float(divergent.float().mean()),
            'food_visible_before_mismatch':int(saw_food.sum()),
            'neither_by_horizon':int(eligible.sum()),
            'first_mismatch_ticks':divergence_tick[divergent].cpu().tolist(),
            'mismatch_channels_wall_food_prey_predator':channels[divergent].cpu().tolist(),
            'interpretation':'Matched random policy draws and initial listener observations; '
              'a mismatch reveals potential physical information, not that it was used. '
              'Fixed templates; no conclusion about other maps.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=512)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--horizon',type=int)
    p.add_argument('--visible-holdout',action='store_true',help='Restore listener vision of hares')
    args=p.parse_args()
    if args.pairs < 1 or args.output.exists():
        p.error('Need positive pairs and a new output')
    torch.set_num_threads(1)
    policies=Policies(args.checkpoint,'cpu')
    if args.visible_holdout:
        if policies.config.scenario!='information_gap_blind_fixed_urgent':
            p.error('Visible holdout requires fixed isolated urgent checkpoint')
        policies.config=replace(policies.config,scenario='information_gap_fixed_urgent')
    horizon=args.horizon if args.horizon is not None else (5 if policies.config.scenario.endswith('_urgent') else 25)
    report=audit(policies,args.pairs,args.seed,horizon)
    report.update(checkpoint=str(args.checkpoint),world_steps=policies.world_steps)
    report['visible_holdout']=args.visible_holdout
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf8')
    print({key: value for key,value in report.items() if not isinstance(value,list)})


if __name__=='__main__':
    main()
