"""Measure initial sender probabilities in paired hidden-side states."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from env import BatchedPredatorPreyEnv
from eval import Policies


@torch.no_grad()
def probe(policies, pairs, seed):
    cfg = replace(policies.config,batch_size=pairs*2,seed=seed)
    if not cfg.scenario.startswith('information_gap'):
        raise ValueError('Expected information_gap checkpoint')
    env = BatchedPredatorPreyEnv(cfg)
    env.reset(seed)
    for name in ('age','health','_prev_move','_prev_msg','just_born'):
        tensor = getattr(env,name)
        tensor[1::2] = tensor[::2].clone()
    sides = torch.tensor([0,1],device=env.device).repeat(pairs)
    rotations = torch.arange(pairs,device=env.device).remainder(4).repeat_interleave(2)
    env._setup_information_gap(sides,rotations)
    sent = torch.zeros((pairs*2,cfg.n_agents),device=env.device,dtype=torch.long)
    obs = env._observe(env.positions.clone(),sent).prey
    for name in ('vision','self_state','messages','msg_mask'):
        listener = getattr(obs,name)[:,1]
        if not torch.equal(listener[::2],listener[1::2]):
            raise RuntimeError(f'Listener initial observation leaks side via {name}')
    hidden = policies.prey.initial_hidden(pairs*2,cfg.n_prey)
    _, logits, _, _ = policies.prey(obs,hidden)
    probs = logits[:,0].softmax(-1).cpu().numpy().reshape(pairs,2,cfg.symbols)
    rotations = rotations[::2].cpu().numpy()
    result = {}
    for orientation in range(4):
        select = rotations == orientation
        result[str(orientation)] = {
            str(code): {'left':float(probs[select,0,code].mean()),
                        'right':float(probs[select,1,code].mean()),
                        'left_minus_right':float((probs[select,0,code]-probs[select,1,code]).mean())}
            for code in range(cfg.symbols)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pairs',type=int,default=4)
    parser.add_argument('--seed',type=int,default=1729)
    args = parser.parse_args()
    if args.pairs != 4 or args.output.exists():
        parser.error('Use exactly four template pairs and a new output file')
    torch.set_num_threads(1)
    policy = Policies(args.checkpoint,'cpu')
    values = probe(policy,args.pairs,args.seed)
    result = {'checkpoint':str(args.checkpoint),'world_steps':policy.world_steps,
              'pairs':args.pairs,'seed':args.seed,'orientation':values,
              'interpretation':'Four fixed templates; descriptive probabilities, no statistical intervals or evidence of useful communication.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
