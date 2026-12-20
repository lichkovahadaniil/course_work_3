"""Evaluate a saved symbolic model without changing its parameters."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import torch
from symbolic_env import SymbolicConfig,SymbolicPolicy
from symbolic_train import evaluate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--trials',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=1729)
    args=parser.parse_args()
    if args.device=='cpu':
        torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location=args.device,weights_only=True)
    c=replace(SymbolicConfig(**saved['config']),device=args.device)
    model=SymbolicPolicy(c).to(args.device)
    model.load_state_dict(saved['model'])
    report=evaluate(model,c,args.trials,args.seed)
    report['world_steps']=saved['world_steps']
    report['stochastic']=evaluate(model,c,min(args.trials,4096),args.seed+30001,stochastic=True)
    if c.task=='maze':
        report['different_start_positions']={str(y):evaluate(model,replace(c,start_y=y),4096,args.seed+y)
                                             for y in (10,12)}
    with args.output.open('x',encoding='utf8') as out:
        json.dump(report,out,indent=2)
    print(json.dumps(report['acceptance']))


if __name__=='__main__':
    main()
