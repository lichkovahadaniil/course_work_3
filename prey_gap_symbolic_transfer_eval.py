"""Evaluate diagnostic weights in the unmasked prey environment before retraining."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from config import PPOConfig,research
from eval import Policies
from models import PreyNet
from prey_gap_eval import collect
from prey_gap_leak_audit import audit
from prey_gap_packet_eval import evaluate as packet_evaluate
from prey_gap_probe import probe
from prey_report import episode_delta
from prey_train import load_initial_weights


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=512)
    p.add_argument('--seed',type=int,default=1729)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    source=args.source.resolve()
    output=args.output.resolve()
    if not source.is_relative_to(root) or not output.is_relative_to(root) or output.exists() or args.episodes<2:
        p.error('Use project paths, a new output and at least two episodes')
    torch.set_num_threads(1)
    cfg=research(batch_size=args.episodes,device='cpu',seed=42,n_pred=0,prey_vision=2,
                 scenario='information_gap_blind_fixed_urgent',max_steps=16,
                 message_geometry='none',stage='joint')
    model=PreyNet(cfg.prey_vision,True,cfg).eval()
    load_initial_weights(model,cfg,PPOConfig(),source,root,'cpu')
    policy=Policies.__new__(Policies)
    policy.config=cfg
    policy.prey=model
    policy.predator=None
    policy.world_steps=0
    results={}
    for mode in ('normal','muted','swapped','shuffled','no_geometry'):
        results[mode]=collect(policy,args.episodes,args.seed,mode,15)
        print(f'{mode}: {args.episodes} episodes',flush=True)
    comparison={}
    for mode in ('muted','swapped','shuffled'):
        delta=episode_delta(results['normal']['initial_patch_eaten'],results[mode]['initial_patch_eaten'])
        comparison['normal_minus_'+mode]=dict(zip(('mean','ci95_low','ci95_high'),delta))
    packet,packet_samples=packet_evaluate(policy,args.episodes,args.seed,14)
    sender=probe(policy,4,args.seed)
    leak=audit(policy,args.episodes,args.seed,5)
    source_data=torch.load(source,map_location='cpu',weights_only=True)
    report={'source':str(source),'source_format':source_data['format_version'],
            'source_world_steps':source_data['world_steps'],'transfer_training_steps':0,
            'scenario':cfg.scenario,'prey_vision':cfg.prey_vision,'evaluation_seed':args.seed,
            'episodes':args.episodes,'horizon':15,
            'interpretation':'Weights only; standard prey model, no diagnostic action masks. '
                 'Observations and self-state meanings differ from pretraining. '
                 'Episode intervals do not represent independent training seeds.',
            'modes':{mode:{k:float(v.mean()) for k,v in values.items()} for mode,values in results.items()},
            'comparisons':comparison,'first_packet':packet,'sender_templates':sender,
            'muted_physical_audit':{k:v for k,v in leak.items() if not isinstance(v,list)}}
    output.mkdir(parents=True)
    (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(output/'episodes.npz',**{f'{mode}.{k}':v for mode,values in results.items() for k,v in values.items()})
    np.savez_compressed(output/'first_packet.npz',**packet_samples)
    print(json.dumps({'modes':report['modes'],'comparisons':comparison,
                      'first_packet':packet['comparisons']},indent=2),flush=True)


if __name__=='__main__':
    main()
