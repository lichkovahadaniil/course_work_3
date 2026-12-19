"""Staged research protocol, one complete PPO rollout beyond each budget at most."""
import argparse
from pathlib import Path
import subprocess
import sys
import csv
import json
import shutil
from datetime import datetime

from experiment import preset, run, label


def resume_stage(folder,job):
    """Keep the original journal and resume an interrupted stage in a child run."""
    import torch
    checkpoint=folder/'checkpoints/latest.pt'
    initial=folder/'checkpoints/initial.pt'
    source=checkpoint if checkpoint.exists() else initial
    if not source.exists():
        raise RuntimeError(f'No saved weights in {folder}')
    saved=torch.load(source,map_location='cpu',weights_only=True)
    if saved['world_steps']>=job['total_steps']:
        return
    continuation=folder/'continuations'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    from config import EnvConfig
    resumed=dict(job,source=str(source),resume=bool(saved.get('runtime')),
                 name=(job.get('name') or label(EnvConfig(**job['environment'])))+' · продолжение')
    run(continuation,resumed)
    after=torch.load(continuation/'checkpoints/latest.pt',map_location='cpu',weights_only=True)
    if checkpoint.exists():
        shutil.copy2(checkpoint,folder/'checkpoints'/f"interrupted_{saved['world_steps']}.pt")
    temporary=folder/'checkpoints/latest.copy'
    shutil.copy2(continuation/'checkpoints/latest.pt',temporary)
    temporary.replace(checkpoint)
    log=folder/'training.csv'
    previous=[]
    if log.exists():
        with log.open(encoding='utf8',newline='') as inp:
            previous=[r for r in csv.DictReader(inp) if int(r['world_steps'])<=saved['world_steps']]
    with (continuation/'training.csv').open(encoding='utf8',newline='') as inp:
        extra=list(csv.DictReader(inp))
    if previous:
        offset=float(previous[-1]['elapsed_seconds'])
        for row in extra:
            row['elapsed_seconds']=str(float(row['elapsed_seconds'])+offset)
    names=list(dict.fromkeys(k for row in previous+extra for k in row))
    temp=folder/'training.copy'
    with temp.open('w',encoding='utf8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=names)
        writer.writeheader()
        writer.writerows(previous+extra)
    temp.replace(log)
    if after['world_steps']<job['total_steps']:
        raise RuntimeError(f'Stage stopped before its budget: {folder}')


def stages(seed):
    prefix = Path('runs')
    base = prefix/f'v2_help2_seed{seed}'
    yield base, 'chase','closed',0.,2.,None
    yield prefix/f'v2_help0_seed{seed}','chase','closed',0.,0.,None
    listen = prefix/f'v2_listen_seed{seed}'
    lure = prefix/f'v2_lure_seed{seed}'
    yield listen,'listen','open',0.,2.,base
    yield lure,'lure','open',0.,2.,listen
    for mode in ('open','closed'):
        for cost in (0.,.02):
            yield prefix/f'v2_joint_{mode}_{cost:g}_seed{seed}','joint',mode,cost,2.,lure


def campaign(seed,start,limit):
    import torch
    for folder,stage,channel,cost,bonus,source in list(stages(seed))[start:limit]:
        root=Path(__file__).resolve().parent
        status=root/'runs/campaign_status.json'
        temporary=status.with_suffix('.tmp')
        import os
        temporary.write_text(json.dumps(dict(pid=os.getpid(),seed=seed,stage=stage,
                                            folder=folder.as_posix(),state='running')),encoding='utf8')
        temporary.replace(status)
        job=preset(bonus)
        job["environment"].update(stage=stage,channel_mode=channel,c_signal=cost,seed=seed)
        if source:
            job["source"]=str(source/'checkpoints/latest.pt')
        checkpoint=folder/'checkpoints/latest.pt'
        if not folder.exists():
            run(folder,job)
        elif not checkpoint.exists() or torch.load(checkpoint,map_location="cpu",weights_only=True)['world_steps']<job['total_steps']:
            resume_stage(folder,job)
        data=torch.load(checkpoint,map_location="cpu",weights_only=True)
        from config import EnvConfig,PPOConfig
        if (data["world_steps"]<job["total_steps"]
                or EnvConfig(**data['env_config'])!=EnvConfig(**job['environment'])
                or PPOConfig(**data['ppo_config'])!=PPOConfig(**job['ppo'])):
            raise RuntimeError(f"Incomplete or incompatible stage {folder}")
        if not (folder/'eval_final/metrics.json').exists():
            subprocess.run([sys.executable,'-B','-u','eval.py',str(checkpoint),
                            '--output',str(folder/'eval_final'),'--device','cpu',
                            '--batch-size','100','--episodes','100'],check=True)
        subprocess.run([sys.executable,'-B','report.py'],check=True)
    temporary.write_text(json.dumps(dict(pid=os.getpid(),seed=seed,state='completed')),encoding='utf8')
    temporary.replace(status)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--limit',type=int,default=8)
    args=parser.parse_args()
    if not 0<=args.start<args.limit<=8:
        parser.error('Use 0 <= start < limit <= 8')
    for seed in args.seeds:
        campaign(seed,args.start,args.limit)
