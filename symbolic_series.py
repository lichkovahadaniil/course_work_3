"""Independent initializations followed by physical-maze transfer."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
import torch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--steps',type=int,default=20_000_000)
    parser.add_argument('--wait-control',action='store_true')
    args=parser.parse_args()
    if args.wait_control:
        while not Path('runs/symbolic_choice_none_seed42/evaluation.json').exists():
            time.sleep(5)
    status=Path('runs/symbolic_campaign.json')
    for seed in args.seeds:
        source=None
        for task in ('choice','maze'):
            folder=Path('runs')/f'symbolic_{task}_required_seed{seed}'
            status.write_text(json.dumps(dict(state='running',seed=seed,task=task,folder=str(folder))),encoding='utf8')
            if not (folder/'evaluation.json').exists():
                if folder.exists():
                    raise RuntimeError(f'Inspect incomplete stage before restarting: {folder}')
                command=[sys.executable,'-B','-u','symbolic_train.py','--folder',str(folder),
                         '--task',task,'--seed',str(seed),'--batch-size','1024',
                         '--steps',str(args.steps),'--require-message']
                if source:
                    command+=['--source',str(source)]
                subprocess.run(command,check=True)
            report=json.loads((folder/'evaluation.json').read_text())
            subprocess.run([sys.executable,'-B','symbolic_report.py'],check=True)
            if not report['acceptance']['passed']:
                status.write_text(json.dumps(dict(state='needs_investigation',seed=seed,task=task)),encoding='utf8')
                raise RuntimeError(f'Protocol acceptance failed in {folder}')
            source=folder/'checkpoints/latest.pt'
    status.write_text(json.dumps(dict(state='completed',seeds=args.seeds,steps_per_stage=args.steps)),encoding='utf8')


if __name__=='__main__':
    main()
