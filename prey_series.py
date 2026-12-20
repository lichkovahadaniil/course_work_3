"""Evaluate a completed hare run and train the no-communication control."""
import argparse
from pathlib import Path
import subprocess
import sys
import torch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=10_000_000)
    parser.add_argument('--batch',type=int,default=384)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    for suffix,muted in (('open',False),('muted',True)):
        folder=Path('runs')/f'prey_{suffix}_seed{args.seed}'
        checkpoint=folder/'checkpoints/latest.pt'
        if not folder.exists():
            command=[sys.executable,'-B','-u','prey_train.py','--folder',str(folder),
                     '--steps',str(args.steps),'--batch',str(args.batch),'--seed',str(args.seed)]
            if muted:
                command+=['--muted']
            subprocess.run(command,check=True)
        if not checkpoint.exists() or torch.load(checkpoint,map_location='cpu',weights_only=True)['world_steps']<args.steps:
            raise RuntimeError(f'Incomplete training: {folder}')
        output=folder/'evaluation'
        if not (output/'metrics.json').exists():
            subprocess.run([sys.executable,'-B','-u','eval.py',str(checkpoint),'--output',str(output),
                            '--device','cpu','--episodes','100','--batch-size','100'],check=True)
    subprocess.run([sys.executable,'-B','prey_report.py'],check=True)


if __name__=='__main__':
    main()
