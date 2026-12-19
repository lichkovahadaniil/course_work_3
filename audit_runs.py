"""Re-evaluate the staged seed-42 campaign with a recorded analysis version."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import torch

from series import stages


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    for folder,*_ in stages(args.seed):
        checkpoint=folder/'checkpoints/latest.pt'
        while True:
            if checkpoint.exists():
                saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
                if saved['world_steps']>=10_000_000:
                    break
            if not args.wait:
                break
            time.sleep(10)
        if not checkpoint.exists() or saved['world_steps']<10_000_000:
            continue
        output=folder/'eval_audit_v2'
        if (output/'metrics.json').exists():
            continue
        subprocess.run([sys.executable,'-B','-u','eval.py',str(checkpoint),'--output',str(output),
                        '--device','cpu','--batch-size','100','--episodes','100'],check=True)
        subprocess.run([sys.executable,'-B','report.py'],check=True)


if __name__=='__main__':
    main()
