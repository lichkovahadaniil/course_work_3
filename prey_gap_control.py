"""Run a single geometry control after the completed communication evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from prey_gap_followup import wait_for_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid',type=int,required=True,help='PID of the evaluation follow-up')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = root/'runs/prey_gap_open_seed42'
    target = root/'runs/prey_gap_nogeom_seed42'
    print(f'Waiting for follow-up PID {args.pid}',flush=True)
    wait_for_process(args.pid)
    metrics = source/'gap_final_eval/metrics.json'
    if not metrics.exists() or not (source/'GAP_RESULTS.md').exists():
        print('First run or its complete evaluation is missing; no control started',flush=True)
        return
    report = json.loads(metrics.read_text(encoding='utf8'))
    no_geometry = report['comparisons']['normal_minus_no_geometry']['initial_patch_eaten']
    swap = report['comparisons']['normal_minus_swapped']['initial_patch_eaten']
    if not (no_geometry['ci95_low'] > 0 and swap['ci95_low'] <= 0 <= swap['ci95_high']):
        print('Predefined geometry-control trigger was not met; no control started',flush=True)
        return
    if target.exists():
        raise FileExistsError(f'Will not overwrite existing run: {target}')
    print('Geometry effect present and swap effect unresolved; training one geometry=none control',flush=True)
    subprocess.run([sys.executable,'-B','-u','prey_train.py','--folder',str(target),
                    '--steps','10000000','--batch','384','--seed','42',
                    '--scenario','information_gap','--max-steps','80','--geometry','none'],
                   cwd=root,check=True)
    checkpoint = target/'checkpoints/latest.pt'
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['world_steps'] < 10_000_000:
        print('Control training stopped early; no evaluation started',flush=True)
        return
    subprocess.run([sys.executable,'-B','-u','prey_gap_eval.py',str(checkpoint),
                    '--output',str(target/'gap_final_eval'),'--episodes','512',
                    '--seed','1729','--device','cpu'],cwd=root,check=True)
    subprocess.run([sys.executable,'-B','-u','prey_gap_probe.py',str(checkpoint),
                    '--output',str(target/'gap_final_eval/sender_probe_templates.json')],cwd=root,check=True)
    subprocess.run([sys.executable,'-B','-u','eval.py',str(checkpoint),
                    '--output',str(target/'evaluation'),'--episodes','100','--batch-size','100',
                    '--seed','1729','--device','cpu'],cwd=root,check=True)
    print('Geometry control and evaluation complete',flush=True)


if __name__ == '__main__':
    main()
