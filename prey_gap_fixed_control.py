"""Test one fixed-orientation curriculum only when rotated coding stays unresolved."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from prey_gap_followup import wait_for_process


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid',type=int,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    source=root/'runs/prey_gap_blind_nogeom_seed42'
    target=root/'runs/prey_gap_blind_fixed_seed42'
    print(f'Waiting for first-packet evaluation PID {args.pid}',flush=True)
    wait_for_process(args.pid)
    final=source/'gap_final_eval/metrics.json'
    packet=source/'gap_final_eval/first_packet_eval.json'
    if not final.exists() or not packet.exists() or not (source/'GAP_RESULTS.md').exists():
        print('Earlier training or evaluations incomplete; fixed-orientation run skipped',flush=True)
        return
    x=json.loads(final.read_text(encoding='utf8'))['comparisons']['normal_minus_swapped']['initial_patch_eaten']
    first=json.loads(packet.read_text(encoding='utf8'))['comparisons']['swapped']['correct_side_action_probability']
    if first is None or first['ci95'] is None or not (x['ci95_low']<=0<=x['ci95_high']
                                                       and first['ci95'][0]<=0<=first['ci95'][1]):
        print('Predefined unresolved-code condition not met; fixed-orientation run skipped',flush=True)
        return
    if target.exists():
        raise FileExistsError(f'Will not overwrite existing run: {target}')
    print('Code effects unresolved: testing fixed orientation on seed 42',flush=True)
    trainer=subprocess.Popen([sys.executable,'-B','-u','prey_train.py','--folder',str(target),
                              '--steps','10000000','--batch','384','--seed','42',
                              '--scenario','information_gap_blind_fixed','--max-steps','80',
                              '--geometry','none'],cwd=root)
    subprocess.run([sys.executable,'-B','-u','prey_gap_followup.py','--pid',str(trainer.pid),
                    '--folder',str(target)],cwd=root,check=True)
    trainer.wait()
    if not (target/'GAP_RESULTS.md').exists():
        print('Training stopped or follow-up incomplete; rotated holdout skipped',flush=True)
        return
    subprocess.run([sys.executable,'-B','-u','prey_gap_eval.py',str(target/'checkpoints/latest.pt'),
                    '--output',str(target/'rotated_holdout'),'--episodes','512','--seed','1729',
                    '--device','cpu','--rotated-holdout'],cwd=root,check=True)
    print('Fixed-orientation control and rotated holdout complete',flush=True)


if __name__=='__main__':
    main()
