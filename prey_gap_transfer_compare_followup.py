"""Write the before/after transfer comparison once held-out rotations finish."""
import argparse
from pathlib import Path
import subprocess
import sys
from prey_gap_followup import wait_for_process


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid',type=int,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    print(f'Waiting for rotated evaluation PID {args.pid}',flush=True)
    wait_for_process(args.pid)
    if not (root/'runs/prey_gap_transfer_seed42/rotated_holdout/metrics.json').exists():
        print('Training or holdout incomplete; comparison skipped',flush=True)
        return
    subprocess.run([sys.executable,'-B','-u','prey_gap_transfer_report.py'],cwd=root,check=True)


if __name__=='__main__':
    main()
