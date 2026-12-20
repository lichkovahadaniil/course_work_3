"""Create the planned comparison after the second rotated evaluation finishes."""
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
    if not (root/'runs/prey_gap_urgent_anneal_seed42/rotated_holdout/metrics.json').exists():
        print('Second run or rotated evaluation incomplete; comparison skipped',flush=True)
        return
    subprocess.run([sys.executable,'-B','-u','prey_gap_entropy_report.py'],cwd=root,check=True)


if __name__=='__main__':
    main()
