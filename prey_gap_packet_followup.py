"""Evaluate the first packet after a previously started follow-up completes."""
import argparse
from pathlib import Path
import subprocess
import sys

from prey_gap_followup import wait_for_process


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid',type=int,required=True)
    p.add_argument('--folder',type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    folder=args.folder.resolve()
    if not folder.is_relative_to(root/'runs'):
        p.error('Folder must be inside runs')
    print(f'Waiting for evaluation PID {args.pid}',flush=True)
    wait_for_process(args.pid)
    if not (folder/'GAP_RESULTS.md').exists():
        print('Training or evaluation incomplete; packet evaluation skipped',flush=True)
        return
    subprocess.run([sys.executable,'-B','-u','prey_gap_packet_eval.py',
                    str(folder/'checkpoints/latest.pt'),'--output',
                    str(folder/'gap_final_eval/first_packet_eval.json'),
                    '--episodes','512','--seed','1729'],cwd=root,check=True)


if __name__=='__main__':
    main()
