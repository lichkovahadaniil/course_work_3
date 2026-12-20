"""Repeat the environment CUDA throughput test after the queued experiment exits."""
import argparse
from pathlib import Path
import subprocess
import sys

from prey_gap_followup import wait_for_process


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid',type=int,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    print(f'Waiting for experiment controller PID {args.pid}',flush=True)
    wait_for_process(args.pid)
    subprocess.run([sys.executable,'-B','-m','unittest','-v',
                    'test_env.EnvironmentTest.test_100_random_steps_and_fps'],cwd=root,check=True)


if __name__=='__main__':
    main()
