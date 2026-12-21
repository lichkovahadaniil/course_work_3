"""Regenerate all measurements in a new directory without overwriting prior runs."""
import argparse
from pathlib import Path
from ecosystem_eval import run
from ecosystem_packet_eval import run as packet_run
from ecosystem_report import report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    root = p.parse_args().folder
    root.mkdir(parents=True, exist_ok=False)
    for s, full_seed, packet_seed in ((42,3571,8383),(37,5897,9793)):
        run(root/f'map_eval_{s}', seed=full_seed, hare_seed=s)
        for event in ('food','alarm','wolf'):
            packet_run(root/f'map_unit_{event}_{s}', s, packet_seed, event)
    (root/'ECOSYSTEM_RESULTS.md').write_text(report(root),encoding='utf8')
