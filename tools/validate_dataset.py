#!/usr/bin/env python3
"""Check frame IDs, split order, poses, and calibration against the paper data contract."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spor.data import Dataset, ensure_scene_payload
from spor.contract import validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--scenes', type=int, nargs='+', default=list(range(1, 55)))
    p.add_argument('--archives', action='store_true', help='Also check selected histogram archive members and checksums')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if any(n < 1 or n > 54 for n in a.scenes):
        p.error('Scenes must be 1--54')
    dataset = Dataset(a.data_root)
    report = validate(dataset, a.scenes, ROOT/'manifests/paper_data_contract.json')
    if a.archives:
        report['archives'] = [ensure_scene_payload(dataset, f'scene_{n:03d}') for n in a.scenes]
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
