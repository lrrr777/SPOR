#!/usr/bin/env python3
"""Unpack selected public scene archives and optionally prepare loader paths."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spor.data import Dataset,ensure_scene_payload,prepare_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--scenes',type=int,nargs='+',required=True)
    p.add_argument('--annotations',action='store_true',help='Also extract evaluation labels; not needed for training')
    p.add_argument('--annotations-only',action='store_true',help='Prepare labels without downloading/unpacking counts')
    p.add_argument('--runtime-root',type=Path,help='Optional legacy loader cache')
    p.add_argument('--cache-root',type=Path,help='TXT/TXT.GZ -> NPZ cache; runtime root is required')
    p.add_argument('--source-map',type=Path,help='Local staging only')
    a=p.parse_args()
    if a.annotations_only and a.runtime_root:p.error('--annotations-only does not prepare a training runtime')
    if a.cache_root and not a.runtime_root:p.error('--cache-root requires --runtime-root')
    if any(n<1 or n>54 for n in a.scenes):p.error('Scenes must be in 1..54')
    dataset=Dataset(a.data_root,a.source_map)
    for n in a.scenes:
        scene=f'scene_{n:03d}'
        result=ensure_scene_payload(dataset,scene,a.annotations or a.annotations_only,transients=not a.annotations_only)
        if a.runtime_root:
            result['runtime_scene']=str(prepare_scene(dataset,scene,a.runtime_root,a.cache_root))
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
