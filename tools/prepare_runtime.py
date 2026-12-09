#!/usr/bin/env python3
"""Prepare storage-path adapters only; never re-estimate calibration or AABBs."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spor.data import Dataset,prepare_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--runtime-root',type=Path,required=True)
    p.add_argument('--cache-root',type=Path)
    p.add_argument('--scene',type=int,required=True)
    p.add_argument('--source-map',type=Path,help='Optional local staging map; not needed after dataset extraction')
    a=p.parse_args();scene=f'scene_{a.scene:03d}'
    d=Dataset(a.data_root,a.source_map)
    root=prepare_scene(d,scene,a.runtime_root,a.cache_root)
    print(json.dumps({'runtime_scene':str(root),'train_views':len(d.split(scene,'train')),'test_views':len(d.split(scene,'test')),'calibration_or_AABB_reestimated':False},indent=2))


if __name__=='__main__':main()
