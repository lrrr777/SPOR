#!/usr/bin/env python3
"""Download only selected public scenes. --plan prints paths without networking."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-id',required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--scenes',type=int,nargs='+',required=True)
    p.add_argument('--revision',help='Use the published immutable commit for reproduction')
    p.add_argument('--annotations',action='store_true')
    p.add_argument('--livox-gt',action='store_true',help='Frozen rear Livox caches, not raw scans')
    p.add_argument('--livox-raw',action='store_true',help='Optional acquisition archive')
    p.add_argument('--plan',action='store_true')
    a=p.parse_args()
    if any(n<1 or n>54 for n in a.scenes):p.error('Scenes must be in 1..54')
    patterns=['README.md','metadata/*','splits/*/*','checksums/*.json','checksums/*.txt']
    for n in a.scenes:
        scene=f'scene_{n:03d}'
        patterns.extend([f'scenes/{scene}/calibration/*',f'scenes/{scene}/poses/*',f'scenes/{scene}/transients/*',f'transients/{scene}.zip'])
        if a.annotations:patterns.extend([f'annotations/{scene}.zip',f'scenes/{scene}/annotations/*'])
        if a.livox_gt and n>=36:patterns.append(f'references/livox/{scene}/*')
        if a.livox_raw:patterns.extend([f'raw/livox/{scene}.zip',f'raw/livox/{scene}/*'])
    if a.plan:
        print(json.dumps({'repo_id':a.repo_id,'revision':a.revision,'allow_patterns':patterns,'network_used':False},indent=2));return
    from huggingface_hub import snapshot_download
    result=snapshot_download(repo_id=a.repo_id,repo_type='dataset',revision=a.revision,
                             local_dir=a.data_root,allow_patterns=patterns)
    print(result)


if __name__=='__main__':main()
