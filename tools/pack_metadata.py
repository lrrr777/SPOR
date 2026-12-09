#!/usr/bin/env python3
"""Create the small shared metadata/calibration package; no measurement copies."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    a=p.parse_args();root=a.data_root.resolve()
    files=sorted([p for pattern in ['metadata/*','splits/*/*','scenes/*/calibration/*','scenes/*/poses/*']
                  for p in root.glob(pattern) if p.is_file()])
    if not (root/'metadata/frames.csv').is_file():
        raise FileNotFoundError('Canonical metadata is missing')
    out=root/'metadata_and_calibration.zip'
    if out.exists():raise FileExistsError(out)
    members=[{'destination':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,
              'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:z.write(f,f.relative_to(root).as_posix())
        z.writestr('checksums/metadata_members.json',json.dumps({'members':members},indent=2)+'\n')
    digest=hashlib.sha256(out.read_bytes()).hexdigest()
    checks=root/'checksums';checks.mkdir(exist_ok=True)
    (checks/'METADATA_SHA256.txt').write_text(digest+'  '+out.name+'\n')
    print(json.dumps({'archive':str(out),'files':len(files),'bytes':out.stat().st_size,
                      'sha256':digest,'measurements_or_annotations_included':False},indent=2))


if __name__=='__main__':main()
