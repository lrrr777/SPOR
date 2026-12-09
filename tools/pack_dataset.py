#!/usr/bin/env python3
"""Build scene-sharded local dataset ZIPs from an explicit source manifest.

Default is inventory only. No deletion, network access, or external upload.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import os
import zipfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--source-manifest', type=Path, required=True, help='CSV: source,destination,archive,role,source_bytes')
    p.add_argument('--scenes', nargs='+', type=int)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    root = a.data_root.resolve()
    with a.source_manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    selected = None if not a.scenes else {f'scene_{i:03d}' for i in a.scenes}
    groups = collections.defaultdict(list)
    destinations = set()
    for r in rows:
        member = PurePosixPath(r['destination'])
        archive = PurePosixPath(r['archive'])
        if member.is_absolute() or archive.is_absolute() or '..' in member.parts or '..' in archive.parts:
            raise ValueError('Unsafe archive member or destination')
        if selected is not None and not (set(member.parts) & selected):
            continue
        if r['destination'] in destinations:
            raise ValueError('Duplicate payload destination')
        destinations.add(r['destination'])
        source = Path(r['source'])
        if not source.is_file() or source.stat().st_size != int(r['source_bytes']):
            raise ValueError('Missing or changed source: '+str(source))
        groups[r['archive']].append(r)
    if not groups:
        raise ValueError('No payload selected')
    inventory = {'mode': 'BUILD' if a.execute else 'DRY_RUN', 'archives': len(groups),
                 'payload_files': sum(len(v) for v in groups.values()),
                 'uncompressed_source_bytes': sum(int(r['source_bytes']) for v in groups.values() for r in v),
                 'compression': 'NPZ stored; semantic NPY Deflate level1', 'uploads': False, 'source_deletion': False}
    print(json.dumps(inventory, indent=2), flush=True)
    if not a.execute:
        return
    # Preflight all outputs before writing the first archive. Never overwrite a prior run.
    for archive in groups:
        out = root/archive
        if out.exists() or out.with_suffix(out.suffix+'.part').exists():
            raise FileExistsError(out)
    members, archives = [], []
    for archive, rr in sorted(groups.items()):
        out = root/archive
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(out.suffix+'.part')
        with zipfile.ZipFile(temp, 'w', allowZip64=True, compresslevel=1) as z:
            for r in rr:
                source = Path(r['source'])
                before = (source.stat().st_size, source.stat().st_mtime_ns)
                info = zipfile.ZipInfo(r['destination'], date_time=(2026,12,8,0,0,0))
                info.compress_type = zipfile.ZIP_DEFLATED if source.suffix == '.npy' else zipfile.ZIP_STORED
                info._compresslevel = 1
                h = hashlib.sha256()
                with source.open('rb') as src, z.open(info, 'w', force_zip64=True) as dst:
                    for chunk in iter(lambda: src.read(8*1024**2), b''):
                        h.update(chunk)
                        dst.write(chunk)
                if before != (source.stat().st_size, source.stat().st_mtime_ns):
                    raise RuntimeError('Source changed during read: '+str(source))
                members.append({'destination': r['destination'], 'archive': archive,
                                'bytes': before[0], 'sha256': h.hexdigest()})
        os.replace(temp, out)
        archives.append({'archive': archive, 'bytes': out.stat().st_size, 'sha256': sha(out)})
        print('COMPLETE', archive, archives[-1]['bytes'], flush=True)
    checks = root/'checksums'
    checks.mkdir(exist_ok=True)
    tag = 'all' if selected is None else '_'.join(sorted(selected))
    result = checks/f'payload_{tag}.json'
    if result.exists():
        raise FileExistsError(result)
    result.write_text(json.dumps({'inventory': inventory, 'members': members, 'archives': archives}, indent=2)+'\n')
    (checks/f'SHA256SUMS_{tag}.txt').write_text(''.join(r['sha256']+'  '+r['archive']+'\n' for r in archives))


if __name__ == '__main__':
    main()
