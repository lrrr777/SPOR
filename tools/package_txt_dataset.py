#!/usr/bin/env python3
"""Stage one lossless raw-TXT ZIP per scene. Default: dry run.

Local index columns: scene_id,frame_id,source_txt. Original TXT is never changed.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import hashlib
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spor.histograms import compress_txt,read_counts,read_zip_counts,sha256,checked_zip_info


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def csv_out(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def safe(row):
    scene,frame=row['scene_id'],row['frame_id']
    if not scene.startswith('scene_') or not scene[6:].isdigit() or not 1<=int(scene[6:])<=54:
        raise ValueError('Invalid scene_id')
    if not frame or any(c in frame for c in '/\\') or frame in ('.','..'):
        raise ValueError('Invalid frame_id')


def raw_relative(row,layout='frame-gzip'):
    safe(row)
    suffix='.txt' if layout=='scene-zip' else '.txt.gz'
    return f"scenes/{row['scene_id']}/transients/{row['frame_id']}{suffix}"


def write_metadata(template,out,frames,records,layout='frame-gzip',archives=None):
    archives=archives or {}
    published=[]
    for row in frames:
        zipped=layout=='scene-zip'
        r=dict(row);r.update(histogram_path=raw_relative(row,layout),
            histogram_archive=f"transients/{row['scene_id']}.zip" if zipped else '',
            payload_format='txt-in-scene-zip' if zipped else 'txt.gz')
        r.update({k:records.get((r['scene_id'],r['frame_id']),{}).get(k,'')
                  for k in ['source_txt_sha256','source_txt_bytes','payload_sha256','payload_bytes']})
        if zipped:
            archive=archives.get(row['scene_id'],{})
            r.update(member_sha256=r['source_txt_sha256'],archive_sha256=archive.get('sha256',''),archive_bytes=archive.get('bytes',''))
        published.append(r)
    csv_out(out/'metadata/frames.csv',published)
    missing=[r for r in published if r.get('annotation_status')!='complete']
    if missing:csv_out(out/'metadata/missing_annotations.csv',missing)
    for split in ['train','test']:
        csv_out(out/'splits/paper-v2-livox-20261208'/(split+'.csv'),[r for r in published if r['split']==split])
    pathmap={(r['scene_id'],r['frame_id']):r['histogram_path'] for r in published}
    for p in template.glob('scenes/*/poses/*.json'):
        obj=json.loads(p.read_text(encoding='utf-8'))
        for f in obj.get('frames',[]):
            key=(p.parents[1].name,f.get('frame_id'))
            if key in pathmap:f['file_path']=pathmap[key]
        atomic_json(out/p.relative_to(template),obj)
    version=json.loads((template/'metadata/dataset_version.json').read_text(encoding='utf-8'))
    version.update(storage_profile='raw-txt-scene-zip-v1' if layout=='scene-zip' else 'raw-txt-gzip-v1',
                   histogram_payloads_materialized=False,
                   raw_txt_gzip_payloads_materialized=len(records) if layout=='frame-gzip' else 0,
                   raw_txt_scene_archives_materialized=len(archives),
                   training_NPZ='derived locally from raw TXT streams using historical float32 conversion')
    atomic_json(out/'metadata/dataset_version.json',version)


def stage_scene_zip(out,scene,rows,local,verify_numeric):
    """Build atomically, or verify/adopt a complete existing archive on resume."""
    relative=f'transients/{scene}.zip';destination=out/relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    expected_members={raw_relative(r,'scene-zip') for r in rows}
    if not destination.is_file():
        fd,name=tempfile.mkstemp(prefix='.'+scene+'.',suffix='.zip.part',dir=destination.parent)
        os.close(fd);temp=Path(name)
        try:
            with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
                for row in rows:
                    source=local[(row['scene_id'],row['frame_id'])]
                    before=(source.stat().st_size,source.stat().st_mtime_ns)
                    info=zipfile.ZipInfo(raw_relative(row,'scene-zip'),date_time=(2026,12,8,0,0,0))
                    info.compress_type=zipfile.ZIP_DEFLATED;info._compresslevel=6
                    with source.open('rb') as src,z.open(info,'w',force_zip64=True) as dst:
                        shutil.copyfileobj(src,dst,8*1024**2)
                    if before!=(source.stat().st_size,source.stat().st_mtime_ns):raise RuntimeError('TXT changed while packing')
            # Validation happens before committing the final archive name.
            records=verify_scene_zip(temp,rows,local,verify_numeric)
            if destination.exists():raise FileExistsError(destination)
            os.replace(temp,destination)
        finally:temp.unlink(missing_ok=True)
    else:
        records=verify_scene_zip(destination,rows,local,verify_numeric)
    archive={'scene_id':scene,'path':relative,'bytes':destination.stat().st_size,
             'sha256':sha256(destination),'members':len(expected_members),'original_TXT_round_trip_verified':True}
    return records,archive


def verify_scene_zip(path,rows,local,verify_numeric):
    result=[]
    expected_members={raw_relative(r,'scene-zip') for r in rows}
    with zipfile.ZipFile(path) as z:
        if set(z.namelist())!=expected_members or len(z.namelist())!=len(expected_members):
            raise ValueError('Scene archive does not match frozen frame membership')
        for row in rows:
            member=raw_relative(row,'scene-zip');source=local[(row['scene_id'],row['frame_id'])]
            info=checked_zip_info(z,member)
            source_hash=sha256(source)
            if verify_numeric:
                counts,member_hash=read_zip_counts(path,member,row['height'],row['width'],row['n_bins'])
                shape=list(counts.shape);del counts
            else:
                digest=hashlib.sha256()
                with z.open(info) as src:
                    for chunk in iter(lambda:src.read(8*1024**2),b''):digest.update(chunk)
                member_hash=digest.hexdigest();shape=None
            if source_hash!=member_hash or info.file_size!=source.stat().st_size:
                raise ValueError('Original/archived TXT mismatch: '+member)
            rec={'scene_id':row['scene_id'],'frame_id':row['frame_id'],'path':member,
                 'archive':f"transients/{row['scene_id']}.zip",'source_txt_sha256':source_hash,
                 'source_txt_bytes':info.file_size,'payload_sha256':member_hash,'payload_bytes':info.file_size,
                 'zip_round_trip_verified':True,'numeric_shape_verified':bool(verify_numeric)}
            if shape:rec.update(shape=shape,dtype='float32')
            result.append(rec)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata-root',type=Path,required=True,help='Extracted frozen metadata/calibration package')
    p.add_argument('--input-index',type=Path,required=True,help='Local-only CSV, never uploaded')
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--scenes',type=int,nargs='+')
    p.add_argument('--format',choices=['scene-zip','frame-gzip'],default='scene-zip',help='Default: one ZIP per scene; frame-gzip is legacy only')
    p.add_argument('--verify-numeric',action='store_true',help='Parse every selected TXT member as float32; validate shape/count domain')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();template=a.metadata_root.resolve();out=a.output_root.resolve()
    if template==out or template.is_relative_to(out) or out.is_relative_to(template):
        p.error('Use separate non-nested metadata and output directories')
    if a.input_index.resolve().is_relative_to(out):p.error('Keep the local source index outside the upload folder')
    frames=read_csv(template/'metadata/frames.csv')
    for r in frames:safe(r)
    if len({(r['scene_id'],r['frame_id']) for r in frames})!=len(frames):raise ValueError('Duplicate canonical frame')
    selected={f'scene_{n:03d}' for n in a.scenes} if a.scenes else {r['scene_id'] for r in frames}
    if selected-{r['scene_id'] for r in frames}:p.error('Unlisted scenes selected')
    local={}
    for row in read_csv(a.input_index):
        key=(row['scene_id'],row['frame_id'])
        if key in local:raise ValueError('Ambiguous local source: '+str(key))
        local[key]=Path(row['source_txt'])
    target=[r for r in frames if r['scene_id'] in selected]
    for r in target:
        source=local.get((r['scene_id'],r['frame_id']))
        if not source or not source.is_file() or source.suffix.lower()!='.txt':
            raise FileNotFoundError('Missing original TXT for '+str((r['scene_id'],r['frame_id'])))
        if source.stem!=r['frame_id']:raise ValueError('Source basename differs from frozen frame_id; verify identity rather than guessing')
    report={'mode':'BUILD' if a.execute else 'DRY_RUN','scenes':sorted(selected),'selected_frames':len(target),
            'source_bytes':sum(local[(r['scene_id'],r['frame_id'])].stat().st_size for r in target),
            'format':a.format,'raw_byte_lossless_compression':True,'numeric_validation_requested':a.verify_numeric,
            'external_upload':False,'original_deletion':False}
    print(json.dumps(report,indent=2),flush=True)
    if not a.execute:return
    origin=sha256(template/'metadata/frames.csv')
    config_path=out/'metadata/PREPARATION_ORIGIN.json'
    profile='raw-txt-scene-zip-v1' if a.format=='scene-zip' else 'raw-txt-gzip-v1'
    if config_path.exists():
        old=json.loads(config_path.read_text())
        if old['frozen_frames_sha256']!=origin or old['storage_profile']!=profile:
            raise ValueError('Frozen metadata or packaging profile changed; use a new staging directory')
    else:
        if out.exists() and any(out.iterdir()):raise FileExistsError('Use an empty upload staging folder')
        out.mkdir(parents=True,exist_ok=True)
        for pattern in ['metadata/*','scenes/*/calibration/*']:
            for src in template.glob(pattern):
                if not src.is_file():continue
                dst=out/src.relative_to(template);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        atomic_json(config_path,{'frozen_frames_sha256':origin,'storage_profile':profile})
    records_path=out/'checksums/txt_payloads.json'
    prior=json.loads(records_path.read_text())['frames'] if records_path.exists() else []
    records={(r['scene_id'],r['frame_id']):r for r in prior}
    if a.format=='scene-zip':
        old_state=json.loads(records_path.read_text()) if records_path.exists() else {}
        archives={r['scene_id']:r for r in old_state.get('archives',[])}
        write_metadata(template,out,frames,records,a.format,archives)
        for scene in sorted(selected):
            rr,archive=stage_scene_zip(out,scene,[r for r in target if r['scene_id']==scene],local,a.verify_numeric)
            for r in rr:
                key=(r['scene_id'],r['frame_id'])
                # A checksum-only resume must not downgrade previous numeric validation.
                if records.get(key,{}).get('numeric_shape_verified') and not a.verify_numeric:
                    r.update(numeric_shape_verified=True,shape=records[key]['shape'],dtype='float32')
                records[key]=r
            archives[scene]=archive
            atomic_json(records_path,{'frames':list(records.values()),'archives':list(archives.values())})
            write_metadata(template,out,frames,records,a.format,archives)
            numeric=sum(bool(r.get('numeric_shape_verified')) for r in records.values())
            status={'canonical_frames':len(frames),'compressed_frames':len(records),'numerically_validated_frames':numeric,
                'completed_scene_archives':len(archives),'expected_scene_archives':len({r['scene_id'] for r in frames}),
                'all_canonical_front_payloads_ready':len(records)==numeric==len(frames),
                'storage_profile':profile,'annotations_added':False,'Livox_raw_added':False,
                'Livox_frozen_reference_added':False,'external_upload':False,'license_approved':False}
            atomic_json(out/'metadata/STAGING_STATUS.json',status)
            print('COMPLETE',scene,archive['bytes'],'bytes;',len(rr),'TXT members',flush=True)
        print(json.dumps(status,indent=2));return
    write_metadata(template,out,frames,records)
    for row in target:
        key=(row['scene_id'],row['frame_id']);source=local[key];relative=raw_relative(row);destination=out/relative
        if key in records:
            rec=records[key]
            if sha256(source)!=rec['source_txt_sha256'] or not destination.is_file() or sha256(destination)!=rec['payload_sha256']:
                raise ValueError('Source/staged bytes changed; do not overwrite: '+relative)
        else:
            rec=dict(scene_id=key[0],frame_id=key[1],path=relative,**compress_txt(source,destination))
        if a.verify_numeric:
            counts=read_counts(destination,row['height'],row['width'],row['n_bins'])
            rec.update(numeric_shape_verified=True,shape=list(counts.shape),dtype='float32')
            del counts
        records[key]=rec
        atomic_json(records_path,{'frames':list(records.values())})
        write_metadata(template,out,frames,records)
        print('COMPLETE',key[0],key[1],rec['payload_bytes'],flush=True)
    numeric=sum(bool(r.get('numeric_shape_verified')) for r in records.values())
    status={'canonical_frames':len(frames),'compressed_frames':len(records),'numerically_validated_frames':numeric,
            'all_canonical_front_payloads_ready':len(records)==numeric==len(frames),
            'annotations_added':False,'Livox_raw_added':False,'Livox_frozen_reference_added':False,
            'external_upload':False,'license_approved':False}
    atomic_json(out/'metadata/STAGING_STATUS.json',status)
    print(json.dumps(status,indent=2))


if __name__=='__main__':main()
