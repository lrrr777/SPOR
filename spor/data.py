"""Canonical frame/calibration access without machine-specific paths."""
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile

import numpy as np


class Dataset:
    def __init__(self, root, source_map=None):
        self.root=Path(root).resolve()
        with (self.root/'metadata/frames.csv').open(encoding='utf-8-sig',newline='') as f:
            self.frames=list(csv.DictReader(f))
        for row in self.frames:
            if not re.fullmatch(r'scene_\d{3}',row['scene_id']):raise ValueError('Unsafe scene identifier')
            if not row['frame_id'] or any(c in row['frame_id'] for c in '/\\') or row['frame_id'] in ('.','..'):
                raise ValueError('Unsafe frame identifier')
        self.sources={}
        if source_map:
            with Path(source_map).open(encoding='utf-8-sig',newline='') as f:
                self.sources={r['destination']:Path(r['source']) for r in csv.DictReader(f)}

    def path(self, relative):
        relative=str(relative)
        parsed=PurePosixPath(relative)
        if not relative or parsed.is_absolute() or '..' in parsed.parts or '\\' in relative:
            raise ValueError('Dataset paths must be relative to the dataset root: '+relative)
        p=self.root/relative
        return p if p.is_file() else self.sources.get(relative,p)

    def split(self, scene, split):
        return sorted([r for r in self.frames if r['scene_id']==scene and r['split']==split],key=lambda r:int(r['split_index_0based']))

    def poses(self, scene, split):
        return json.loads((self.root/'scenes'/scene/'poses'/('transforms_'+split+'.json')).read_text())['frames']

    def calibration(self, scene):
        root=self.root/'scenes'/scene/'calibration'
        with np.load(root/'intrinsics_numeric.npz',allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        return data,json.loads((root/'metadata.json').read_text())

    def annotation_paths(self, frame):
        prefix=frame['annotation_prefix']
        return self.path(prefix+'_recon_gt.npz'),self.path(prefix+'_semantic.npy')

    def training_histogram(self,frame,cache_root):
        source=self.path(frame['histogram_path'])
        zipped=_in_scene_text_zip(frame) and not source.is_file()
        if zipped:source=self.path(frame['histogram_archive'])
        if not source.is_file():raise FileNotFoundError(source)
        if source.suffix.lower()=='.npz':return source.resolve()
        from .histograms import convert_txt
        destination=Path(cache_root)/frame['scene_id']/(frame['frame_id']+'.npz')
        convert_txt(source,destination,frame['height'],frame['width'],frame['n_bins'],
                    expected_sha256=(frame.get('member_sha256') or frame.get('source_txt_sha256') or frame.get('payload_sha256') or None)
                    if zipped else (frame.get('payload_sha256') or None),
                    zip_member=frame['histogram_path'] if zipped else None)
        return destination.resolve()


def _in_scene_text_zip(frame):
    return frame.get('payload_format')=='txt-in-scene-zip' or (
        PurePosixPath(frame.get('histogram_path','')).suffix.lower()=='.txt'
        and frame.get('histogram_archive','').lower().endswith('.zip'))


def _extract_members(dataset, archive_relative, members):
    """Extract only manifest-selected regular files, without overwriting data."""
    archive=dataset.path(archive_relative)
    if not archive.is_file():
        raise FileNotFoundError('Download '+archive_relative+' into '+str(dataset.root))
    expected={}
    checks=dataset.root/'checksums'
    if checks.is_dir():
        for p in sorted(checks.glob('payload_*.json')):
            obj=json.loads(p.read_text())
            expected.update({r['destination']:r['sha256'] for r in obj.get('members',[])})
    extracted=[]
    with zipfile.ZipFile(archive) as z:
        for member in members:
            destination=dataset.path(member)
            if destination.is_file():
                continue
            if not destination.resolve().is_relative_to(dataset.root):
                raise ValueError('Extraction destination escapes dataset root')
            info=z.getinfo(member)
            kind=stat.S_IFMT(info.external_attr >> 16)
            if info.is_dir() or kind not in (0,stat.S_IFREG):
                raise ValueError('Archive member must be a regular file: '+member)
            destination.parent.mkdir(parents=True,exist_ok=True)
            fd,name=tempfile.mkstemp(prefix='.'+destination.name+'.',suffix='.part',dir=destination.parent)
            temp=Path(name)
            try:
                digest=hashlib.sha256()
                with os.fdopen(fd,'wb') as out,z.open(info) as source:
                    for chunk in iter(lambda:source.read(8*1024**2),b''):
                        digest.update(chunk);out.write(chunk)
                if member in expected and digest.hexdigest()!=expected[member]:
                    raise ValueError('Payload SHA256 mismatch: '+member)
                if destination.exists():
                    raise FileExistsError(destination)
                os.replace(temp,destination)
            finally:
                temp.unlink(missing_ok=True)
            extracted.append(member)
    return extracted


def ensure_scene_payload(dataset,scene,annotations=False,transients=True):
    """Resolve a scene's counts; optionally unpack available evaluation labels."""
    if scene not in {r['scene_id'] for r in dataset.frames}:
        raise ValueError('Scene is not listed in metadata: '+scene)
    frames=dataset.split(scene,'train')+dataset.split(scene,'test')
    archives={}
    stream_archives={}
    for r in frames:
        if transients and not dataset.path(r['histogram_path']).is_file():
            if not r.get('histogram_archive'):
                raise FileNotFoundError('Download the manifest payload: '+r['histogram_path'])
            if _in_scene_text_zip(r):
                stream_archives.setdefault(r['histogram_archive'],[]).append(r)
            else:archives.setdefault(r['histogram_archive'],[]).append(r['histogram_path'])
    extracted=[]
    available_in_zip=0
    for archive,rows in stream_archives.items():
        path=dataset.path(archive)
        if not path.is_file():raise FileNotFoundError('Download '+archive)
        from .histograms import checked_zip_info,sha256
        expected={r['archive_sha256'] for r in rows if r.get('archive_sha256')}
        if len(expected)>1:raise ValueError('Inconsistent scene archive hashes')
        if expected and sha256(path)!=next(iter(expected)):raise ValueError('Scene ZIP SHA256 mismatch: '+archive)
        with zipfile.ZipFile(path) as z:
            for r in rows:checked_zip_info(z,r['histogram_path'])
        available_in_zip+=len(rows)
    for archive,members in archives.items():
        extracted.extend(_extract_members(dataset,archive,members))
    if annotations:
        archive=f'annotations/{scene}.zip'
        members=[]
        for r in frames:
            suffixes=['_semantic.npy','_semantic_meta.json']
            if r['annotation_status']=='complete':
                suffixes.append('_recon_gt.npz')
            members.extend(r['annotation_prefix']+suffix for suffix in suffixes
                           if not dataset.path(r['annotation_prefix']+suffix).is_file())
        if members:
            # Older label exports may not contain the optional semantic metadata.
            with zipfile.ZipFile(dataset.path(archive)) as z:
                available=set(z.namelist())
            members=[m for m in members if not m.endswith('_semantic_meta.json') or m in available]
            extracted.extend(_extract_members(dataset,archive,members))
    return {'scene':scene,'train_frames':len(dataset.split(scene,'train')),
            'test_frames':len(dataset.split(scene,'test')),'payloads_extracted':len(extracted),
            'payloads_available_in_zip':available_in_zip}


def prepare_scene(dataset, scene, runtime_root,cache_root=None):
    ensure_scene_payload(dataset,scene)
    root=Path(runtime_root)/'prepared_spadis'/scene
    all_frames=dataset.split(scene,'train')+dataset.split(scene,'test')
    missing=[str(dataset.path(r['histogram_path'])) for r in all_frames
             if not dataset.path(r['histogram_path']).is_file()
             and not (_in_scene_text_zip(r) and dataset.path(r['histogram_archive']).is_file())]
    if missing:
        raise FileNotFoundError('Missing extracted histogram payloads (or use --source-map for local staging): '+str(missing[:3]))
    root.mkdir(parents=True,exist_ok=True)
    intr,metadata=dataset.calibration(scene)
    # Only a local adapter uses legacy pickle NPY; downloaded calibration is numeric NPZ.
    np.save(root/metadata['legacy_filename'],intr,allow_pickle=True)
    for name in ('offset.txt','IRF.csv'):
        shutil.copy2(dataset.root/'scenes'/scene/'calibration'/name,root/name)
    (root/'poses').mkdir(exist_ok=True)
    (root/'measurements').mkdir(exist_ok=True)
    for split in ('train','test'):
        poses={p['frame_id']:p['transform_matrix'] for p in dataset.poses(scene,split)}
        ff=[]
        for row in dataset.split(scene,split):
            source=dataset.training_histogram(row,cache_root or Path(runtime_root)/'converted_counts')
            link=root/'measurements'/source.name
            # Original converted names repeat across scenes but never within one scene.
            if link.exists() or link.is_symlink():
                if link.resolve()!=source:raise ValueError('Conflicting existing runtime file '+str(link))
            else:link.symlink_to(source)
            ff.append({'file_path':str(source),'transform_matrix':poses[row['frame_id']]})
        (root/'poses'/('transforms_'+split+'.json')).write_text(json.dumps({'frames':ff},indent=2)+'\n')
    return root
