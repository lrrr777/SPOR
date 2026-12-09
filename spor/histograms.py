"""Byte-preserving TXT compression and historical float32 -> CSR preparation."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile

from filelock import FileLock
import numpy as np
from scipy import sparse


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def _validate_counts(counts,height,width,bins,name):
    expected=(int(height)*int(width),int(bins))
    if counts.shape!=expected:
        raise ValueError(f'{name}: shape {counts.shape}, expected {expected}; do not transpose/truncate/pad implicitly')
    if not np.isfinite(counts).all() or np.any(counts<0):
        raise ValueError(f'{name}: invalid/nonfinite/negative count values; input was not modified')
    return counts


def read_counts(path,height,width,bins):
    path=Path(path)
    opener=gzip.open if path.name.lower().endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8-sig') as f:
        counts=np.loadtxt(f,dtype=np.float32,ndmin=2)
    return _validate_counts(counts,height,width,bins,path.name)


def checked_zip_info(archive,member):
    path=PurePosixPath(member)
    if not member or path.is_absolute() or '..' in path.parts or '\\' in member or path.suffix.lower()!='.txt':
        raise ValueError('Unsafe/non-TXT ZIP member')
    if archive.namelist().count(member)!=1:raise ValueError('Missing or ambiguous ZIP member: '+member)
    info=archive.getinfo(member)
    if info.is_dir() or stat.S_IFMT(info.external_attr >> 16) not in (0,stat.S_IFREG):
        raise ValueError('ZIP member must be a regular TXT file')
    return info


class _DigestReader(io.RawIOBase):
    def __init__(self,source):
        super().__init__();self.source=source;self.digest=hashlib.sha256()
    def readable(self):return True
    def readinto(self,buffer):
        chunk=self.source.read(len(buffer));n=len(chunk)
        buffer[:n]=chunk;self.digest.update(chunk);return n


def read_zip_counts(archive_path,member,height,width,bins):
    """Parse one archive member while hashing its original bytes; no TXT on disk."""
    with zipfile.ZipFile(archive_path) as archive:
        info=checked_zip_info(archive,member)
        with archive.open(info) as source:
            reader=_DigestReader(source)
            with io.TextIOWrapper(io.BufferedReader(reader),encoding='utf-8-sig') as text:
                counts=np.loadtxt(text,dtype=np.float32,ndmin=2)
            digest=reader.digest.hexdigest()
    return _validate_counts(counts,height,width,bins,member),digest


def compress_txt(source,destination):
    """Write a deterministic gzip with the exact original TXT bytes; never delete."""
    source=Path(source);destination=Path(destination)
    if source.name.lower().endswith('.gz'):
        raise ValueError('Expected original TXT, not an already compressed input')
    if source.suffix.lower()!='.txt' or not source.is_file():raise ValueError('Missing TXT source')
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    before=(source.stat().st_size,source.stat().st_mtime_ns)
    fd,name=tempfile.mkstemp(prefix='.'+destination.name+'.',suffix='.part',dir=destination.parent)
    temp=Path(name);digest=hashlib.sha256()
    try:
        with source.open('rb') as src,os.fdopen(fd,'wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=6,mtime=0) as dst:
                for chunk in iter(lambda:src.read(8*1024**2),b''):
                    digest.update(chunk);dst.write(chunk)
        if before!=(source.stat().st_size,source.stat().st_mtime_ns):raise RuntimeError('Source changed during compression')
        decoded=hashlib.sha256()
        with gzip.open(temp,'rb') as f:
            for chunk in iter(lambda:f.read(8*1024**2),b''):decoded.update(chunk)
        if decoded.hexdigest()!=digest.hexdigest():raise RuntimeError('Gzip round-trip hash mismatch')
        if destination.exists():raise FileExistsError(destination)
        os.replace(temp,destination)
    finally:temp.unlink(missing_ok=True)
    return {'source_txt_sha256':digest.hexdigest(),'source_txt_bytes':before[0],
            'payload_sha256':sha256(destination),'payload_bytes':destination.stat().st_size,
            'gzip_round_trip_verified':True}


def convert_txt(source,destination,height,width,bins,expected_sha256=None,zip_member=None):
    """No filtering/normalization/gamma/shift; keep every float32 count and bin."""
    source=Path(source).resolve();destination=Path(destination).resolve()
    if not source.is_file():raise FileNotFoundError(source)
    if zip_member:
        if source.suffix.lower()!='.zip':raise ValueError('Expected a scene ZIP archive')
        with zipfile.ZipFile(source) as archive:checked_zip_info(archive,zip_member)
    elif not (source.name.lower().endswith('.txt') or source.name.lower().endswith('.txt.gz')):
        raise ValueError('Expected TXT or TXT.GZ input')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(destination)+'.lock',timeout=300):
        record=destination.with_suffix('.conversion.json')
        stat=source.stat()
        signature={'source':str(source),'source_bytes':stat.st_size,'source_mtime_ns':stat.st_mtime_ns,
                   'height':int(height),'width':int(width),'bins':int(bins),'dtype':'float32',
                   'expected_payload_sha256':expected_sha256 or None}
        if zip_member:signature['zip_member']=zip_member
        if destination.is_file() and record.is_file():
            prior=json.loads(record.read_text())
            if prior.get('signature')!=signature:
                raise ValueError('Conversion input changed; choose a new cache directory: '+str(destination))
            # Detect output tampering/corruption rather than trusting a sidecar alone.
            if sha256(destination)!=prior['output_sha256']:raise ValueError('Cached NPZ hash mismatch')
            return {'cache_hit':True,**prior}
        if destination.exists():raise FileExistsError('Untracked cache output: '+str(destination))
        if zip_member:
            counts,source_hash=read_zip_counts(source,zip_member,height,width,bins)
        else:
            source_hash=sha256(source)
            counts=read_counts(source,height,width,bins)
        if expected_sha256 and source_hash.lower()!=expected_sha256.lower():
            raise ValueError('Compressed/raw input SHA256 mismatch: '+source.name)
        matrix=sparse.csr_matrix(counts)
        if (source.stat().st_size,source.stat().st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):
            raise RuntimeError('Source changed while converting')
        fd,name=tempfile.mkstemp(prefix='.'+destination.name+'.',suffix='.npz',dir=destination.parent)
        os.close(fd);temp=Path(name)
        try:
            sparse.save_npz(temp,matrix,compressed=True)
            check=sparse.load_npz(temp)
            if check.dtype!=np.float32 or check.shape!=counts.shape or (check!=matrix).nnz:
                raise RuntimeError('CSR round-trip mismatch')
            output_hash=sha256(temp)
            os.replace(temp,destination)
        finally:temp.unlink(missing_ok=True)
        result={'signature':signature,'input_sha256':source_hash,'output_sha256':output_hash,
                'shape':list(counts.shape),'nonzero_values':int(matrix.nnz),
                'conversion':'np.loadtxt(float32) -> scipy.sparse.csr_matrix -> compressed NPZ',
                'normalization':False,'temporal_shift':False,'gamma':False,'peak_filter':False,
                'value_round_trip_verified':True}
        temporary=record.with_suffix(record.suffix+'.part')
        temporary.write_text(json.dumps(result,indent=2)+'\n');os.replace(temporary,record)
        return {'cache_hit':False,**result}
