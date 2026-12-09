#!/usr/bin/env python3
"""Record the active Python, CUDA device, extension imports, RAM, and disk space."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['nerf', 'flying', 'angelo'], required=True)
    p.add_argument('--gpu', default='0')
    p.add_argument('--output', type=Path)
    p.add_argument('--require-gpu', action='store_true')
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    report = dict(method=a.method, python=sys.version, executable=sys.executable,
                  platform=platform.platform(), disk_free_gib=shutil.disk_usage(Path.cwd()).free/1024**3,
                  imports={}, cuda_available=False)
    try:
        report['ram_gib'] = os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1024**3
    except (AttributeError, ValueError):
        report['ram_gib'] = None
    try:
        import torch
        report.update(torch=torch.__version__, cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            device = torch.cuda.get_device_properties(0)
            report.update(gpu=device.name, vram_gib=device.total_memory/1024**3,
                          cuda_arch=''.join(map(str, torch.cuda.get_device_capability(0))))
    except Exception as e:
        report['torch_error'] = repr(e)
    expected = '0.3.3' if a.method == 'angelo' else '0.5.3'
    for name in ['tinycudann', 'nerfacc', 'torch_scatter', 'lpips'] + (['pytorch_lightning', 'omegaconf'] if a.method == 'angelo' else []):
        try:
            module = importlib.import_module(name)
            report['imports'][name] = dict(status='OK', version=getattr(module, '__version__', None))
        except Exception as e:
            report['imports'][name] = dict(status='FAILED', error=repr(e))
    actual = report['imports'].get('nerfacc', {}).get('version')
    report['nerfacc_expected'] = expected
    report['nerfacc_matches'] = actual == expected
    if shutil.which('nvcc'):
        nvcc = subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
        report['nvcc'] = nvcc.stdout.strip()
    else:
        report['nvcc'] = None
    report['status'] = 'PASS' if report['cuda_available'] and report['nerfacc_matches'] and all(
        r['status'] == 'OK' for r in report['imports'].values()) else 'NOT_READY'
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if a.require_gpu and report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
