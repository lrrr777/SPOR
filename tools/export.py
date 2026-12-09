#!/usr/bin/env python3
"""Render held-out histograms from a trained checkpoint without optimizer updates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import render, VENDOR


def checkpoint_files(method, checkpoint, step):
    checkpoint = Path(checkpoint).resolve()
    if method == 'angelo':
        files = [checkpoint]
    else:
        directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
        files = [directory/f'{name}_{step:04d}.pth' for name in ('radiance_field', 'occupancy_grid')]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def export_config(method, text, destination, scratch, max_views=None, ray_chunk=None):
    if method != 'angelo':
        if method == 'nerf' and ray_chunk:
            import re
            text = re.sub(r'(?m)^test_chunk_size\s*=.*$', f'test_chunk_size = {ray_chunk}', text)
        return text
    obj = yaml.safe_load(text)
    obj['system']['export_occlusion_histograms'] = True
    obj['dataset']['val_split'] = 'test'
    obj['trainer']['limit_val_batches'] = max_views if max_views else 1.0
    obj['trainer']['num_sanity_val_steps'] = 0
    obj['save_dir'] = str(destination)
    for key in ('exp_dir', 'ckpt_dir', 'code_dir', 'config_dir'):
        obj[key] = str(scratch/key)
    if ray_chunk:
        obj['model']['ray_chunk'] = ray_chunk
    return yaml.safe_dump(obj, sort_keys=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=tuple(VENDOR), required=True)
    p.add_argument('--scene', type=int, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--checkpoint', type=Path,
                   help='Angelo: .ckpt file; NeRF/Flying: directory with paired .pth files')
    choice.add_argument('--training-root', type=Path, help='Training output root created by tools/train.py')
    p.add_argument('--step', type=int, default=50000)
    p.add_argument('--prediction-root', type=Path, required=True)
    p.add_argument('--cache-root', type=Path)
    p.add_argument('--runtime-root', type=Path)
    p.add_argument('--gpu', default='0')
    p.add_argument('--max-views', type=int, help='Render the first N test views for a smoke test')
    p.add_argument('--ray-chunk', type=int, help='Number of inference rays per chunk')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not 1 <= a.scene <= 54 or a.step < 1:
        p.error('Scene must be 1--54 and step must be positive')
    if (a.max_views is not None and a.max_views < 1) or (a.ray_chunk is not None and a.ray_chunk < 1):
        p.error('View count and ray chunk must be positive')
    scene = f'scene_{a.scene:03d}'
    if a.training_root:
        root = a.training_root.resolve()/a.method/scene
        if a.method == 'angelo':
            found = [f for f in root.rglob('*.ckpt') if f'step={a.step}.' in f.name or f'step={a.step}-' in f.name]
        else:
            found = list(root.rglob(f'radiance_field_{a.step:04d}.pth'))
        if len(found) != 1:
            raise RuntimeError(f'Expected exactly one {a.step}-step checkpoint under {root}; found {found}')
        a.checkpoint = found[0]
    a.data_root = a.data_root.resolve()
    a.prediction_root = a.prediction_root.resolve()
    destination = a.prediction_root/a.method/scene
    scratch = a.prediction_root/'_export_runtime'/a.method/scene
    runtime = (a.runtime_root or a.prediction_root/'_runtime'/a.method).resolve()
    cache = (a.cache_root or a.prediction_root/'_data_cache').resolve()
    text, suffix = render(a.method, scene, a.data_root, runtime, scratch)
    text = export_config(a.method, text, destination, scratch, a.max_views, a.ray_chunk)
    cfg = scratch/('export'+suffix)
    vendor = ROOT/'vendor'/VENDOR[a.method]
    command = [sys.executable, str(vendor/'launch.py'), '--config', str(cfg), '--gpu', a.gpu,
               '--validate', '--resume', str(a.checkpoint.resolve())] if a.method == 'angelo' else [
                   sys.executable, str(vendor/'train_ours.py'), '--my-config', str(cfg)]
    report = dict(method=a.method, scene=scene, step=a.step, max_views=a.max_views,
                  command=shlex.join(command), destination=str(destination), training=False,
                  config_sha256=hashlib.sha256(text.encode()).hexdigest())
    print(json.dumps(report, indent=2))
    if not a.execute:
        return
    files = checkpoint_files(a.method, a.checkpoint, a.step)
    if destination.exists():
        raise FileExistsError(destination)
    from spor.data import Dataset, prepare_scene
    dataset = Dataset(a.data_root)
    prepare_scene(dataset, scene, runtime, cache)
    destination.mkdir(parents=True)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(text)
    env = os.environ.copy()
    if a.method != 'angelo':
        env['CUDA_VISIBLE_DEVICES'] = a.gpu
        env.update(SPOR_EXPORT_MODEL_DIR=str(files[0].parent), SPOR_EXPORT_STEP=str(a.step),
                   SPOR_EXPORT_DIR=str(destination), SPOR_LOW_MEMORY='1')
        if a.max_views:
            env['SPOR_EXPORT_MAX_VIEWS'] = str(a.max_views)
        if a.ray_chunk:
            env['SPOR_EXPORT_RAY_CHUNK'] = str(a.ray_chunk)
    record = dict(report, status='RUNNING', started_unix=time.time(), checkpoints=[
        dict(file=str(f), sha256=sha256(f)) for f in files])
    manifest = destination/'export_manifest.json'
    manifest.write_text(json.dumps(record, indent=2)+'\n')
    try:
        subprocess.run(command, cwd=vendor, env=env, check=True)
        frames = dataset.split(scene, 'test')
        frames = frames[:a.max_views] if a.max_views else frames
        for frame in frames:
            path = destination/f"test_{int(frame['split_index_0based'])}_conv.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
        record.update(status='COMPLETE', finished_unix=time.time(), views=len(frames),
                      frame_ids=[f['frame_id'] for f in frames])
    except Exception as error:
        record.update(status='FAILED', error=repr(error))
        manifest.write_text(json.dumps(record, indent=2)+'\n')
        raise
    manifest.write_text(json.dumps(record, indent=2)+'\n')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


if __name__ == '__main__':
    main()
