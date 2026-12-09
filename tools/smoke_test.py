#!/usr/bin/env python3
"""One method: short training -> checkpoint -> one held-out histogram -> CPU checks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def config_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'configs').rglob('*') if p.is_file()}


def checkpoint(method, run, steps):
    if method == 'angelo':
        files = [f for f in run.rglob('*.ckpt') if f'step={steps}.' in f.name or f'step={steps}-' in f.name]
    else:
        files = list(run.rglob(f'radiance_field_{steps:04d}.pth'))
    if len(files) != 1:
        raise RuntimeError(f'Expected one {steps}-step checkpoint, found {files}')
    return files[0]


def validate_training(run, method, model, steps):
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    losses = []
    for path in run.rglob('events.out.tfevents.*'):
        events = EventAccumulator(str(path), size_guidance={'scalars': 0}).Reload()
        for tag in events.Tags().get('scalars', []):
            if 'loss' in tag.lower():
                losses.extend(events.Scalars(tag))
    if not losses or not all(__import__('math').isfinite(x.value) for x in losses):
        raise RuntimeError('Training loss records are absent or non-finite')
    if max(x.step for x in losses) < steps-1:
        raise RuntimeError('Training logs did not reach the requested update count')
    if method == 'angelo':
        # Only this run's locally created Lightning checkpoint is loaded.
        state = torch.load(model, map_location='cpu', weights_only=False)
        if int(state.get('global_step', 0)) < steps:
            raise RuntimeError('Lightning checkpoint has not reached the requested step')
        states = state.get('optimizer_states', [])
    else:
        states = [torch.load(model.parent/f'optimizer_{steps:04d}.pth', map_location='cpu', weights_only=True)]
    updates = [float(v['step']) for opt in states for v in opt.get('state', {}).values() if 'step' in v]
    if not updates or max(updates) < 1:
        raise RuntimeError('No optimizer update was found')
    return dict(loss_records=len(losses), last_loss_step=max(x.step for x in losses), optimizer_updates=max(updates))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['nerf', 'angelo', 'flying'], required=True)
    p.add_argument('--scene', type=int, default=1)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='A new directory for this one test')
    p.add_argument('--cache-root', type=Path, required=True)
    p.add_argument('--gpu', default='0')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--ray-batch', type=int, default=32)
    p.add_argument('--ray-chunk', type=int, default=64)
    a = p.parse_args()
    a.output = a.output.resolve()
    if a.output.exists():
        p.error('Choose a new --output directory')
    a.output.mkdir(parents=True)
    before = config_hashes()
    report = dict(status='RUNNING', method=a.method, scene=a.scene, steps=a.steps,
                  ray_batch=a.ray_batch, started_unix=time.time(), paper_configs_unchanged=True)
    report_path = a.output/'SMOKE_REPORT.json'
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    def run(script, arguments, log):
        command = [sys.executable, str(ROOT/'tools'/script)] + list(map(str, arguments))
        print('Running:', ' '.join(command), flush=True)
        with (a.output/log).open('w') as f:
            subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    try:
        run('check_environment.py', ['--method', a.method, '--gpu', a.gpu, '--require-gpu',
                                    '--output', a.output/'environment.json'], 'environment.log')
        common = ['--method', a.method, '--scene', a.scene, '--data-root', a.data_root,
                  '--cache-root', a.cache_root, '--gpu', a.gpu]
        run('train.py', common+['--output-root', a.output/'training', '--profile', 'smoke',
                               '--steps', a.steps, '--ray-batch', a.ray_batch, '--execute'], 'training.log')
        model = checkpoint(a.method, a.output/'training', a.steps)
        report['training_checks'] = validate_training(a.output/'training', a.method, model, a.steps)
        run('export.py', common+['--checkpoint', model, '--step', a.steps,
                                '--prediction-root', a.output/'predictions', '--max-views', 1,
                                '--ray-chunk', a.ray_chunk, '--execute'], 'export.log')
        import numpy as np
        import torch
        pred = a.output/'predictions'/a.method/f'scene_{a.scene:03d}'/'test_0_conv.pt'
        tensor = torch.load(pred, map_location='cpu', weights_only=True)
        expected = (192, 256, 672)
        if tensor.ndim == 4:
            tensor = tensor[..., 0]
        if tuple(tensor.shape) != expected:
            raise RuntimeError(f'Prediction shape {tuple(tensor.shape)} != {expected}')
        if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() <= 0:
            raise RuntimeError('Prediction must be finite, nonnegative, and nonzero')
        report.update(status='PASS', checkpoint=str(model), prediction=str(pred), prediction_shape=list(tensor.shape),
                      prediction_min=float(tensor.min()), prediction_max=float(tensor.max()))
    except Exception as error:
        report.update(status='FAILED', error=repr(error))
        raise
    finally:
        report.update(finished_unix=time.time(), paper_configs_unchanged=before == config_hashes())
        if not report['paper_configs_unchanged']:
            report['status'] = 'FAILED'
        report_path.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2))
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
