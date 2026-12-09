#!/usr/bin/env python3
"""Evaluate the three transient baselines using the main-table metric definitions."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spor.data import Dataset, ensure_scene_payload
from evaluation.kernels import BIN
from evaluation.prediction_rows import selected_histogram
from evaluation.paper import (annotation_support, annotation_depth, annotation_points,
                              shifted_rows, histogram_psnr, predicted_peak, fit_power_scale,
                              apply_calibration, image_scores)
from evaluate_livox import scene_inputs, make_target, metrics_from_rows, mean, write_csv

METRICS = ('psnr', 'ssim', 'lpips', 'hist_psnr', 'top2_r3', 'top2_r5',
           'depth_l1_ann', 'depth_l1_proj_gt', 'coverage', 'cd_l1', 'fscore05')


def calibration(dataset, scene):
    intr, _ = dataset.calibration(scene)
    rays = np.asarray(intr['rays'], np.float32)
    shift = np.asarray(intr['shift'], np.float32).squeeze()
    if rays.shape[:2] == (256, 192):
        rays = rays.transpose(1, 0, 2)
    if shift.shape == (256, 192):
        shift = shift.T
    if rays.shape != (192, 256, 3) or shift.shape != (192, 256):
        raise ValueError('Expected 192x256 calibration')
    return rays/np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9), shift


def intensity_scene(dataset, scene, frames, methods, predroot, cache, fitted, step, lpips_model):
    # Import only the CPU measurement functions, not a CUDA model.
    from vendor.transientnerf.loaders.loader_captured_ours import _apply_shift, _load_valid_mask_from_offset
    _, shift = calibration(dataset, scene)
    def raw_peak(frame):
        print(scene, 'intensity reference', frame['frame_id'], flush=True)
        path = dataset.training_histogram(frame, cache)
        raw = sparse.load_npz(path).toarray().reshape(192, 256, 672).astype(np.float32)
        return _apply_shift(torch.from_numpy(raw).clamp_min_(0), shift, 7.5e-10).amax(dim=-1).numpy()
    train_max = max([1e-8]+[float(raw_peak(f).max()) for f in dataset.split(scene, 'train')])
    valid = _load_valid_mask_from_offset(str(dataset.root/'scenes'/scene/'calibration/offset.txt'),
                                        (192, 256), (192, 256), invalid_gt=10.).numpy().astype(bool)
    gt, masks = [], []
    for frame in frames:
        peak = raw_peak(frame)
        intensity = np.clip(peak/train_max, 0., 1.)
        gt.append(intensity.astype(np.float32))
        masks.append(valid & (peak >= 100.) & np.isfinite(intensity))
    rows, coefficients = [], []
    for method in methods:
        images = [predicted_peak(predroot/method/scene/f"test_{int(f['split_index_0based'])}_conv.pt",
                                 method, int(f['split_index_0based']), step) for f in frames]
        images = [np.clip(im, 0., 1.) for im in images]
        params = None
        if method == 'flying':
            if fitted == 'fit':
                params = fit_power_scale(gt, images, masks)
            elif fitted == 'saved':
                with (ROOT/'reference/flying_test_fitted_intensity_calibration.csv').open(encoding='utf-8-sig') as f:
                    record = next(r for r in csv.DictReader(f) if int(r['scene']) == int(scene[-3:]))
                params = tuple(float(record[k]) for k in ('calibration_exponent', 'calibration_scale', 'calibration_bias'))
            if params is not None:
                coefficients.append(dict(scene=scene, exponent=params[0], scale=params[1], bias=params[2],
                                         source='per-scene test-GT fit' if fitted == 'fit' else 'saved per-scene test-GT fit'))
        for frame, g, image, mask in zip(frames, gt, images, masks):
            rows.append(dict(scene=scene, method=method, test_index=int(frame['split_index_0based']),
                             **image_scores(g, apply_calibration(image, params), mask, lpips_model)))
    return rows, coefficients


def aggregate(rows, scenes, methods):
    per_scene = []
    for n in scenes:
        scene = f'scene_{n:03d}'
        for method in methods:
            rr = [r for r in rows if r['scene'] == scene and r['method'] == method]
            per_scene.append(dict(scene=scene, method=method, group='scene001_035' if n <= 35 else 'scene036_054',
                                  **{k: mean(r.get(k) for r in rr) for k in METRICS}))
    output = []
    for group in ('scene001_035', 'scene036_054'):
        for method in methods:
            ss = [r for r in per_scene if r['group'] == group and r['method'] == method]
            if not ss:
                continue
            score = {k: mean(r[k] for r in ss) for k in METRICS}
            if group == 'scene001_035':
                rr = [r for r in rows if int(r['scene'][-3:]) <= 35 and r['method'] == method]
                common = sum(r.get('annotation_common_pixels', 0) for r in rr)
                targets = sum(r.get('annotation_valid_pixels', 0) for r in rr)
                score['depth_l1_ann'] = sum(r.get('annotation_abs_error_sum', 0.) for r in rr)/common if common else None
                score['coverage'] = common/targets if targets else None
            output.append(dict(group=group, method=method, selected_scenes=len(ss), **score,
                               **{f'valid_scenes_{k}': sum(r[k] is not None for r in ss) for k in METRICS}))
    return per_scene, output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--prediction-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache-root', type=Path)
    p.add_argument('--scenes', nargs='+', type=int, default=list(range(1, 55)))
    p.add_argument('--methods', nargs='+', choices=['nerf', 'angelo', 'flying'], default=['nerf', 'angelo', 'flying'])
    p.add_argument('--metrics', choices=['geometry', 'all'], default='all')
    p.add_argument('--flying-intensity', choices=['fit', 'saved', 'none'], default='fit')
    p.add_argument('--step', type=int, default=50000)
    p.add_argument('--max-views', type=int)
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a new output directory')
    if any(n < 1 or n > 54 for n in a.scenes) or (a.max_views is not None and a.max_views < 1):
        p.error('Scenes must be 1--54; max-views must be positive')
    a.output.mkdir(parents=True)
    dataset = Dataset(a.data_root)
    cache = a.cache_root or a.output/'_data_cache'
    torch.set_num_threads(2)
    lpips_model = None
    if a.metrics == 'all':
        import lpips
        lpips_model = lpips.LPIPS(net='vgg').cpu().eval()
    protocol = dict(version='paper-v2-livox-20261208', scenes=a.scenes, methods=a.methods,
                    metric_set=a.metrics, max_views=a.max_views, training=False, ICP=False,
                    annotation_depth_aggregation_A='pooled pixels', other_aggregation='frame mean, then scene mean',
                    point_targets_A='candidate-valid annotation target pixels, no voxelization',
                    point_targets_B='all valid projected rear-Livox target pixels, independent 0.05 m voxels',
                    flying_intensity=a.flying_intensity, intensity_reference='per-scene training histogram maximum; measured peak >=100',
                    waveform_reference='front measured SPL, unit-area normalized')
    (a.output/'PROTOCOL.json').write_text(json.dumps(protocol, indent=2)+'\n')
    rows, coefficients = [], []
    for n in a.scenes:
        scene = f'scene_{n:03d}'
        ensure_scene_payload(dataset, scene, annotations=True, transients=a.metrics == 'all')
        rays, shift = calibration(dataset, scene)
        inputs = scene_inputs(dataset, scene) if n >= 36 else None
        poses = {r['frame_id']: np.asarray(r['transform_matrix'], np.float64) for r in dataset.poses(scene, 'test')}
        frames = dataset.split(scene, 'test')
        if a.max_views:
            frames = frames[:a.max_views]
        scene_rows = []
        for frame in frames:
            index = int(frame['split_index_0based'])
            ann_path, sem_path = dataset.annotation_paths(frame)
            annotation = None
            if ann_path.is_file() and sem_path.is_file():
                with np.load(ann_path, allow_pickle=False) as z:
                    annotation = {k: z[k] for k in z.files}
                semantic = np.load(sem_path, mmap_mode='r', allow_pickle=False).reshape(-1, 672)
                target_bin, flat = annotation_support(annotation, shift)
                raw_bin = np.asarray(annotation['occluded_bin'], np.float32)
                target_depth = (raw_bin*BIN+shift).astype(np.float32)
                layer = np.asarray(annotation['occluded_layer'], np.int16)
                dm = ((np.asarray(annotation['occluded_mask']) > 0) & np.isfinite(raw_bin) & (raw_bin >= 0)
                      & (raw_bin < semantic.shape[1]) & np.isfinite(shift) & np.isfinite(target_depth)
                      & (target_depth > 0) & np.all(np.isfinite(rays), axis=-1))
                if n <= 35:
                    dm &= (target_depth >= .1) & (target_depth <= 30.)
                depth_flat = np.flatnonzero(dm.reshape(-1))
                raw_rows = None
                if a.metrics == 'all' and len(flat):
                    raw = sparse.load_npz(dataset.training_histogram(frame, cache))
                    raw_rows = shifted_rows(raw[flat].toarray().astype(np.float32), shift.reshape(-1)[flat])
                    del raw
            reference, reason = make_target(dataset, frame, poses[frame['frame_id']], inputs) if n >= 36 else (None, None)
            for method in a.methods:
                row = dict(method=method, scene=scene, test_index=index, frame_id=frame['frame_id'], status='OK')
                pred = a.prediction_root/method/scene/f'test_{index}_conv.pt'
                if not pred.is_file():
                    raise FileNotFoundError(pred)
                if annotation is None:
                    row.update(status='SKIPPED_ANNOTATION', reason='No released reconstruction annotation')
                else:
                    if len(depth_flat):
                        depth = annotation_depth(selected_histogram(pred, depth_flat), depth_flat, target_depth, shift, semantic, layer)
                        row.update(depth)
                        if n <= 35:
                            row['coverage'] = row['annotation_coverage']
                    if len(flat):
                        hist = selected_histogram(pred, flat)
                        if n <= 35:
                            row.update(annotation_points(hist, target_bin.reshape(-1)[flat], rays.reshape(-1, 3)[flat]))
                        if a.metrics == 'all':
                            row['hist_psnr'], row['hist_valid_coverage'] = histogram_psnr(raw_rows, hist**2.2 if method == 'flying' else hist)
                    if n >= 36:
                        if reference is None:
                            row.update(status='SKIPPED_GEOMETRY', reason=reason)
                        else:
                            target, mask, semantic, layer, _ = reference
                            target_flat = np.flatnonzero(mask.reshape(-1))
                            row.update(metrics_from_rows(selected_histogram(pred, target_flat), target_flat,
                                                         target, rays, shift, semantic, layer, poses[frame['frame_id']]))
                scene_rows.append(row)
                print(scene, index, method, row['status'], flush=True)
            del annotation
        if a.metrics == 'all':
            intensity, coeff = intensity_scene(dataset, scene, frames, a.methods, a.prediction_root, cache,
                                               a.flying_intensity, a.step, lpips_model)
            mapping = {(r['method'], r['test_index']): r for r in intensity}
            for r in scene_rows:
                r.update(mapping[(r['method'], r['test_index'])])
            coefficients.extend(coeff)
        rows.extend(scene_rows)
        write_csv(a.output/'per_frame.csv', rows)
        ss, ag = aggregate(rows, a.scenes[:a.scenes.index(n)+1], a.methods)
        write_csv(a.output/'per_scene.csv', ss)
        write_csv(a.output/'main_table.csv', ag)
        write_csv(a.output/'flying_intensity_coefficients.csv', coefficients)
    (a.output/'DONE.json').write_text(json.dumps(dict(status='COMPLETE', records=len(rows), protocol=protocol), indent=2)+'\n')


if __name__ == '__main__':
    main()
