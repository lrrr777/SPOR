#!/usr/bin/env python3
"""Recompute revised scenes036--054 metrics from exported prediction tensors.

The GT is the released rear-Livox fused cache. This never trains, renders,
performs ICP, fits intensity, or uses a reference depth to select predictions.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.spatial import cKDTree
from evaluation.kernels import BIN, top2_bins, voxel_centroids, point_metrics, project_annotation_selected
from evaluation.prediction_rows import selected_histogram
from spor.data import Dataset

METRICS = ('top2_r3', 'top2_r5', 'depth_l1_proj_gt', 'coverage', 'cd_l1', 'fscore05')


def mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.mean(values) if values else None


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def metrics_from_rows(hist, flat, target, rays, shift, semantic, layer, c2w):
    bins, valid = top2_bins(hist, 0.05, 3.0)
    gt = target.reshape(-1)[flat]
    delta = np.abs(bins.astype(np.float64) - np.asarray(gt, np.float64)[:, None] / BIN)
    delta[~valid] = np.inf
    nearest = delta.min(axis=1)
    distance = bins.astype(np.float32) * BIN
    raw_bin = np.rint((distance - shift.reshape(-1)[flat, None]) / BIN).astype(np.int32)
    in_range = (raw_bin >= 0) & (raw_bin < semantic.shape[1])
    labels = semantic[flat[:, None], np.clip(raw_bin, 0, semantic.shape[1] - 1)]
    layers = layer.reshape(-1)[flat, None].astype(np.int32)
    rear = valid & in_range & np.isfinite(distance) & (distance > 0) & (layers >= 0) & (labels.astype(np.int32) == layers + 1)
    pred = np.where(rear, distance, np.inf).min(axis=1)
    common = np.isfinite(pred) & (pred > 0)
    ray = rays.reshape(-1, 3)[flat]
    world = lambda points: points @ c2w[:3, :3].T + c2w[:3, 3]
    p = voxel_centroids(world(ray[common] * pred[common, None]), 0.05)
    g = voxel_centroids(world(ray * gt[:, None]), 0.05)
    errors = np.abs(pred[common] - gt[common])
    result = {'target_pixels': len(flat), 'common_pixels': int(common.sum()),
              'hit3_pixels': int((nearest <= 3).sum()), 'hit5_pixels': int((nearest <= 5).sum()),
              'top2_r3': float(np.mean(nearest <= 3)), 'top2_r5': float(np.mean(nearest <= 5)),
              'depth_abs_error_sum_m': float(errors.sum(dtype=np.float64)),
              'depth_l1_proj_gt': float(errors.mean()) if len(errors) else None,
              'coverage': float(common.sum() / len(flat)), 'cd_l1': None, 'fscore05': 0.0}
    if len(p):
        pm = point_metrics(p, g)
        result.update(cd_l1=float(pm['chamfer_l1_m']), fscore05=float(pm['fscore_0p5m']))
    return result


def scene_inputs(dataset, scene):
    intr, _ = dataset.calibration(scene)
    rays = np.asarray(intr['rays'], np.float32)
    shift = np.asarray(intr['shift'], np.float32).squeeze()
    if rays.shape[:2] == (256, 192):
        rays = rays.transpose(1, 0, 2)
    if shift.shape == (256, 192):
        shift = shift.T
    if rays.shape != (192, 256, 3) or shift.shape != (192, 256):
        raise ValueError('Unexpected calibration dimensions')
    rays = rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9)
    unit = rays.reshape(-1, 3).astype(np.float64)
    tree = cKDTree(unit)
    limit = float(np.percentile(tree.query(unit, k=2, workers=1)[0][:, 1], 95) * 1.5)
    with np.load(dataset.root/'references/livox'/scene/'rear_world_voxel.npz', allow_pickle=False) as z:
        if float(z['voxel_m']) != 0.05:
            raise ValueError('Reference cache voxel size changed')
        world = np.asarray(z['world_xyz'], np.float64)
    return rays, shift, tree, limit, world


def make_target(dataset, frame, c2w, inputs):
    rays, shift, tree, limit, world = inputs
    ann, sem = dataset.annotation_paths(frame)
    if not ann.is_file() or not sem.is_file():
        return None, 'missing recon_gt.npz or semantic.npy'
    with np.load(ann, allow_pickle=False) as z:
        manual = np.asarray(z['occluded_mask']) > 0
        layer = np.asarray(z['occluded_layer'], np.int32)
    if not manual.any():
        return None, 'empty annotation mask'
    semantic = np.load(sem, mmap_mode='r', allow_pickle=False).reshape(-1, 672)
    inverse = np.linalg.inv(c2w)  # A transpose is NOT an inverse for all stored poses.
    camera = world @ inverse[:3, :3].T + inverse[:3, 3]
    target, _ = project_annotation_selected(camera, np.eye(4), rays, shift, tree, limit, semantic, layer, manual, 0.1, 30.0)
    mask = manual & np.isfinite(shift) & (np.abs(shift) < 10) & np.isfinite(target) & (target > 0)
    if not mask.any():
        return None, 'no valid Livox target after mask/layer projection'
    return (target, mask, semantic, layer, int(manual.sum())), None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='A new output directory; existing results are never overwritten')
    p.add_argument('--methods', nargs='+', choices=['nerf', 'angelo', 'flying'], default=['nerf', 'angelo', 'flying'])
    p.add_argument('--scenes', type=int, nargs='+', default=list(range(36, 55)))
    p.add_argument('--max-views', type=int, help='Smoke testing only; not a full table result')
    p.add_argument('--prediction-root', type=Path, help='Contains METHOD/scene_XXX/test_INDEX_conv.pt')
    p.add_argument('--prediction-manifest', type=Path, help='Optional CSV: method,scene,test_index,available_prediction')
    p.add_argument('--source-map', type=Path, help='Local staging only: destination,source CSV')
    a = p.parse_args()
    if a.output.exists():
        p.error('Output exists; choose a new directory to preserve provenance')
    if any(s < 36 or s > 54 for s in a.scenes):
        p.error('This command is for scenes036--054 only')
    if not a.prediction_root and not a.prediction_manifest:
        p.error('Supply --prediction-root or --prediction-manifest')
    if a.max_views is not None and a.max_views < 1:
        p.error('--max-views must be positive')
    lookup = {}
    if a.prediction_manifest:
        with a.prediction_manifest.open(encoding='utf-8-sig', newline='') as f:
            lookup = {(r['method'], r['scene'], int(r['test_index'])): Path(r['available_prediction']) for r in csv.DictReader(f)}
    data = Dataset(a.data_root, a.source_map)
    torch.set_num_threads(2)
    a.output.mkdir(parents=True)
    protocol = {'release_id': 'paper-v2-livox-20261208', 'reference': 'rear Livox only',
                'metrics': METRICS, 'scenes': a.scenes, 'methods': a.methods, 'max_views': a.max_views,
                'prediction_selection': 'Top2 in saved output domain; semantic rear filter; nearest valid rear peak',
                'recall': 'any valid Top2 within 3/5 calibrated bins of Livox radial target; zero waveform is a miss',
                'point_target_support': 'all valid projected target pixels', 'voxel_m': 0.05,
                'aggregation': 'equal frames within scene, then equal valid scenes; separate by metric',
                'empty_prediction': 'Coverage=F=0; Depth/CD undefined', 'ICP': False,
                'training_or_rendering': False, 'intensity_metrics_computed': False}
    (a.output/'PROTOCOL.json').write_text(json.dumps(protocol, indent=2)+'\n')
    rows = []
    for n in a.scenes:
        scene = f'scene_{n:03d}'
        inputs = scene_inputs(data, scene)
        rays, shift, *_ = inputs
        poses = {r['frame_id']: np.asarray(r['transform_matrix'], np.float64) for r in data.poses(scene, 'test')}
        frames = data.split(scene, 'test')
        if a.max_views is not None:
            frames = frames[:a.max_views]
        for frame in frames:
            index = int(frame['split_index_0based'])
            c2w = poses[frame['frame_id']]
            reference, reason = make_target(data, frame, c2w, inputs)
            for method in a.methods:
                row = {'method': method, 'scene': scene, 'test_index': index, 'frame_id': frame['frame_id']}
                if reference is None:
                    row.update(status='SKIPPED', reason=reason)
                else:
                    target, mask, semantic, layer, manual_count = reference
                    pred = lookup.get((method, scene, index))
                    if pred is None:
                        if a.prediction_root is None:
                            raise KeyError((method, scene, index))
                        pred = a.prediction_root/method/scene/f'test_{index}_conv.pt'
                    flat = np.flatnonzero(mask.reshape(-1))
                    hist = selected_histogram(pred, flat)
                    row.update(metrics_from_rows(hist, flat, target, rays, shift, semantic, layer, c2w),
                               status='OK', annotation_mask_pixels=manual_count,
                               gt_mask_coverage=float(mask.sum()/manual_count))
                rows.append(row)
                print(scene, index, method, row['status'], row.get('coverage'), flush=True)
            write_csv(a.output/'per_frame.csv', rows)
    ss = []
    for n in a.scenes:
        for m in a.methods:
            rr = [r for r in rows if r['scene'] == f'scene_{n:03d}' and r['method'] == m and r['status'] == 'OK']
            ss.append(dict(scene=f'scene_{n:03d}', method=m, valid_views=len(rr), **{k: mean(r.get(k) for r in rr) for k in METRICS}))
    aggregate = [dict(method=m, **{k: mean(r[k] for r in ss if r['method'] == m) for k in METRICS}) for m in a.methods]
    write_csv(a.output/'per_scene.csv', ss)
    write_csv(a.output/'aggregate.csv', aggregate)
    (a.output/'DONE.json').write_text(json.dumps({'status': 'COMPLETE', 'records': len(rows), 'valid': sum(r['status']=='OK' for r in rows), 'scope': protocol}, indent=2)+'\n')
    print(json.dumps(aggregate, indent=2))


if __name__ == '__main__':
    main()
