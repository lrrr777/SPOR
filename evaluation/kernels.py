"""Frozen mathematical kernels; function bodies copied without numerical changes.

Machine-specific runners remain in reference_implementations for provenance only.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
BIN = BIN_UNIT_M = 0.11242217175

def top2_bins(hist: np.ndarray, relative_height: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    hist = np.maximum(
        np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0), 0.0
    )
    if sigma > 0:
        hist = gaussian_filter1d(hist, sigma=sigma, axis=-1, mode="nearest")
    peaks = np.zeros_like(hist, dtype=bool)
    peaks[:, 1:-1] = (
        (hist[:, 1:-1] >= hist[:, :-2])
        & (hist[:, 1:-1] >= hist[:, 2:])
    )
    maximum = hist.max(axis=1, keepdims=True)
    peaks &= (hist >= maximum * relative_height) & (maximum > 0)
    scores = np.where(peaks, hist, -np.inf)
    k = min(2, scores.shape[1])
    bins = np.argpartition(scores, kth=scores.shape[1] - k, axis=1)[:, -k:]
    selected_scores = np.take_along_axis(scores, bins, axis=1)
    order = np.argsort(selected_scores, axis=1)[:, ::-1]
    return (
        np.take_along_axis(bins, order, axis=1),
        np.isfinite(np.take_along_axis(selected_scores, order, axis=1)),
    )


def world_to_camera(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    return (points - c2w[:3, 3]) @ c2w[:3, :3]


def voxel_centroids(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if not len(points):
        return points
    voxel = np.floor(points / float(voxel_size)).astype(np.int32)
    _, inverse = np.unique(voxel, axis=0, return_inverse=True)
    sums = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    counts = np.bincount(inverse)
    np.add.at(sums, inverse, points)
    return (sums / counts[:, None]).astype(np.float32)


def nn_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    if source.size == 0:
        return np.empty((0,), dtype=np.float32)
    if target.size == 0:
        return np.full((len(source),), np.inf, dtype=np.float32)
    tree = cKDTree(np.asarray(target, dtype=np.float64))
    try:
        distance, _ = tree.query(
            np.asarray(source, dtype=np.float64), k=1, workers=-1
        )
    except TypeError:
        distance, _ = tree.query(np.asarray(source, dtype=np.float64), k=1)
    return np.asarray(distance, dtype=np.float32)


def finite_mean(values) -> float:
    values = np.asarray(list(values), dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def point_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred_to_gt = nn_distances(pred, gt)
    gt_to_pred = nn_distances(gt, pred)
    if pred.size == 0 or gt.size == 0:
        return {
            "accuracy_m": float("nan"),
            "completeness_m": float("nan"),
            "chamfer_l1_m": float("nan"),
            "fscore_0p1m": float("nan"),
            "fscore_0p2m": float("nan"),
            "fscore_0p5m": float("nan"),
            "pred_to_gt_p95_m": float("nan"),
            "gt_to_pred_p95_m": float("nan"),
        }
    accuracy = finite_mean(pred_to_gt)
    completeness = finite_mean(gt_to_pred)
    result = {
        "accuracy_m": accuracy,
        "completeness_m": completeness,
        "chamfer_l1_m": 0.5 * (accuracy + completeness),
        "pred_to_gt_p95_m": float(np.percentile(pred_to_gt, 95)),
        "gt_to_pred_p95_m": float(np.percentile(gt_to_pred, 95)),
    }
    for threshold, label in ((0.1, "0p1m"), (0.2, "0p2m"), (0.5, "0p5m")):
        precision = float(np.mean(pred_to_gt <= threshold))
        recall = float(np.mean(gt_to_pred <= threshold))
        fscore = (
            0.0
            if precision + recall <= 1e-12
            else 2.0 * precision * recall / (precision + recall)
        )
        result[f"precision_{label}"] = precision
        result[f"recall_{label}"] = recall
        result[f"fscore_{label}"] = fscore
    return result


def project_annotation_selected(
    world: np.ndarray,
    c2w: np.ndarray,
    ray_unit: np.ndarray,
    shift: np.ndarray,
    tree,
    maximum_ray_distance: float,
    semantic: np.ndarray,
    occluded_layer: np.ndarray,
    occluded_mask: np.ndarray,
    near_plane: float,
    far_plane: float,
) -> tuple[np.ndarray, int]:
    """Project points whose raw-bin location belongs to the labelled rear layer."""
    height, width = ray_unit.shape[:2]
    camera = world_to_camera(world, c2w)
    ranges = np.linalg.norm(camera, axis=-1)
    direction = camera / np.maximum(ranges[:, None], 1e-9)
    distance, pixel = tree.query(direction.astype(np.float64), k=1)
    flat_rays = ray_unit.reshape(-1, 3)
    forward = np.sum(camera * flat_rays[pixel], axis=-1) > 0
    valid = (
        np.all(np.isfinite(camera), axis=-1)
        & np.isfinite(ranges)
        & (ranges >= near_plane)
        & (ranges <= far_plane)
        & (distance <= maximum_ray_distance)
        & forward
    )
    pixel = pixel[valid]
    ranges = ranges[valid]
    raw_bin = np.rint(
        (ranges - shift.reshape(-1)[pixel]) / BIN_UNIT_M
    ).astype(np.int32)
    in_bins = (raw_bin >= 0) & (raw_bin < semantic.shape[1])
    pixel = pixel[in_bins]
    ranges = ranges[in_bins]
    raw_bin = raw_bin[in_bins]

    flat_mask = occluded_mask.reshape(-1)
    flat_layer = occluded_layer.reshape(-1)
    # Semantic labels are layer index + 1; label 0 is unassigned.
    target_label = flat_layer[pixel].astype(np.int32) + 1
    selected = (
        flat_mask[pixel]
        & (flat_layer[pixel] >= 0)
        & (semantic[pixel, raw_bin].astype(np.int32) == target_label)
    )
    pixel = pixel[selected]
    ranges = ranges[selected]

    depth = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(depth, pixel, ranges.astype(np.float32))
    depth[~np.isfinite(depth)] = np.nan
    return depth.reshape(height, width), int(len(ranges))


def select_predictions(hist, mask, rays, shift, semantic, layer):
    flat = np.flatnonzero(mask.reshape(-1))
    bins, valid = top2_bins(hist.reshape(-1, hist.shape[-1])[flat], 0.05, 3.0)
    distance = bins.astype(np.float32) * BIN
    raw_bin = np.rint((distance - shift.reshape(-1)[flat, None]) / BIN).astype(np.int32)
    in_range = (raw_bin >= 0) & (raw_bin < semantic.shape[1])
    labels = semantic[flat[:, None], np.clip(raw_bin, 0, semantic.shape[1] - 1)]
    layers = layer.reshape(-1)[flat, None].astype(np.int32)
    rear = valid & in_range & np.isfinite(distance) & (distance > 0) & (layers >= 0) & (labels.astype(np.int32) == layers + 1)
    chosen = np.where(rear, distance, np.inf).min(axis=1)
    return flat, chosen


def geometry_metrics(target, mask, rays, shift, semantic, layer, hist, c2w):
    flat, pred = select_predictions(hist, mask, rays, shift, semantic, layer)
    gt = target.reshape(-1)[flat]
    common = np.isfinite(pred) & (pred > 0)
    ray = rays.reshape(-1, 3)[flat]
    world = lambda points: points @ c2w[:3, :3].T + c2w[:3, 3]
    p = voxel_centroids(world(ray[common] * pred[common, None]), 0.05)
    g = voxel_centroids(world(ray * gt[:, None]), 0.05)
    errors = np.abs(pred[common] - gt[common])
    result = {'target_pixels': len(flat), 'common_pixels': int(common.sum()),
              'depth_abs_error_sum_m': float(errors.sum(dtype=np.float64)),
              'depth_l1_m': float(errors.mean()) if len(errors) else None,
              'coverage': float(common.sum() / len(flat)),
              'prediction_points_voxel': len(p), 'target_points_voxel': len(g),
              'cd_l1_m': None, 'fscore_0p5m': 0.0}
    if len(p):
        pm = point_metrics(p, g)
        result.update(cd_l1_m=float(pm['chamfer_l1_m']), fscore_0p5m=float(pm['fscore_0p5m']),
                      point_precision_0p5m=float(pm['precision_0p5m']), point_recall_0p5m=float(pm['recall_0p5m']))
    predicted_map = np.full(mask.size, np.nan, np.float32)
    predicted_map[flat[common]] = pred[common]
    return result, predicted_map.reshape(mask.shape)
