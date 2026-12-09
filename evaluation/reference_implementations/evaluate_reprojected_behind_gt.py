#!/usr/bin/env python3
"""Evaluate rear-scene geometry after reprojecting it into held-out front views.

For scenes with independently captured rear-view XYZ files, this script:

1. fuses filtered rear-view XYZ points in world coordinates;
2. projects them into each held-out front camera using the measured ray grid;
3. identifies pixels whose measured front transient contains a credible return
   in front of the reprojected rear surface;
4. tests whether a rendered model transient contains a peak near that rear
   surface.

This avoids asking a model to render from the independent rear trajectory while
still using the rear capture as geometric ground truth for occluded structure.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from evaluate_annotated_occlusion import (
    load_shifted_raw_histogram,
    resize_prediction_spatial,
    significant_local_peaks,
    window_energy_ratio,
)
from evaluate_gt_pointcloud import (
    BIN_UNIT_M,
    PREPARED_ROOT,
    gt_xyz_path,
    load_raw_histogram,
)


def load_tensor(path: Path) -> np.ndarray:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not torch.is_tensor(value):
        raise TypeError(f"Expected tensor in {path}, got {type(value)!r}")
    value = value.detach().cpu()
    if value.ndim == 4:
        value = value.mean(dim=-1)
    return value.numpy()


def camera_to_world(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    return points @ c2w[:3, :3].T + c2w[:3, 3]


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


def fuse_rear_gt(
    rear_frames: list[dict],
    ray_unit: np.ndarray,
    height: int,
    width: int,
    shift: np.ndarray,
    gt_source: str,
    peak_min: float,
    snr_min: float,
    near_plane: float,
    far_plane: float,
    voxel_size: float,
) -> tuple[np.ndarray, list[dict]]:
    valid_offset = np.isfinite(shift) & (np.abs(shift) < 10.0)
    chunks = []
    frame_counts = []
    for index, frame in enumerate(rear_frames):
        frame_path = Path(frame["file_path"])
        raw = load_raw_histogram(frame_path, height, width)
        raw_peak = raw.max(axis=-1)
        raw_peak_bin = raw.argmax(axis=-1).astype(np.float32)
        raw_snr = raw_peak / (raw.mean(axis=-1) + 1e-6)
        if gt_source == "direct_xyz":
            xyz_device = np.loadtxt(
                gt_xyz_path(frame_path), delimiter=",", dtype=np.float32
            ).reshape(height, width, 3)
            xyz_camera = xyz_device * np.array(
                [-1.0, -1.0, 1.0], dtype=np.float32
            )
        elif gt_source == "histogram_projected":
            # The raw device histogram is shifted by the loader into calibrated
            # temporal coordinates. Equivalently, its calibrated metric range
            # is raw_bin * BIN_UNIT_M + shift.
            calibrated_range = raw_peak_bin * BIN_UNIT_M + shift
            xyz_camera = ray_unit * calibrated_range[..., None]
        else:
            raise ValueError(f"Unsupported rear GT source: {gt_source}")
        ranges = np.linalg.norm(xyz_camera, axis=-1)
        mask = (
            valid_offset
            & np.all(np.isfinite(xyz_camera), axis=-1)
            & (ranges >= near_plane)
            & (ranges <= far_plane)
            & (raw_peak >= peak_min)
            & (raw_snr > snr_min)
        )
        world = camera_to_world(
            xyz_camera[mask], np.asarray(frame["transform_matrix"], dtype=np.float32)
        )
        chunks.append(world)
        frame_counts.append(
            {
                "rear_view_index": index,
                "valid_xyz_points": int(mask.sum()),
                "frame_path": str(frame_path),
                "gt_source": gt_source,
            }
        )
    fused_raw = np.concatenate(chunks, axis=0)
    return voxel_centroids(fused_raw, voxel_size), frame_counts


def ray_matcher(ray_unit: np.ndarray) -> tuple[cKDTree, float]:
    flat = ray_unit.reshape(-1, 3)
    tree = cKDTree(flat.astype(np.float64))
    neighbour = tree.query(flat.astype(np.float64), k=2)[0][:, 1]
    # The farthest location inside a regular pixel cell is about 0.71 of the
    # inter-ray spacing. A small margin also tolerates measured-point noise.
    maximum_distance = float(np.percentile(neighbour, 99.0) * 0.85)
    return tree, maximum_distance


def project_world_points(
    world: np.ndarray,
    c2w: np.ndarray,
    ray_unit: np.ndarray,
    tree: cKDTree,
    maximum_ray_distance: float,
    near_plane: float,
    far_plane: float,
) -> np.ndarray:
    height, width = ray_unit.shape[:2]
    camera = world_to_camera(world, c2w)
    ranges = np.linalg.norm(camera, axis=-1)
    direction = camera / np.maximum(ranges[:, None], 1e-9)
    distance, pixel = tree.query(direction.astype(np.float64), k=1)
    matched_ray = ray_unit.reshape(-1, 3)[pixel]
    forward = np.sum(camera * matched_ray, axis=-1) > 0
    valid = (
        np.all(np.isfinite(camera), axis=-1)
        & np.isfinite(ranges)
        & (ranges >= near_plane)
        & (ranges <= far_plane)
        & (distance <= maximum_ray_distance)
        & forward
    )
    depth = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(depth, pixel[valid], ranges[valid].astype(np.float32))
    depth[~np.isfinite(depth)] = np.nan
    return depth.reshape(height, width)


def measured_occlusion_masks(
    shifted_hist: np.ndarray,
    projected_depth: np.ndarray,
    relative_height: float,
    absolute_height: float,
    snr_min: float,
    smooth_sigma: float,
    minimum_separation_bins: int,
    support_tolerance_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    projected = np.isfinite(projected_depth) & (projected_depth > 0)
    target_bin_map = projected_depth / BIN_UNIT_M
    occluded = np.zeros(projected.shape, dtype=bool)
    supported = np.zeros(projected.shape, dtype=bool)
    foreground_bin_map = np.full(projected.shape, np.nan, dtype=np.float32)
    if not projected.any():
        return projected, occluded, supported, foreground_bin_map

    hist = np.maximum(shifted_hist[projected], 0.0)
    smooth = (
        gaussian_filter1d(hist, sigma=smooth_sigma, axis=-1, mode="nearest")
        if smooth_sigma > 0
        else hist
    )
    peaks = significant_local_peaks(smooth, relative_height)
    mean = np.mean(hist, axis=-1, keepdims=True)
    peaks &= smooth >= float(absolute_height)
    peaks &= smooth / np.maximum(mean, 1e-6) >= float(snr_min)
    target = target_bin_map[projected]
    axis = np.arange(hist.shape[1], dtype=np.float32)[None, :]

    earlier = peaks & (
        axis <= target[:, None] - float(minimum_separation_bins)
    )
    earlier_score = np.where(earlier, smooth, -np.inf)
    foreground_index = np.argmax(earlier_score, axis=1)
    has_earlier = np.isfinite(
        earlier_score[np.arange(len(hist)), foreground_index]
    )

    near_target = peaks & (
        np.abs(axis - target[:, None]) <= float(support_tolerance_bins)
    )
    has_target_support = near_target.any(axis=1)

    occluded[projected] = has_earlier
    supported[projected] = has_earlier & has_target_support
    foreground = np.where(has_earlier, foreground_index, np.nan).astype(np.float32)
    foreground_bin_map[projected] = foreground
    return projected, occluded, supported, foreground_bin_map


def selected_peak_distances(
    hist: np.ndarray,
    target_bin: np.ndarray,
    relative_height: float,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    peaks = significant_local_peaks(hist, relative_height)
    scores = np.where(peaks, hist, -np.inf)
    k = min(int(top_k), hist.shape[1])
    selected = np.argpartition(scores, kth=hist.shape[1] - k, axis=1)[:, -k:]
    selected_scores = np.take_along_axis(scores, selected, axis=1)
    valid = np.isfinite(selected_scores)
    distance = np.abs(selected.astype(np.float32) - target_bin[:, None])
    distance[~valid] = np.inf
    best_column = np.argmin(distance, axis=1)
    best_distance = distance[np.arange(len(hist)), best_column]
    best_index = selected[np.arange(len(hist)), best_column].astype(np.float32)
    best_index[~np.isfinite(best_distance)] = np.nan
    return best_distance.astype(np.float32), best_index


def evaluate_mask(
    pred_hist: np.ndarray,
    projected_depth: np.ndarray,
    mask: np.ndarray,
    relative_height: float,
    smooth_sigma: float,
    top_k: int,
) -> tuple[dict, np.ndarray, np.ndarray]:
    matched_depth = np.full(mask.shape, np.nan, dtype=np.float32)
    distance_map = np.full(mask.shape, np.nan, dtype=np.float32)
    count = int(mask.sum())
    if not count:
        return {"pixels": 0}, matched_depth, distance_map
    hist = np.maximum(pred_hist[mask], 0.0)
    smooth = (
        gaussian_filter1d(hist, sigma=smooth_sigma, axis=-1, mode="nearest")
        if smooth_sigma > 0
        else hist
    )
    target_bin = projected_depth[mask] / BIN_UNIT_M
    distance, index = selected_peak_distances(
        smooth, target_bin, relative_height, top_k
    )
    matched_depth[mask] = index * BIN_UNIT_M
    distance_map[mask] = distance
    dominant = np.argmax(smooth, axis=-1).astype(np.float32)
    dominant_error = np.abs(dominant - target_bin)
    metrics = {
        "pixels": count,
        "top_k": int(top_k),
        "topk_recall_at3bin": float(np.mean(distance <= 3.0)),
        "topk_recall_at5bin": float(np.mean(distance <= 5.0)),
        "topk_recall_at10bin": float(np.mean(distance <= 10.0)),
        "dominant_recall_at3bin": float(np.mean(dominant_error <= 3.0)),
        "dominant_depth_l1_m": float(
            np.mean(dominant_error) * BIN_UNIT_M
        ),
        "nearest_topk_bin_error_median": float(
            np.median(distance[np.isfinite(distance)])
        )
        if np.isfinite(distance).any()
        else float("nan"),
        "target_window_energy_ratio": float(
            np.mean(window_energy_ratio(smooth, target_bin, radius=3))
        ),
    }
    hit = distance <= 3.0
    metrics["matched_at3bin_depth_l1_m"] = (
        float(np.mean(distance[hit]) * BIN_UNIT_M)
        if hit.any()
        else float("nan")
    )
    return metrics, matched_depth, distance_map


def save_visualization(
    path: Path,
    measured_hist: np.ndarray,
    projected_depth: np.ndarray,
    foreground_bin: np.ndarray,
    occluded_mask: np.ndarray,
    supported_mask: np.ndarray,
    matched_depth: np.ndarray,
    distance_bins: np.ndarray,
    title: str,
) -> None:
    valid = np.isfinite(projected_depth)
    values = projected_depth[valid]
    vmin, vmax = (
        np.percentile(values, [1, 99]) if values.size else (0.0, 30.0)
    )
    intensity = np.max(np.maximum(measured_hist, 0.0), axis=-1)
    intensity = np.log1p(intensity)
    foreground_depth = foreground_bin * BIN_UNIT_M
    panels = [
        (intensity, "held-out measured intensity", "gray", None, None),
        (
            np.where(valid, projected_depth, np.nan),
            "reprojected rear GT depth",
            "turbo",
            vmin,
            vmax,
        ),
        (
            np.where(occluded_mask, foreground_depth, np.nan),
            "detected earlier occluder depth",
            "turbo",
            vmin,
            vmax,
        ),
        (
            np.where(occluded_mask, matched_depth, np.nan),
            "nearest top-K predicted rear peak",
            "turbo",
            vmin,
            vmax,
        ),
        (
            np.where(occluded_mask, distance_bins * BIN_UNIT_M, np.nan),
            "predicted peak error (m)",
            "magma",
            0.0,
            2.0,
        ),
        (
            np.where(occluded_mask, supported_mask.astype(np.float32), np.nan),
            "measured rear-return support",
            "viridis",
            0.0,
            1.0,
        ),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0), constrained_layout=True)
    for axis, (data, panel_title, cmap, low, high) in zip(axes.flat, panels):
        image = axis.imshow(data, cmap=cmap, vmin=low, vmax=high)
        axis.set_title(panel_title, fontsize=10)
        axis.axis("off")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
    fig.suptitle(title)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def finite_mean(rows: list[dict], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=int)
    parser.add_argument("--prediction-dir", required=True, type=Path)
    parser.add_argument("--prediction-pattern", default="test_{index}_conv.pt")
    parser.add_argument("--method-label", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--intrinsics-basename")
    parser.add_argument(
        "--rear-gt-source",
        default="auto",
        choices=("auto", "direct_xyz", "histogram_projected"),
        help="auto uses direct XYZ for scene036-049 and histogram projection for 050-054",
    )
    parser.add_argument("--rear-voxel-size", type=float, default=0.05)
    parser.add_argument("--near-plane", type=float, default=0.1)
    parser.add_argument("--far-plane", type=float, default=30.0)
    parser.add_argument("--gt-peak-min", type=float, default=27.0)
    parser.add_argument("--gt-snr-min", type=float, default=1.4)
    parser.add_argument("--measured-peak-min", type=float, default=27.0)
    parser.add_argument("--measured-snr-min", type=float, default=1.4)
    parser.add_argument("--peak-relative-height", type=float, default=0.05)
    parser.add_argument("--peak-smooth-sigma", type=float, default=3.0)
    parser.add_argument("--occluder-min-separation-bins", type=int, default=3)
    parser.add_argument("--measured-support-tolerance-bins", type=int, default=5)
    parser.add_argument("--prediction-top-k", type=int, default=5)
    parser.add_argument("--max-visualizations", type=int, default=4)
    args = parser.parse_args()

    scene = int(args.scene)
    prepared = PREPARED_ROOT / f"scene_{scene:03d}"
    intrinsics_basename = args.intrinsics_basename or (
        "intrinsics_opencv_offsetminus_global2.npy"
        if scene <= 49
        else "intrinsics_opencv.npy"
    )
    intrinsics = np.load(
        prepared / intrinsics_basename, allow_pickle=True
    ).item()
    rays = np.asarray(intrinsics["rays"], dtype=np.float32)
    shift = np.asarray(intrinsics["shift"], dtype=np.float32).squeeze()
    if rays.shape[:2] == (256, 192):
        rays = rays.transpose(1, 0, 2)
    if shift.shape == (256, 192):
        shift = shift.T
    height, width = rays.shape[:2]
    ray_unit = rays / np.maximum(
        np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9
    )

    rear = json.loads(
        (prepared / "poses/transforms_gt_behind.json").read_text(encoding="utf-8")
    )["frames"]
    front = json.loads(
        (prepared / "poses/transforms_test.json").read_text(encoding="utf-8")
    )["frames"]
    rear_gt_source = args.rear_gt_source
    if rear_gt_source == "auto":
        rear_gt_source = "direct_xyz" if scene <= 49 else "histogram_projected"
    world_gt, rear_counts = fuse_rear_gt(
        rear,
        ray_unit,
        height,
        width,
        shift,
        rear_gt_source,
        args.gt_peak_min,
        args.gt_snr_min,
        args.near_plane,
        args.far_plane,
        args.rear_voxel_size,
    )
    tree, maximum_ray_distance = ray_matcher(ray_unit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = args.output_dir / "visualizations"
    projection_dir = args.output_dir / "projected_gt"
    viz_dir.mkdir(parents=True, exist_ok=True)
    projection_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = []
    for index, frame in enumerate(front):
        prediction_path = args.prediction_dir / args.prediction_pattern.format(
            index=index
        )
        if not prediction_path.is_file():
            skipped.append(
                {"front_test_index": index, "missing_prediction": str(prediction_path)}
            )
            continue
        frame_path = Path(frame["file_path"])
        projected_depth = project_world_points(
            world_gt,
            np.asarray(frame["transform_matrix"], dtype=np.float32),
            ray_unit,
            tree,
            maximum_ray_distance,
            args.near_plane,
            args.far_plane,
        )
        measured_hist = load_shifted_raw_histogram(
            frame_path, shift, bin_width_s=7.5e-10
        )
        projected_mask, occluded_mask, supported_mask, foreground_bin = (
            measured_occlusion_masks(
                measured_hist,
                projected_depth,
                args.peak_relative_height,
                args.measured_peak_min,
                args.measured_snr_min,
                args.peak_smooth_sigma,
                args.occluder_min_separation_bins,
                args.measured_support_tolerance_bins,
            )
        )
        pred_hist = np.asarray(load_tensor(prediction_path), dtype=np.float32)
        if pred_hist.shape[:2] != (height, width):
            dummy_depth = np.zeros(pred_hist.shape[:2], dtype=np.float32)
            _, pred_hist = resize_prediction_spatial(
                dummy_depth, pred_hist, (height, width)
            )
        pred_hist = np.nan_to_num(
            pred_hist, nan=0.0, posinf=0.0, neginf=0.0
        )
        metrics, matched_depth, distance_bins = evaluate_mask(
            pred_hist,
            projected_depth,
            occluded_mask,
            args.peak_relative_height,
            args.peak_smooth_sigma,
            args.prediction_top_k,
        )
        supported_metrics, _, _ = evaluate_mask(
            pred_hist,
            projected_depth,
            supported_mask,
            args.peak_relative_height,
            args.peak_smooth_sigma,
            args.prediction_top_k,
        )
        row = {
            "scene": f"scene_{scene:03d}",
            "method": args.method_label,
            "front_test_index": index,
            "frame_name": frame_path.stem,
            "projected_gt_pixels": int(projected_mask.sum()),
            "occluded_projected_pixels": int(occluded_mask.sum()),
            "measurement_supported_occluded_pixels": int(supported_mask.sum()),
            "measurement_support_fraction": float(
                supported_mask.sum() / max(occluded_mask.sum(), 1)
            ),
            **{f"occluded_{key}": value for key, value in metrics.items()},
            **{
                f"supported_{key}": value
                for key, value in supported_metrics.items()
            },
        }
        rows.append(row)
        np.savez_compressed(
            projection_dir / f"test_{index:02d}.npz",
            projected_depth_m=projected_depth,
            projected_mask=projected_mask,
            occluded_mask=occluded_mask,
            measurement_supported_mask=supported_mask,
            foreground_bin=foreground_bin,
            matched_prediction_depth_m=matched_depth,
            matched_prediction_error_bins=distance_bins,
        )
        if index < args.max_visualizations:
            save_visualization(
                viz_dir / f"test_{index:02d}.png",
                measured_hist,
                projected_depth,
                foreground_bin,
                occluded_mask,
                supported_mask,
                matched_depth,
                distance_bins,
                (
                    f"scene_{scene:03d} held-out front test {index}: "
                    f"{args.method_label}"
                ),
            )
        print(
            f"test {index}: projected={projected_mask.sum()} "
            f"occluded={occluded_mask.sum()} "
            f"supported={supported_mask.sum()} "
            f"R@3={metrics.get('topk_recall_at3bin', float('nan')):.4f}",
            flush=True,
        )

    metric_keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if key.startswith(("occluded_", "supported_"))
            and isinstance(value, (int, float))
            and key not in {
                "occluded_pixels",
                "supported_pixels",
                "occluded_top_k",
                "supported_top_k",
            }
        }
    )
    summary = {
        "scene": f"scene_{scene:03d}",
        "method": args.method_label,
        "evaluation_protocol": "rear_xyz_reprojected_to_heldout_front_views",
        "front_split": "test (even measurement frames; not used for training)",
        "rear_gt_source": (
            "independent rear-view device XYZ"
            if rear_gt_source == "direct_xyz"
            else "independent rear-view measured histogram projected through calibrated rays"
        ),
        "intrinsics": str(prepared / intrinsics_basename),
        "bin_unit_m": BIN_UNIT_M,
        "rear_frames_fused": len(rear),
        "rear_points_after_voxel": int(len(world_gt)),
        "rear_voxel_size_m": args.rear_voxel_size,
        "maximum_ray_direction_distance": maximum_ray_distance,
        "occlusion_definition": (
            "credible measured local peak at least "
            f"{args.occluder_min_separation_bins} bins before reprojected rear GT"
        ),
        "frames_available": len(front),
        "frames_evaluated": len(rows),
        "frames_skipped": len(skipped),
        "skipped": skipped,
        "total_projected_gt_pixels": int(
            sum(row["projected_gt_pixels"] for row in rows)
        ),
        "total_occluded_projected_pixels": int(
            sum(row["occluded_projected_pixels"] for row in rows)
        ),
        "total_measurement_supported_occluded_pixels": int(
            sum(row["measurement_supported_occluded_pixels"] for row in rows)
        ),
        "macro_frame_metrics": {
            key: finite_mean(rows, key) for key in metric_keys
        },
        "rear_frame_inputs": rear_counts,
        "parameters": vars(args),
    }
    # pathlib Paths are not JSON serializable.
    summary["parameters"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in summary["parameters"].items()
    }
    if rows:
        with (args.output_dir / "per_frame_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
