#!/usr/bin/env python3
"""Evaluate semantic-valid predicted rear returns against reprojected GT.

Independent rear-view geometry is fused in world coordinates and projected
into held-out front views.  Manual occlusion masks define the evaluated
pixels, while annotated per-pixel rear temporal support selects valid projected
targets before z-buffering. Predicted Top-2 returns are selected without using
the projected target depth and are compared only on common valid pixels;
Coverage reports the retained fraction.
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

from evaluate_annotated_occlusion import resize_prediction_spatial
from evaluate_gt_pointcloud import BIN_UNIT_M, PREPARED_ROOT, point_metrics
from evaluate_transient_rear_layer_coverage import top2_bins
from evaluate_reprojected_behind_gt import (
    fuse_rear_gt,
    load_tensor,
    ray_matcher,
    world_to_camera,
)


ANNOTATION_ROOT = Path("/home/lurui/output")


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


def evaluate_prediction(
    pred_hist: np.ndarray,
    target_depth: np.ndarray,
    mask: np.ndarray,
    ray_unit: np.ndarray,
    shift: np.ndarray,
    semantic: np.ndarray,
    occluded_layer: np.ndarray,
    relative_height: float,
    smooth_sigma: float,
    top_k: int,
) -> tuple[dict, np.ndarray, np.ndarray]:
    if top_k != 2:
        raise ValueError(
            "The strict Proj.GT protocol requires exactly two peak candidates"
        )

    matched_depth = np.full(mask.shape, np.nan, dtype=np.float32)
    error_bins_map = np.full(mask.shape, np.nan, dtype=np.float32)
    empty_geometry = point_metrics(
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3), dtype=np.float32),
    )
    if not mask.any():
        return {
            "pixels": 0,
            "projected_gt_valid_pixels": 0,
            "common_pixels": 0,
            "top_k": int(top_k),
            "coverage_projgt": 0.0,
            "candidate_coverage": 0.0,
            "topk_recall_at3bin": 0.0,
            "topk_recall_at5bin": 0.0,
            "topk_recall_at10bin": 0.0,
            "depth_l1_projgt_m": float("nan"),
            "rear_depth_l1_m": float("nan"),
            "depth_abs_error_sum_m": 0.0,
            **empty_geometry,
        }, matched_depth, error_bins_map

    flat = np.flatnonzero(mask.reshape(-1))
    hist = pred_hist.reshape(-1, pred_hist.shape[-1])[flat]
    bins, peak_valid = top2_bins(hist, relative_height, smooth_sigma)

    # Rendered bins encode metric range along unit rays. Undo the per-pixel
    # shift only for querying the annotation's raw-bin semantic labels.
    predicted_range = bins.astype(np.float32) * BIN_UNIT_M
    raw_bins = np.rint(
        (predicted_range - shift.reshape(-1)[flat, None]) / BIN_UNIT_M
    ).astype(np.int32)
    in_range = (raw_bins >= 0) & (raw_bins < semantic.shape[1])
    clipped = np.clip(raw_bins, 0, semantic.shape[1] - 1)
    labels = semantic[flat[:, None], clipped]
    valid_prediction = (
        peak_valid
        & np.isfinite(predicted_range)
        & (predicted_range > 0)
        & in_range
    )
    rear = valid_prediction & (
        labels.astype(np.int32)
        == occluded_layer.reshape(-1)[flat, None].astype(np.int32) + 1
    )

    rear_depth = np.where(rear, predicted_range, np.inf).min(axis=1)
    common = rear.any(axis=1) & np.isfinite(rear_depth) & (rear_depth > 0)
    target = target_depth.reshape(-1)[flat]
    absolute_error = np.abs(rear_depth[common] - target[common])
    error_bins = np.full(len(flat), np.inf, dtype=np.float32)
    error_bins[common] = absolute_error / BIN_UNIT_M

    matched_flat = matched_depth.reshape(-1)
    error_flat = error_bins_map.reshape(-1)
    matched_flat[flat[common]] = rear_depth[common]
    error_flat[flat[common]] = error_bins[common]

    selected_rays = ray_unit.reshape(-1, 3)[flat][common]
    predicted_points = selected_rays * rear_depth[common, None]
    comparable_target = selected_rays * target[common, None]
    geometry = point_metrics(predicted_points, comparable_target)
    coverage = float(common.sum() / len(flat))
    result = {
        "pixels": int(len(flat)),
        "projected_gt_valid_pixels": int(len(flat)),
        "common_pixels": int(common.sum()),
        "top_k": int(top_k),
        "coverage_projgt": coverage,
        "candidate_coverage": coverage,
        "topk_recall_at3bin": float(np.mean(error_bins <= 3.0)),
        "topk_recall_at5bin": float(np.mean(error_bins <= 5.0)),
        "topk_recall_at10bin": float(np.mean(error_bins <= 10.0)),
        "depth_l1_projgt_m": (
            float(np.mean(absolute_error)) if common.any() else float("nan")
        ),
        # Compatibility alias for older readers. New aggregators use the
        # explicit Proj.GT field above and therefore reject stale outputs.
        "rear_depth_l1_m": (
            float(np.mean(absolute_error)) if common.any() else float("nan")
        ),
        "depth_abs_error_sum_m": float(np.sum(absolute_error)),
        **geometry,
    }
    return result, matched_depth, error_bins_map


def save_visualization(
    path: Path,
    target_depth: np.ndarray,
    mask: np.ndarray,
    matched_depth: np.ndarray,
    error_bins: np.ndarray,
    title: str,
) -> None:
    values = target_depth[mask]
    low, high = (
        np.percentile(values, [1, 99]) if values.size else (0.0, 30.0)
    )
    panels = (
        (mask.astype(np.float32), "manual occlusion mask", "gray", 0, 1),
        (
            np.where(mask, target_depth, np.nan),
            "annotation-selected reprojected GT",
            "inferno",
            low,
            high,
        ),
        (
            np.where(mask, matched_depth, np.nan),
            "nearest semantic-valid Top-2 rear return",
            "inferno",
            low,
            high,
        ),
        (
            np.where(mask, error_bins * BIN_UNIT_M, np.nan),
            "rear-depth error (m)",
            "magma",
            0,
            2,
        ),
    )
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    for axis, (data, panel_title, cmap, vmin, vmax) in zip(axes, panels):
        image = axis.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(panel_title, fontsize=9)
        axis.axis("off")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def finite_mean(rows: list[dict], key: str) -> float:
    values = np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=int)
    parser.add_argument("--prediction-dir", required=True, type=Path)
    parser.add_argument("--method-label", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--annotation-root", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--near-plane", type=float, default=0.1)
    parser.add_argument("--far-plane", type=float, default=30.0)
    parser.add_argument("--gt-peak-min", type=float, default=27.0)
    parser.add_argument("--gt-snr-min", type=float, default=1.4)
    parser.add_argument("--rear-voxel-size", type=float, default=0.05)
    parser.add_argument("--peak-relative-height", type=float, default=0.05)
    parser.add_argument("--peak-smooth-sigma", type=float, default=3.0)
    parser.add_argument("--prediction-top-k", type=int, default=2)
    parser.add_argument("--max-visualizations", type=int, default=1)
    args = parser.parse_args()

    scene = int(args.scene)
    scene_name = f"scene_{scene:03d}"
    prepared = PREPARED_ROOT / scene_name
    intrinsics_name = (
        "intrinsics_opencv_offsetminus_global2.npy"
        if scene <= 49
        else "intrinsics_opencv.npy"
    )
    intrinsics = np.load(
        prepared / intrinsics_name, allow_pickle=True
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
        (prepared / "poses/transforms_gt_behind.json").read_text()
    )["frames"]
    front = json.loads(
        (prepared / "poses/transforms_test.json").read_text()
    )["frames"]
    gt_source = "direct_xyz" if scene <= 49 else "histogram_projected"
    world_gt, rear_counts = fuse_rear_gt(
        rear,
        ray_unit,
        height,
        width,
        shift,
        gt_source,
        args.gt_peak_min,
        args.gt_snr_min,
        args.near_plane,
        args.far_plane,
        args.rear_voxel_size,
    )
    tree, maximum_ray_distance = ray_matcher(ray_unit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    visualization_dir = args.output_dir / "visualizations"
    visualization_dir.mkdir(exist_ok=True)

    rows = []
    skipped = []
    for index, frame in enumerate(front):
        frame_path = Path(frame["file_path"])
        basename = frame_path.stem
        annotation_dir = args.annotation_root / scene_name
        recon_path = annotation_dir / f"{basename}_recon_gt.npz"
        semantic_path = annotation_dir / f"{basename}_semantic.npy"
        prediction_path = args.prediction_dir / f"test_{index}_conv.pt"
        missing = [
            str(path)
            for path in (recon_path, semantic_path, prediction_path)
            if not path.is_file()
        ]
        if missing:
            skipped.append(
                {"front_test_index": index, "frame": basename, "missing": missing}
            )
            continue
        with np.load(recon_path, allow_pickle=False) as annotation:
            manual_mask = np.asarray(annotation["occluded_mask"]) > 0
            occluded_layer = np.asarray(
                annotation["occluded_layer"], dtype=np.int16
            )
        semantic = np.load(semantic_path, mmap_mode="r")
        if semantic.shape == (height * width, 672):
            semantic_flat = semantic
        elif semantic.shape == (height, width, 672):
            semantic_flat = semantic.reshape(height * width, 672)
        else:
            raise ValueError(
                f"Unexpected semantic shape {semantic.shape} in {semantic_path}"
            )
        projected_depth, selected_point_count = project_annotation_selected(
            world_gt,
            np.asarray(frame["transform_matrix"], dtype=np.float32),
            ray_unit,
            shift,
            tree,
            maximum_ray_distance,
            semantic_flat,
            occluded_layer,
            manual_mask,
            args.near_plane,
            args.far_plane,
        )
        evaluation_mask = manual_mask & np.isfinite(projected_depth)
        pred_hist = np.asarray(load_tensor(prediction_path), dtype=np.float32)
        if pred_hist.shape[:2] != (height, width):
            dummy = np.zeros(pred_hist.shape[:2], dtype=np.float32)
            _, pred_hist = resize_prediction_spatial(
                dummy, pred_hist, (height, width)
            )
        metrics, matched_depth, error_bins = evaluate_prediction(
            pred_hist,
            projected_depth,
            evaluation_mask,
            ray_unit,
            shift,
            semantic_flat,
            occluded_layer,
            args.peak_relative_height,
            args.peak_smooth_sigma,
            args.prediction_top_k,
        )
        row = {
            "scene": scene_name,
            "method": args.method_label,
            "front_test_index": index,
            "frame_name": basename,
            "manual_occlusion_pixels": int(manual_mask.sum()),
            "selected_projected_points_before_zbuffer": selected_point_count,
            "annotation_projected_pixels": int(evaluation_mask.sum()),
            "annotation_projection_coverage": float(
                evaluation_mask.sum() / max(manual_mask.sum(), 1)
            ),
            **metrics,
        }
        rows.append(row)
        if index < args.max_visualizations:
            save_visualization(
                visualization_dir / f"test_{index:02d}.png",
                projected_depth,
                evaluation_mask,
                matched_depth,
                error_bins,
                f"{scene_name} test {index}: {args.method_label}",
            )
        print(
            f"{scene_name} test={index} manual={manual_mask.sum()} "
            f"projected={evaluation_mask.sum()} "
            f"common={metrics.get('common_pixels', 0)} "
            f"R@3={metrics.get('topk_recall_at3bin', float('nan')):.4f}",
            flush=True,
        )

    if rows:
        fieldnames = list(
            dict.fromkeys(key for row in rows for key in row)
        )
        with (args.output_dir / "per_frame_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    numeric = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float))
            and key not in {"front_test_index"}
        }
    )
    summary = {
        "scene": scene_name,
        "method": args.method_label,
        "protocol": "depth_l1_projgt_semantic_rear_top2_common_support",
        "gt_source": gt_source,
        "intrinsics": str(prepared / intrinsics_name),
        "bin_unit_m": BIN_UNIT_M,
        "peak_smooth_sigma": float(args.peak_smooth_sigma),
        "peak_relative_height": float(args.peak_relative_height),
        "prediction_top_k": int(args.prediction_top_k),
        "frames_available": len(front),
        "frames_evaluated": len(rows),
        "frames_skipped": len(skipped),
        "skipped": skipped,
        "rear_frames_fused": len(rear),
        "rear_points_after_voxel": int(len(world_gt)),
        "rear_frame_inputs": rear_counts,
        "macro_frame_metrics": {
            key: finite_mean(rows, key) for key in numeric
        },
        "total_manual_occlusion_pixels": int(
            sum(row["manual_occlusion_pixels"] for row in rows)
        ),
        "total_annotation_projected_pixels": int(
            sum(row["annotation_projected_pixels"] for row in rows)
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
