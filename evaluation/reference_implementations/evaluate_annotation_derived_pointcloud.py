#!/usr/bin/env python3
"""Evaluate transient predictions against annotation-derived rear point clouds.

The manual rear-return bin and the calibrated camera ray define a target
3-D point for every valid annotated pixel.  The nearest of the strongest two
significant predicted peaks defines the corresponding predicted point.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from complete_annotated_table_metrics import PHYSICAL_BIN_UNIT_M, load_prediction
from evaluate_gt_pointcloud import point_metrics


PREPARED_ROOT = Path("/home/lurui/transientnerf/prepared_spadis")
ANNOTATION_ROOT = Path("/home/lurui/output")


def finite_mean(rows: list[dict], key: str) -> float:
    values = np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def select_top2(
    histogram: np.ndarray,
    target_bin: np.ndarray,
    relative_height: float,
    smooth_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    histogram = np.maximum(
        np.nan_to_num(histogram, nan=0.0, posinf=0.0, neginf=0.0), 0.0
    )
    if smooth_sigma > 0:
        histogram = gaussian_filter1d(
            histogram, sigma=smooth_sigma, axis=-1, mode="nearest"
        )
    peaks = np.zeros_like(histogram, dtype=bool)
    peaks[:, 1:-1] = (
        (histogram[:, 1:-1] >= histogram[:, :-2])
        & (histogram[:, 1:-1] >= histogram[:, 2:])
    )
    maximum = histogram.max(axis=1, keepdims=True)
    peaks &= histogram >= maximum * relative_height
    peaks &= maximum > 0
    scores = np.where(peaks, histogram, -np.inf)
    k = min(2, scores.shape[1])
    selected = np.argpartition(
        scores, kth=scores.shape[1] - k, axis=1
    )[:, -k:]
    selected_score = np.take_along_axis(scores, selected, axis=1)
    delta = np.abs(selected.astype(np.float32) - target_bin[:, None])
    delta[~np.isfinite(selected_score)] = np.inf
    choice = np.argmin(delta, axis=1)
    rows = np.arange(len(target_bin))
    selected_bin = selected[rows, choice].astype(np.float32)
    distance = delta[rows, choice]
    selected_bin[~np.isfinite(distance)] = np.nan
    return selected_bin, distance


def camera_to_world(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    rotation = np.asarray(c2w, dtype=np.float32)[:3, :3]
    translation = np.asarray(c2w, dtype=np.float32)[:3, 3]
    return points @ rotation.T + translation


def write_ply(path: Path, points: np.ndarray, color: tuple[int, int, int]) -> None:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for point in points:
            handle.write(
                f"{point[0]:.7g} {point[1]:.7g} {point[2]:.7g} "
                f"{color[0]} {color[1]} {color[2]}\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, required=True)
    parser.add_argument("--method", choices=("nerf", "flying", "angelo"), required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--peak-relative-height", type=float, default=0.05)
    parser.add_argument("--peak-smooth-sigma", type=float, default=3.0)
    parser.add_argument("--fuse-views", type=int, default=0)
    args = parser.parse_args()

    scene_name = f"scene_{args.scene:03d}"
    prepared = PREPARED_ROOT / scene_name
    transforms = json.loads(
        (prepared / "poses/transforms_test.json").read_text(encoding="utf-8")
    )["frames"]
    intrinsics_name = (
        "intrinsics_opencv_offsetminus_global2.npy"
        if args.scene <= 49
        else "intrinsics_opencv.npy"
    )
    intrinsics = np.load(prepared / intrinsics_name, allow_pickle=True).item()
    rays = np.asarray(intrinsics["rays"], dtype=np.float32)
    shift = np.asarray(intrinsics["shift"], dtype=np.float32).squeeze()
    if rays.shape[:2] == (256, 192):
        rays = rays.transpose(1, 0, 2)
    if shift.shape == (256, 192):
        shift = shift.T
    ray_unit = rays / np.maximum(
        np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9
    )
    offset_valid = np.isfinite(shift) & (np.abs(shift) < 10.0)

    rows: list[dict] = []
    skipped: list[dict] = []
    fused_gt: list[np.ndarray] = []
    fused_pred: list[np.ndarray] = []
    fuse_indices = set(
        np.linspace(
            0, max(len(transforms) - 1, 0),
            min(args.fuse_views, len(transforms)),
            dtype=int,
        ).tolist()
    )
    for index, frame in enumerate(transforms):
        basename = Path(frame["file_path"]).stem
        annotation_path = (
            ANNOTATION_ROOT / scene_name / f"{basename}_recon_gt.npz"
        )
        prediction_path = args.prediction_dir / f"test_{index}_conv.pt"
        missing = [
            str(path)
            for path in (annotation_path, prediction_path)
            if not path.is_file()
        ]
        if missing:
            skipped.append({"test_index": index, "frame": basename, "missing": missing})
            continue
        with np.load(annotation_path, allow_pickle=False) as annotation:
            mask = np.asarray(annotation["occluded_mask"]) > 0
            raw_bin = np.asarray(annotation["occluded_bin"], dtype=np.float32)
        target_bin = raw_bin + shift / PHYSICAL_BIN_UNIT_M
        mask &= (
            offset_valid
            & np.isfinite(target_bin)
            & (target_bin >= 1)
            & (target_bin < 671)
        )
        flat = np.flatnonzero(mask.reshape(-1))
        if not len(flat):
            skipped.append(
                {"test_index": index, "frame": basename, "reason": "empty mask"}
            )
            continue

        histogram = load_prediction(prediction_path, args.method)
        selected_bin, distance = select_top2(
            histogram.reshape(-1, histogram.shape[-1])[flat],
            target_bin.reshape(-1)[flat],
            args.peak_relative_height,
            args.peak_smooth_sigma,
        )
        candidate = np.isfinite(selected_bin)
        target_depth = target_bin.reshape(-1)[flat] * PHYSICAL_BIN_UNIT_M
        predicted_depth = selected_bin[candidate] * PHYSICAL_BIN_UNIT_M
        selected_rays = ray_unit.reshape(-1, 3)[flat]
        gt_points_all = selected_rays * target_depth[:, None]
        gt_points = gt_points_all[candidate]
        pred_points = selected_rays[candidate] * predicted_depth[:, None]
        geometry = point_metrics(pred_points, gt_points)
        row = {
            "scene": scene_name,
            "method": args.method,
            "test_index": index,
            "frame": basename,
            "annotation_pixels": int(len(flat)),
            "predicted_points": int(candidate.sum()),
            "candidate_coverage": float(candidate.mean()),
            "top2_recall_at3bin": float(np.mean(distance <= 3.0)),
            "top2_recall_at5bin": float(np.mean(distance <= 5.0)),
            "annotation_depth_l1_m": (
                float(np.mean(distance[candidate]) * PHYSICAL_BIN_UNIT_M)
                if candidate.any()
                else float("nan")
            ),
            **geometry,
        }
        rows.append(row)
        if index in fuse_indices and candidate.any():
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float32)
            fused_gt.append(camera_to_world(gt_points_all, c2w))
            fused_pred.append(camera_to_world(pred_points, c2w))
        print(
            f"{scene_name} {args.method} test={index} pixels={len(flat)} "
            f"CD={geometry['chamfer_l1_m']:.4f}",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with (args.output_dir / "per_frame_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    metric_keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float)) and key != "test_index"
        }
    )
    summary = {
        "scene": scene_name,
        "method": args.method,
        "protocol": "annotation_derived_rear_pointcloud_top2",
        "frames_available": len(transforms),
        "frames_evaluated": len(rows),
        "frames_skipped": len(skipped),
        "skipped": skipped,
        "macro_frame_metrics": {
            key: finite_mean(rows, key) for key in metric_keys
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    if fused_gt:
        gt = np.concatenate(fused_gt, axis=0)
        pred = np.concatenate(fused_pred, axis=0)
        np.savez_compressed(
            args.output_dir / "fused_visualization_points.npz",
            gt=gt,
            pred=pred,
            view_indices=np.asarray(sorted(fuse_indices), dtype=np.int32),
        )
        write_ply(args.output_dir / "fused_gt.ply", gt, (40, 160, 255))
        write_ply(args.output_dir / "fused_pred.ply", pred, (255, 100, 40))
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
