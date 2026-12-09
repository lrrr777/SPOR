#!/usr/bin/env python3
"""Evaluate rear-view peak point clouds against direct or histogram-derived GT."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree


ROOT = Path("/home/lurui")
PREPARED_ROOT = ROOT / "transientnerf/prepared_spadis"
NERF_ROOT = ROOT / "transientnerf_new/transientnerf"
ANGELO_EXPORT_ROOT = ROOT / "transientangelo_min/gt_behind_exports_final"
FLYING_EXPORT_ROOT = ROOT / "angelo_flying1/FlyingWithPhotons_min/gt_behind_exports_final"
OUTPUT_ROOT = ROOT / "occlusion_eval/results_offsetcorrected_final/gt_behind/pointcloud"
BIN_UNIT_M = 0.11242217175


def load_tensor(path: Path) -> np.ndarray:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not torch.is_tensor(value):
        raise TypeError(f"Expected tensor in {path}, got {type(value)!r}")
    value = value.detach().cpu()
    if value.ndim == 4:
        value = value[..., 0]
    return value.numpy()


def histogram_peak(path: Path) -> tuple[np.ndarray, np.ndarray]:
    hist = np.asarray(load_tensor(path), dtype=np.float32)
    if hist.ndim != 3:
        raise ValueError(f"Expected HxWxT histogram in {path}, got {hist.shape}")
    hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
    hist = np.maximum(hist, 0.0)
    return np.argmax(hist, axis=-1).astype(np.float32), np.max(hist, axis=-1)


def load_raw_histogram(path: Path, height: int, width: int) -> np.ndarray:
    hist = np.loadtxt(path, dtype=np.float32)
    pixels = height * width
    if hist.shape[0] == pixels:
        return hist.reshape(height, width, -1)
    if hist.shape[1] == pixels:
        return hist.T.reshape(height, width, -1)
    raise ValueError(f"Unexpected raw histogram shape {hist.shape} in {path}")


def gt_xyz_path(histogram_path: Path) -> Path:
    timestamp = histogram_path.stem.rsplit("_", 1)[-1]
    matches = sorted(histogram_path.parent.glob(f"PointCloud_frame_*_{timestamp}.xyz"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one PointCloud file beside {histogram_path}, found {matches}"
        )
    return matches[0]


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


def nerf_checkpoint_dir(scene: int) -> Path:
    if scene <= 49:
        return (
            NERF_ROOT
            / "results_spadis_offsetcorrected50k"
            / f"spadis_scene_{scene:03d}_offsetcorrected50k"
        )
    return (
        NERF_ROOT
        / "results_spadis_multipeak50k"
        / f"spadis_scene_{scene:03d}_new_multipeak50k"
    )


def prediction_histogram(
    method: str,
    scene: int,
    index: int,
    frame_path: Path,
    prediction_dir: Path | None = None,
) -> Path:
    if prediction_dir is not None:
        direct_candidates = (
            prediction_dir / f"test_{index}_conv.pt",
            prediction_dir / f"test_{index}_conv_pred.pt",
        )
        candidates = [path for path in direct_candidates if path.is_file()]
        candidates.extend(
            sorted(prediction_dir.glob(f"*test{index}_conv_pred.pt"))
        )
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected one prediction in {prediction_dir} for index "
                f"{index}, found {candidates}"
            )
        return candidates[0]
    if method == "nerf":
        prefix = (
            nerf_checkpoint_dir(scene)
            / "results_revise"
            / f"scene_{scene:03d}_gt_behind_final_"
        )
        candidates = sorted(
            prefix.parent.glob(
                f"{prefix.name}*_50000_test{index}_conv_pred.pt"
            )
        )
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected one NeRF prediction for scene {scene} index {index}, "
                f"found {candidates}"
            )
        return candidates[0]
    if method == "angelo":
        return ANGELO_EXPORT_ROOT / f"scene_{scene:03d}" / f"test_{index}_conv.pt"
    if method == "flying":
        return FLYING_EXPORT_ROOT / f"scene_{scene:03d}" / f"test_{index}_conv.pt"
    raise ValueError(method)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_scene(args) -> tuple[list[dict], dict]:
    scene = int(args.scene)
    gt_source = args.gt_source
    if gt_source == "auto":
        gt_source = "direct_xyz" if scene <= 49 else "histogram_projected"
    prepared = PREPARED_ROOT / f"scene_{scene:03d}"
    transforms = json.loads(
        (prepared / "poses/transforms_gt_behind.json").read_text(encoding="utf-8")
    )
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
    valid_offset = np.isfinite(shift) & (np.abs(shift) < 10.0)

    rows: list[dict] = []
    skipped: list[dict] = []
    for index, frame in enumerate(transforms["frames"]):
        frame_path = Path(frame["file_path"])
        try:
            prediction_path = prediction_histogram(
                args.method, scene, index, frame_path, args.prediction_dir
            )
            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            peak_bin, peak_value = histogram_peak(prediction_path)
            if peak_bin.shape != (height, width):
                raise ValueError(
                    f"Prediction resolution {peak_bin.shape} does not match "
                    f"rays {(height, width)} in {prediction_path}"
                )

            raw_hist = load_raw_histogram(frame_path, height, width)
            raw_peak = np.max(raw_hist, axis=-1)
            raw_peak_bin = np.argmax(raw_hist, axis=-1).astype(np.float32)
            raw_snr = raw_peak / (np.mean(raw_hist, axis=-1) + 1e-6)
            if gt_source == "direct_xyz":
                xyz_path = gt_xyz_path(frame_path)
                gt_xyz_device = np.loadtxt(
                    xyz_path, delimiter=",", dtype=np.float32
                ).reshape(height, width, 3)
                # The device point cloud uses right/down/forward whereas the
                # model camera rays use left/up/forward.
                gt_xyz = gt_xyz_device * np.array(
                    [-1.0, -1.0, 1.0], dtype=np.float32
                )
                gt_range = np.linalg.norm(gt_xyz, axis=-1)
            elif gt_source == "histogram_projected":
                xyz_path = None
                # Raw histograms have not yet been shifted. The loader moves a
                # raw peak b to b + shift/bin_unit, so its calibrated range is
                # b*bin_unit + shift. For scene050-054, shift is the already
                # validated original offset map.
                gt_range = raw_peak_bin * float(args.bin_unit_m) + shift
                gt_xyz = ray_unit * gt_range[..., None]
            else:
                raise ValueError(f"Unsupported gt_source={gt_source!r}")

            pred_depth = peak_bin * float(args.bin_unit_m)
            pred_mask = (
                valid_offset
                & np.isfinite(pred_depth)
                & np.isfinite(peak_value)
                & (peak_value > 0)
                & (pred_depth >= float(args.near_plane))
                & (pred_depth <= float(args.far_plane))
            )
            gt_mask = (
                valid_offset
                & np.all(np.isfinite(gt_xyz), axis=-1)
                & np.isfinite(gt_range)
                & (gt_range >= float(args.near_plane))
                & (gt_range <= float(args.far_plane))
                & (raw_peak >= float(args.gt_peak_min))
                & (raw_snr > float(args.gt_snr_min))
            )
            pred_points = ray_unit[pred_mask] * pred_depth[pred_mask, None]
            gt_points = gt_xyz[gt_mask]
            metrics = point_metrics(pred_points, gt_points)

            overlap = pred_mask & gt_mask
            projected_depth_l1 = (
                float(np.mean(np.abs(pred_depth[overlap] - gt_range[overlap])))
                if np.any(overlap)
                else float("nan")
            )
            row = {
                "method": args.method,
                "scene": f"scene_{scene:03d}",
                "view_index": index,
                "frame_name": frame_path.stem,
                "prediction_path": str(prediction_path),
                "gt_source": gt_source,
                "gt_xyz_path": "" if xyz_path is None else str(xyz_path),
                "pred_points": int(len(pred_points)),
                "gt_points": int(len(gt_points)),
                "overlap_pixels": int(overlap.sum()),
                "projected_depth_l1_m": projected_depth_l1,
                **metrics,
            }
            rows.append(row)
            print(
                f"{args.method} scene_{scene:03d} view={index:02d} "
                f"pred={len(pred_points)} gt={len(gt_points)} "
                f"CD={metrics['chamfer_l1_m']:.4f} "
                f"F@0.2={metrics['fscore_0p2m']:.4f}",
                flush=True,
            )
            del raw_hist
        except Exception as exc:
            skipped.append(
                {
                    "view_index": index,
                    "frame": str(frame_path),
                    "error": repr(exc),
                }
            )
            print(
                f"{args.method} scene_{scene:03d} view={index:02d} "
                f"SKIPPED {exc!r}",
                flush=True,
            )

    metric_names = (
        "projected_depth_l1_m", "accuracy_m", "completeness_m",
        "chamfer_l1_m", "precision_0p1m", "recall_0p1m", "fscore_0p1m",
        "precision_0p2m", "recall_0p2m", "fscore_0p2m",
        "precision_0p5m", "recall_0p5m", "fscore_0p5m",
        "pred_to_gt_p95_m", "gt_to_pred_p95_m",
    )
    summary = {
        "method": args.method,
        "scene": f"scene_{scene:03d}",
        "regime": (
            "behind_independent_pointcloud"
            if gt_source == "direct_xyz"
            else "behind_histogram_projected_pointcloud"
        ),
        "gt_source": gt_source,
        "coordinate_frame": "per_view_model_camera",
        "gt_axis_transform": (
            "(-x,-y,z)" if gt_source == "direct_xyz" else "not_applicable"
        ),
        "intrinsics_path": str(prepared / intrinsics_name),
        "bin_unit_m": float(args.bin_unit_m),
        "near_plane_m": float(args.near_plane),
        "far_plane_m": float(args.far_plane),
        "gt_peak_min": float(args.gt_peak_min),
        "gt_snr_min": float(args.gt_snr_min),
        "frames_expected": len(transforms["frames"]),
        "frames_evaluated": len(rows),
        "frames_skipped": len(skipped),
        "skipped": skipped,
        "macro_view_metrics": {
            name: finite_mean(row[name] for row in rows) for name in metric_names
        },
        "total_pred_points": int(sum(row["pred_points"] for row in rows)),
        "total_gt_points": int(sum(row["gt_points"] for row in rows)),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("nerf", "angelo", "flying"))
    parser.add_argument("--scene", required=True, type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        help="Explicit directory containing this run's rendered histograms.",
    )
    parser.add_argument("--bin-unit-m", type=float, default=BIN_UNIT_M)
    parser.add_argument("--near-plane", type=float, default=0.1)
    parser.add_argument("--far-plane", type=float, default=30.0)
    parser.add_argument("--gt-peak-min", type=float, default=27.0)
    parser.add_argument("--gt-snr-min", type=float, default=1.4)
    parser.add_argument(
        "--gt-source",
        choices=("auto", "direct_xyz", "histogram_projected"),
        default="auto",
        help="auto uses direct XYZ for scene036-049 and histogram projection for 050-054",
    )
    args = parser.parse_args()
    output = args.output_dir or OUTPUT_ROOT / args.method / f"scene_{args.scene:03d}"
    output.mkdir(parents=True, exist_ok=True)
    rows, summary = evaluate_scene(args)
    write_csv(output / "per_view_metrics.csv", rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True))
    if summary["frames_evaluated"] != summary["frames_expected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
