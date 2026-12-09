#!/usr/bin/env python3
"""Compute annotation-only rear-layer Depth L1 and Coverage.

Predicted transient peaks are metric ranges along unit camera rays.  A return
is eligible only when its unshifted device bin belongs to the manually
annotated rear semantic layer.  Metrics are macro-averaged over frames and
then over scenes; no geometric alignment or voxel downsampling is applied.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from complete_annotated_table_metrics import load_prediction
from run_annotated_gt_scenes_batch import parse_scenes, prediction_dir


ROOT = Path("/home/lurui")
PREPARED_ROOT = ROOT / "transientnerf/prepared_spadis"
ANNOTATION_ROOT = ROOT / "output"
OUTPUT_ROOT = ROOT / "occlusion_eval/results_offsetcorrected_final/depth_lann"
BIN_UNIT_M = 0.11242217175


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


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_scene(
    scene: int,
    method: str,
    relative_height: float,
    sigma: float,
) -> tuple[list[dict], dict]:
    if not 1 <= scene <= 54:
        raise ValueError(f"Unsupported scene: {scene:03d}")
    scene_name = f"scene_{scene:03d}"
    prepared = PREPARED_ROOT / scene_name
    intrinsics_basename = (
        "intrinsics_opencv_offsetminus_global2.npy"
        if scene <= 49
        else "intrinsics_opencv.npy"
    )
    intrinsics = np.load(
        prepared / intrinsics_basename,
        allow_pickle=True,
    ).item()
    shift = np.asarray(intrinsics["shift"], dtype=np.float32).squeeze()
    if shift.shape == (256, 192):
        shift = shift.T
    if shift.shape != (192, 256):
        raise ValueError(
            f"Unexpected shift shape {shift.shape}: "
            f"{prepared / intrinsics_basename}"
        )
    height, width = shift.shape
    frames = json.loads(
        (prepared / "poses/transforms_test.json").read_text(encoding="utf-8")
    )["frames"]
    pred_dir = prediction_dir(method, scene)

    rows = []
    skipped = []
    for index, frame in enumerate(frames):
        basename = Path(frame["file_path"]).stem
        annotation_dir = ANNOTATION_ROOT / scene_name
        recon_path = annotation_dir / f"{basename}_recon_gt.npz"
        semantic_path = annotation_dir / f"{basename}_semantic.npy"
        pred_path = pred_dir / f"test_{index}_conv.pt"
        missing = [
            str(path)
            for path in (recon_path, semantic_path, pred_path)
            if not path.is_file()
        ]
        if missing:
            skipped.append({"test_index": index, "frame": basename, "missing": missing})
            continue
        with np.load(recon_path, allow_pickle=False) as annotation:
            manual_mask = np.asarray(annotation["occluded_mask"]) > 0
            raw_target_bin = np.asarray(annotation["occluded_bin"], dtype=np.float32)
            layer = np.asarray(annotation["occluded_layer"], dtype=np.int16)
        semantic = np.load(semantic_path, mmap_mode="r")
        if semantic.shape == (height, width, 672):
            semantic = semantic.reshape(height * width, 672)
        elif semantic.shape != (height * width, 672):
            raise ValueError(f"Unexpected semantic shape {semantic.shape}: {semantic_path}")

        target_depth = (raw_target_bin * BIN_UNIT_M + shift).astype(np.float32)
        target_mask = manual_mask & np.isfinite(target_depth) & (target_depth > 0)

        flat = np.flatnonzero(target_mask.reshape(-1))
        if not len(flat):
            skipped.append(
                {"test_index": index, "frame": basename, "reason": "no valid annotation depth"}
            )
            continue
        histogram = load_prediction(pred_path, method)
        bins, peak_valid = top2_bins(
            histogram.reshape(-1, histogram.shape[-1])[flat],
            relative_height, sigma,
        )

        # The rendered time axis is a metric range along normalized camera
        # rays.  Convert to metres first, then undo the per-pixel shift to
        # query the raw-bin semantic annotation exactly as specified.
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
        rear = (
            valid_prediction
            & (labels.astype(np.int32) == layer.reshape(-1)[flat, None] + 1)
        )
        covered = rear.any(axis=1)
        rear_depth = np.where(
            rear, predicted_range, np.inf
        ).min(axis=1)
        common = covered & np.isfinite(rear_depth) & (rear_depth > 0)
        absolute_error = np.abs(
            rear_depth[common]
            - target_depth.reshape(-1)[flat][common]
        )
        rows.append(
            {
                "scene": scene_name,
                "method": method,
                "test_index": index,
                "frame": basename,
                "annotation_valid_pixels": int(len(flat)),
                "common_pixels": int(common.sum()),
                "coverage": float(common.sum() / len(flat)),
                "depth_lann_m": (
                    float(np.mean(absolute_error))
                    if common.any() else float("nan")
                ),
                "depth_abs_error_sum_m": float(np.sum(absolute_error)),
            }
        )
        print(
            f"{scene_name} {method} test={index} "
            f"coverage={common.sum()}/{len(flat)}",
            flush=True,
        )

    annotation_total = sum(row["annotation_valid_pixels"] for row in rows)
    common_total = sum(row["common_pixels"] for row in rows)
    frame_depth = np.asarray([row["depth_lann_m"] for row in rows], dtype=np.float64)
    valid_frame_depth = frame_depth[np.isfinite(frame_depth)]
    summary = {
        "scene": scene_name,
        "method": method,
        "protocol": "depth_l1_annotation_semantic_rear_top2",
        "bin_unit_m": BIN_UNIT_M,
        "intrinsics_path": str(prepared / intrinsics_basename),
        "prediction_dir": str(pred_dir),
        "frames_available": len(frames),
        "frames_evaluated": len(rows),
        "frames_skipped": len(skipped),
        "skipped": skipped,
        "annotation_valid_pixels": annotation_total,
        "common_pixels": common_total,
        "coverage_micro_diagnostic": common_total / max(annotation_total, 1),
        "coverage_macro_frame": float(np.mean([row["coverage"] for row in rows]))
        if rows else float("nan"),
        "depth_lann_micro_diagnostic_m": (
            sum(row["depth_abs_error_sum_m"] for row in rows)
            / common_total
            if common_total else float("nan")
        ),
        "depth_lann_macro_frame_m": (
            float(valid_frame_depth.mean())
            if valid_frame_depth.size else float("nan")
        ),
        "depth_lann_valid_frames": int(valid_frame_depth.size),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("nerf", "flying", "angelo"), required=True)
    parser.add_argument("--scenes", default="1-35")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--peak-relative-height", type=float, default=0.05)
    parser.add_argument("--peak-smooth-sigma", type=float, default=3.0)
    args = parser.parse_args()
    scenes = parse_scenes(args.scenes)
    outside_protocol = [scene for scene in scenes if not 1 <= scene <= 54]
    if outside_protocol:
        raise SystemExit(
            "Depth L1^Ann. supports scenes 001--054; invalid scenes: "
            + ", ".join(f"{scene:03d}" for scene in outside_protocol)
        )
    summaries = []
    for scene in scenes:
        rows, summary = evaluate_scene(
            scene, args.method, args.peak_relative_height, args.peak_smooth_sigma
        )
        output = args.output_root / f"scene_{scene:03d}" / args.method
        output.mkdir(parents=True, exist_ok=True)
        if rows:
            write_csv(output / "per_frame_metrics.csv", rows)
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=True) + "\n",
            encoding="utf-8",
        )
        summaries.append(summary)
    write_csv(args.output_root / f"{args.method}_scene_summary.csv", summaries)
    scene_depth = np.asarray(
        [row["depth_lann_macro_frame_m"] for row in summaries], dtype=np.float64
    )
    valid_scene_depth = scene_depth[np.isfinite(scene_depth)]
    method_summary = {
        "method": args.method,
        "protocol": "frame_macro_then_scene_macro",
        "scenes": len(summaries),
        "depth_lann_valid_scenes": int(valid_scene_depth.size),
        "frames_available": sum(row["frames_available"] for row in summaries),
        "frames_evaluated": sum(row["frames_evaluated"] for row in summaries),
        "frames_skipped": sum(row["frames_skipped"] for row in summaries),
        "depth_lann_valid_frames": sum(
            row["depth_lann_valid_frames"] for row in summaries
        ),
        "depth_lann_m": (
            float(valid_scene_depth.mean())
            if valid_scene_depth.size else float("nan")
        ),
        "coverage": (
            float(np.mean([row["coverage_macro_frame"] for row in summaries]))
            if summaries else float("nan")
        ),
    }
    (args.output_root / f"{args.method}_summary.json").write_text(
        json.dumps(method_summary, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(method_summary, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
