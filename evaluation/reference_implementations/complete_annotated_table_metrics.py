#!/usr/bin/env python3
"""Complete paper-table metrics for annotation-based transient evaluation.

This script computes two metrics that are intentionally absent from the
earlier peak audit:

1. Histogram PSNR on the annotated occlusion pixels.  Each measured and
   predicted per-pixel waveform is independently L1-normalized over time, so
   the metric compares temporal shape rather than method-specific radiometric
   scales.
2. Top-2 rear L1.  Significant local peaks are ranked by height and the
   distance from the annotated rear bin to the nearest of the strongest two
   peaks is measured.  Pixels without a selected peak are counted as misses
   in recall and excluded from the conditional L1; their coverage is reported.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from evaluate_annotated_occlusion import C, load_tensor


ROOT = Path("/home/lurui/occlusion_eval/results_offsetcorrected_final/annotated")
PREPARED_ROOT = Path("/home/lurui/transientnerf/prepared_spadis")
FLYING_DATA_ROOT = Path(
    "/home/lurui/angelo_flying1/FlyingWithPhotons_min/data/spadis"
)
METHODS = ("nerf", "flying", "angelo")
PHYSICAL_BIN_UNIT_M = C * 7.5e-10 / 2.0


def finite_mean(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def shifted_rows(
    raw_rows: np.ndarray,
    shifts_m: np.ndarray,
    bin_unit_m: float,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Apply the captured loader's temporal interpolation to selected pixels."""
    raw_rows = np.asarray(raw_rows, dtype=np.float32)
    shifts_m = np.asarray(shifts_m, dtype=np.float32)
    n, bins = raw_rows.shape
    output = np.zeros_like(raw_rows, dtype=np.float32)
    axis = np.arange(bins, dtype=np.float32)[None, :]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        source = axis - shifts_m[start:end, None] / float(bin_unit_m)
        lower = np.floor(source).astype(np.int32)
        upper = lower + 1
        fraction = source - lower
        valid_lower = (lower >= 0) & (lower < bins)
        valid_upper = (upper >= 0) & (upper < bins)
        lower_clip = np.clip(lower, 0, bins - 1)
        upper_clip = np.clip(upper, 0, bins - 1)
        rows = np.arange(end - start)[:, None]
        lo = raw_rows[start:end][rows, lower_clip] * valid_lower
        hi = raw_rows[start:end][rows, upper_clip] * valid_upper
        output[start:end] = lo * (1.0 - fraction) + hi * fraction
    return output


def resize_histogram(hist: np.ndarray, target_hw=(192, 256), chunk=32) -> np.ndarray:
    if tuple(hist.shape[:2]) == tuple(target_hw):
        return hist
    bins = int(hist.shape[-1])
    output = np.empty((*target_hw, bins), dtype=np.float32)
    for start in range(0, bins, chunk):
        end = min(start + chunk, bins)
        tensor = torch.from_numpy(
            np.asarray(hist[..., start:end], dtype=np.float32)
        ).permute(2, 0, 1)[None]
        resized = F.interpolate(
            tensor, size=target_hw, mode="bilinear", align_corners=False
        )[0].permute(1, 2, 0)
        output[..., start:end] = resized.numpy()
    return output


def normalize_waveforms(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hist = np.maximum(
        np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0), 0.0
    ).astype(np.float32, copy=False)
    energy = hist.sum(axis=1)
    valid = energy > 1e-12
    normalized = np.zeros_like(hist, dtype=np.float32)
    normalized[valid] = hist[valid] / energy[valid, None]
    return normalized, valid


def histogram_psnr(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    gt_norm, gt_valid = normalize_waveforms(gt)
    pred_norm, pred_valid = normalize_waveforms(pred)
    valid = gt_valid & pred_valid
    if not np.any(valid):
        return float("nan"), 0.0
    mse = float(np.mean((gt_norm[valid] - pred_norm[valid]) ** 2))
    return float(-10.0 * np.log10(mse + 1e-12)), float(valid.mean())


def top2_rear_metrics(
    hist: np.ndarray,
    target_bin: np.ndarray,
    relative_height: float = 0.05,
    smooth_sigma: float = 3.0,
    chunk_size: int = 2048,
) -> tuple[float, float, float, float]:
    """Return conditional L1(m), candidate coverage, recall@3, and recall@5."""
    distances = []
    candidate_count = 0
    hit3 = 0
    hit5 = 0
    total = int(hist.shape[0])
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk = np.maximum(
            np.nan_to_num(
                hist[start:end], nan=0.0, posinf=0.0, neginf=0.0
            ),
            0.0,
        ).astype(np.float32, copy=False)
        if smooth_sigma > 0:
            chunk = gaussian_filter1d(
                chunk, sigma=float(smooth_sigma), axis=-1, mode="nearest"
            )
        peaks = np.zeros_like(chunk, dtype=bool)
        peaks[:, 1:-1] = (
            (chunk[:, 1:-1] >= chunk[:, :-2])
            & (chunk[:, 1:-1] >= chunk[:, 2:])
        )
        maxima = chunk.max(axis=1, keepdims=True)
        peaks &= chunk >= maxima * float(relative_height)
        peaks &= maxima > 0
        scores = np.where(peaks, chunk, -np.inf)
        k = min(2, scores.shape[1])
        selected = np.argpartition(
            scores, kth=scores.shape[1] - k, axis=1
        )[:, -k:]
        selected_scores = np.take_along_axis(scores, selected, axis=1)
        valid = np.isfinite(selected_scores)
        delta = np.abs(selected.astype(np.float32) - target_bin[start:end, None])
        delta[~valid] = np.inf
        nearest = delta.min(axis=1)
        has_candidate = np.isfinite(nearest)
        candidate_count += int(has_candidate.sum())
        hit3 += int(np.sum(nearest <= 3.0))
        hit5 += int(np.sum(nearest <= 5.0))
        distances.extend(nearest[has_candidate].tolist())
    l1_m = finite_mean(distances) * PHYSICAL_BIN_UNIT_M
    denominator = max(total, 1)
    return (
        l1_m,
        float(candidate_count / denominator),
        float(hit3 / denominator),
        float(hit5 / denominator),
    )


def load_prediction(path: Path, method: str) -> np.ndarray:
    hist = np.asarray(
        load_tensor(path, average_last_channel=True), dtype=np.float32
    )
    hist = resize_histogram(hist)
    hist = np.maximum(
        np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0), 0.0
    )
    return hist


def evaluate_scene(scene: int) -> list[dict]:
    scene_name = f"scene_{scene:03d}"
    prepared_dir = PREPARED_ROOT / scene_name
    transforms = json.loads(
        (prepared_dir / "poses" / "transforms_test.json").read_text()
    )
    flying_transforms = json.loads(
        (
            FLYING_DATA_ROOT
            / scene_name
            / "poses"
            / "transforms_test.json"
        ).read_text()
    )
    if len(transforms["frames"]) != len(flying_transforms["frames"]):
        raise ValueError(f"{scene_name}: test split length mismatch")

    intrinsics_name = (
        "intrinsics_opencv_offsetminus_global2.npy"
        if scene <= 49
        else "intrinsics_opencv.npy"
    )
    intrinsics = np.load(
        prepared_dir / intrinsics_name,
        allow_pickle=True,
    ).item()
    shift = np.asarray(intrinsics["shift"], dtype=np.float32).squeeze()
    if shift.shape == (256, 192):
        shift = shift.T
    offset_valid = np.isfinite(shift) & (np.abs(shift) < 10.0)

    method_info = {}
    for method in METHODS:
        summary_path = ROOT / method / scene_name / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        summary = json.loads(summary_path.read_text())
        method_info[method] = Path(summary["pred_dir"])

    rows = []
    for index, (frame, flying_frame) in enumerate(
        zip(transforms["frames"], flying_transforms["frames"])
    ):
        basename = Path(frame["file_path"]).stem
        annotation_path = (
            Path("/home/lurui/output")
            / scene_name
            / f"{basename}_recon_gt.npz"
        )
        if not annotation_path.is_file():
            print(f"{scene_name} test_{index}: skip missing annotation", flush=True)
            continue
        with np.load(annotation_path, allow_pickle=False) as gt:
            occ_mask = np.asarray(gt["occluded_mask"]) > 0
            occ_bin_raw = np.asarray(gt["occluded_bin"], dtype=np.float32)
        occ_bin = occ_bin_raw + shift / PHYSICAL_BIN_UNIT_M
        occ_mask &= (
            offset_valid
            & np.isfinite(occ_bin)
            & (occ_bin >= 1)
            & (occ_bin < 671)
        )
        flat_indices = np.flatnonzero(occ_mask.reshape(-1))
        if flat_indices.size == 0:
            continue

        measurement_path = (
            FLYING_DATA_ROOT
            / scene_name
            / "measurements"
            / Path(flying_frame["file_path"]).name
        )
        raw_sparse = sparse.load_npz(measurement_path)
        gt_rows = raw_sparse[flat_indices].toarray().astype(np.float32)
        gt_rows = shifted_rows(
            gt_rows,
            shift.reshape(-1)[flat_indices],
            PHYSICAL_BIN_UNIT_M,
        )
        target = occ_bin.reshape(-1)[flat_indices]

        for method in METHODS:
            pred_path = method_info[method] / f"test_{index}_conv.pt"
            if not pred_path.is_file():
                print(
                    f"{scene_name} {method} test_{index}: skip missing prediction",
                    flush=True,
                )
                continue
            pred_hist = load_prediction(pred_path, method)
            pred_rows = pred_hist.reshape(-1, pred_hist.shape[-1])[flat_indices]
            # Flying trains in a gamma-compressed histogram domain.  Undo that
            # transfer only for the radiometric waveform comparison.  Peak
            # detection stays in the original prediction domain, matching the
            # established annotation evaluator exactly.
            pred_rows_linear = pred_rows**2.2 if method == "flying" else pred_rows
            hist_psnr, hist_coverage = histogram_psnr(gt_rows, pred_rows_linear)
            rear_l1, peak_coverage, recall3, recall5 = top2_rear_metrics(
                pred_rows, target
            )
            rows.append(
                {
                    "method": method,
                    "scene": scene_name,
                    "test_index": index,
                    "frame_name": basename,
                    "occ_pixels": int(flat_indices.size),
                    "normalized_hist_psnr": hist_psnr,
                    "hist_valid_coverage": hist_coverage,
                    "top2_rear_l1_m": rear_l1,
                    "top2_peak_candidate_coverage": peak_coverage,
                    "top2_occ_recall_at3bin_check": recall3,
                    "top2_occ_recall_at5bin_check": recall5,
                }
            )
            del pred_hist, pred_rows, pred_rows_linear
        del raw_sparse, gt_rows
        print(
            f"{scene_name} test_{index}: {flat_indices.size} pixels, complete",
            flush=True,
        )
    return rows


def summarize(frame_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    scene_rows = []
    for method in METHODS:
        scenes = sorted({r["scene"] for r in frame_rows if r["method"] == method})
        for scene in scenes:
            rows = [
                r for r in frame_rows
                if r["method"] == method and r["scene"] == scene
            ]
            scene_rows.append(
                {
                    "method": method,
                    "scene": scene,
                    "frames": len(rows),
                    "occ_pixels": sum(r["occ_pixels"] for r in rows),
                    "normalized_hist_psnr": finite_mean(
                        [r["normalized_hist_psnr"] for r in rows]
                    ),
                    "hist_valid_coverage": finite_mean(
                        [r["hist_valid_coverage"] for r in rows]
                    ),
                    "top2_rear_l1_m": finite_mean(
                        [r["top2_rear_l1_m"] for r in rows]
                    ),
                    "top2_peak_candidate_coverage": finite_mean(
                        [r["top2_peak_candidate_coverage"] for r in rows]
                    ),
                    "top2_occ_recall_at3bin_check": finite_mean(
                        [r["top2_occ_recall_at3bin_check"] for r in rows]
                    ),
                    "top2_occ_recall_at5bin_check": finite_mean(
                        [r["top2_occ_recall_at5bin_check"] for r in rows]
                    ),
                }
            )

    method_rows = []
    for method in METHODS:
        rows = [r for r in scene_rows if r["method"] == method]
        method_rows.append(
            {
                "method": method,
                "scenes": len(rows),
                "frames": sum(r["frames"] for r in rows),
                "occ_pixels": sum(r["occ_pixels"] for r in rows),
                "normalized_hist_psnr": finite_mean(
                    [r["normalized_hist_psnr"] for r in rows]
                ),
                "hist_valid_coverage": finite_mean(
                    [r["hist_valid_coverage"] for r in rows]
                ),
                "top2_rear_l1_m": finite_mean(
                    [r["top2_rear_l1_m"] for r in rows]
                ),
                "top2_peak_candidate_coverage": finite_mean(
                    [r["top2_peak_candidate_coverage"] for r in rows]
                ),
                "top2_occ_recall_at3bin_check": finite_mean(
                    [r["top2_occ_recall_at3bin_check"] for r in rows]
                ),
                "top2_occ_recall_at5bin_check": finite_mean(
                    [r["top2_occ_recall_at5bin_check"] for r in rows]
                ),
            }
        )
    return scene_rows, method_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-start", type=int, default=1)
    parser.add_argument("--scene-end", type=int, default=35)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "table_metric_completion",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame_rows = []
    for scene in range(args.scene_start, args.scene_end + 1):
        frame_rows.extend(evaluate_scene(scene))
        write_csv(args.output_dir / "per_frame_metrics.partial.csv", frame_rows)

    scene_rows, method_rows = summarize(frame_rows)
    write_csv(args.output_dir / "per_frame_metrics.csv", frame_rows)
    write_csv(args.output_dir / "scene_summary.csv", scene_rows)
    write_csv(args.output_dir / "method_macro_summary.csv", method_rows)
    (args.output_dir / "method_macro_summary.json").write_text(
        json.dumps(method_rows, indent=2, allow_nan=True)
    )
    print(json.dumps(method_rows, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
