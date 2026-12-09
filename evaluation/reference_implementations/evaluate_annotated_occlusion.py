#!/usr/bin/env python3
"""Evaluate layered SPAD annotations against TransientNeRF-style outputs.

The evaluator deliberately treats foreground depth and the occluded return as
different targets.  A single rendered depth is used only for foreground.  The
occluded target is evaluated by finding significant local maxima in the
rendered transient histogram.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as torch_functional
from scipy.ndimage import gaussian_filter1d


C = 299792458.0


def load_tensor(path: Path, average_last_channel: bool = False) -> np.ndarray:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not torch.is_tensor(value):
        raise TypeError(f"Expected a tensor in {path}, got {type(value)!r}")
    value = value.detach().cpu()
    if average_last_channel and value.ndim == 4:
        # Collapse the captured RGB replicas before constructing a NumPy view.
        # A raw [192,256,672,3] float tensor is about 400 MB.
        value = value.mean(dim=-1)
    return value.numpy()


def load_shifted_raw_histogram(path: Path, shift: np.ndarray, bin_width_s: float) -> np.ndarray:
    """Load a raw TXT and reproduce the loader's temporal linear interpolation.

    This chunked implementation avoids the loader's roughly 400 MB 5-D grid.
    For an output bin ``t``, the training loader samples raw bin
    ``t - shift / loader_bin_unit``.
    """
    raw = np.loadtxt(path, dtype=np.float32)
    if raw.shape[0] == 192 * 256:
        hist = raw.reshape(192 * 256, raw.shape[1])
    elif raw.shape[1] == 192 * 256:
        hist = raw.T.reshape(192 * 256, raw.shape[0])
    else:
        raise ValueError(f"Unexpected raw histogram shape {raw.shape} in {path}")
    bins = hist.shape[1]
    shift_bins = shift.reshape(-1).astype(np.float32) / (C * float(bin_width_s) / 2.0)
    output = np.zeros_like(hist, dtype=np.float32)
    axis = np.arange(bins, dtype=np.float32)[None, :]
    for start in range(0, hist.shape[0], 2048):
        end = min(hist.shape[0], start + 2048)
        source = axis - shift_bins[start:end, None]
        lower = np.floor(source).astype(np.int32)
        upper = lower + 1
        fraction = source - lower
        valid_lower = (lower >= 0) & (lower < bins)
        valid_upper = (upper >= 0) & (upper < bins)
        lower_clip = np.clip(lower, 0, bins - 1)
        upper_clip = np.clip(upper, 0, bins - 1)
        rows = np.arange(end - start)[:, None]
        lower_value = hist[start:end][rows, lower_clip] * valid_lower
        upper_value = hist[start:end][rows, upper_clip] * valid_upper
        output[start:end] = lower_value * (1.0 - fraction) + upper_value * fraction
    return output.reshape(192, 256, bins)


def scalar(value) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def finite_mean(values) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def resize_prediction_spatial(
    pred_depth: np.ndarray,
    pred_hist: np.ndarray,
    target_shape: tuple[int, int],
    bin_chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly resize a native-resolution prediction to annotation pixels.

    Temporal bins are channels and are never resampled or mixed.  Processing
    them in chunks bounds host memory for 672-bin captured histograms.
    """
    target_h, target_w = target_shape
    depth_tensor = torch.from_numpy(np.asarray(pred_depth, dtype=np.float32))[None, None]
    resized_depth = torch_functional.interpolate(
        depth_tensor, size=target_shape, mode="bilinear", align_corners=False
    )[0, 0].numpy()

    bins = int(pred_hist.shape[-1])
    resized_hist = np.empty((target_h, target_w, bins), dtype=np.float32)
    for start in range(0, bins, bin_chunk):
        end = min(start + bin_chunk, bins)
        chunk = torch.from_numpy(
            np.asarray(pred_hist[..., start:end], dtype=np.float32)
        ).permute(2, 0, 1)[None]
        resized = torch_functional.interpolate(
            chunk, size=target_shape, mode="bilinear", align_corners=False
        )[0].permute(1, 2, 0)
        resized_hist[..., start:end] = resized.numpy()
    return resized_depth, resized_hist


def depth_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, prefix: str) -> dict:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & (target > 0)
    count = int(valid.sum())
    if not count:
        return {
            f"{prefix}_pixels": 0,
            f"{prefix}_mae_m": float("nan"),
            f"{prefix}_rmse_m": float("nan"),
            f"{prefix}_absrel": float("nan"),
        }
    error = pred[valid] - target[valid]
    return {
        f"{prefix}_pixels": count,
        f"{prefix}_mae_m": float(np.mean(np.abs(error))),
        f"{prefix}_rmse_m": float(np.sqrt(np.mean(error**2))),
        f"{prefix}_absrel": float(np.mean(np.abs(error) / np.maximum(target[valid], 1e-6))),
    }


def significant_local_peaks(hist: np.ndarray, relative_height: float) -> np.ndarray:
    """Return a boolean local-maximum mask for [N,T] histograms."""
    hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
    hist = np.maximum(hist, 0.0)
    peak = np.zeros_like(hist, dtype=bool)
    peak[:, 1:-1] = (hist[:, 1:-1] >= hist[:, :-2]) & (hist[:, 1:-1] >= hist[:, 2:])
    threshold = np.max(hist, axis=1, keepdims=True) * float(relative_height)
    peak &= hist >= threshold
    peak &= np.max(hist, axis=1, keepdims=True) > 0
    return peak


def topk_layer_metrics(
    hist: np.ndarray,
    target_fg: np.ndarray,
    target_occ: np.ndarray,
    relative_height: float,
    top_k: int,
    tolerance: float,
) -> dict[str, float]:
    """Match the strongest K significant peaks to two layers one-to-one.

    At most one prediction can explain each target and one prediction cannot
    explain both targets.  This prevents a noisy histogram with dozens of
    local maxima from obtaining a high score merely by chance.
    """
    peaks = significant_local_peaks(hist, relative_height)
    scores = np.where(peaks, hist, -np.inf)
    k = min(int(top_k), hist.shape[1])
    selected = np.argpartition(scores, kth=hist.shape[1] - k, axis=1)[:, -k:]
    selected_scores = np.take_along_axis(scores, selected, axis=1)
    order = np.argsort(selected_scores, axis=1)[:, ::-1]
    selected = np.take_along_axis(selected, order, axis=1)
    selected_scores = np.take_along_axis(selected_scores, order, axis=1)
    valid = np.isfinite(selected_scores)

    fg_hit = valid & (np.abs(selected - target_fg[:, None]) <= float(tolerance))
    occ_hit = valid & (np.abs(selected - target_occ[:, None]) <= float(tolerance))
    any_layer_hit = fg_hit.any(axis=1) | occ_hit.any(axis=1)

    # Determine whether two distinct selected peaks can match the two targets.
    distinct = ~np.eye(k, dtype=bool)[None, :, :]
    two_distinct_matches = (
        fg_hit[:, :, None] & occ_hit[:, None, :] & distinct
    ).any(axis=(1, 2))
    matched_layers = any_layer_hit.astype(np.int32) + two_distinct_matches.astype(np.int32)
    predicted_count = valid.sum(axis=1)

    matched_total = int(matched_layers.sum())
    predicted_total = int(predicted_count.sum())
    target_total = int(2 * hist.shape[0])
    precision = float(matched_total / max(predicted_total, 1))
    recall = float(matched_total / max(target_total, 1))
    f1 = float(2.0 * precision * recall / max(precision + recall, 1e-12))
    prefix = f"top{top_k}"
    suffix = f"at{int(tolerance)}bin"
    return {
        f"{prefix}_fg_peak_recall_{suffix}": float(fg_hit.any(axis=1).mean()),
        f"{prefix}_occ_peak_recall_{suffix}": float(occ_hit.any(axis=1).mean()),
        f"{prefix}_two_layer_precision_{suffix}": precision,
        f"{prefix}_two_layer_recall_{suffix}": recall,
        f"{prefix}_two_layer_f1_{suffix}": f1,
        f"{prefix}_false_peaks_per_pixel_{suffix}": float(
            np.maximum(predicted_count - matched_layers, 0).mean()
        ),
        f"{prefix}_selected_peaks_per_pixel": float(predicted_count.mean()),
    }


def nearest_peak_distance(
    hist: np.ndarray,
    target_bin: np.ndarray,
    relative_height: float,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return nearest significant peak distance, peak index and candidate flag."""
    n, bins = hist.shape
    distances = np.full(n, np.inf, dtype=np.float32)
    indices = np.full(n, -1, dtype=np.int32)
    candidates = np.zeros(n, dtype=bool)
    axis = np.arange(bins, dtype=np.float32)[None, :]
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        peaks = significant_local_peaks(hist[start:end], relative_height)
        dist = np.abs(axis - target_bin[start:end, None])
        dist[~peaks] = np.inf
        best = np.argmin(dist, axis=1)
        best_dist = dist[np.arange(end - start), best]
        has_peak = np.isfinite(best_dist)
        distances[start:end] = best_dist
        indices[start:end] = np.where(has_peak, best, -1)
        candidates[start:end] = has_peak
    return distances, indices, candidates


def window_energy_ratio(hist: np.ndarray, target_bin: np.ndarray, radius: int = 3) -> np.ndarray:
    bins = hist.shape[1]
    center = np.rint(target_bin).astype(np.int64)
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)[None, :]
    index = np.clip(center[:, None] + offsets, 0, bins - 1)
    local = np.take_along_axis(np.maximum(hist, 0.0), index, axis=1).sum(axis=1)
    total = np.maximum(hist, 0.0).sum(axis=1)
    return local / np.maximum(total, 1e-12)


def save_visualization(
    path: Path,
    fg_gt: np.ndarray,
    pred_depth: np.ndarray,
    occ_gt: np.ndarray,
    occ_pred: np.ndarray,
    fg_mask: np.ndarray,
    occ_mask: np.ndarray,
    title: str,
) -> None:
    values = np.concatenate([fg_gt[fg_mask], occ_gt[occ_mask]])
    values = values[np.isfinite(values) & (values > 0)]
    if values.size:
        vmin, vmax = np.percentile(values, [1, 99])
        if vmax <= vmin:
            vmax = vmin + 1e-6
    else:
        vmin, vmax = 0.0, 1.0

    panels = [
        (np.where(fg_mask, fg_gt, np.nan), "foreground GT"),
        (np.where(fg_mask | occ_mask, pred_depth, np.nan), "dominant predicted peak"),
        (np.where(occ_mask, occ_gt, np.nan), "occluded GT"),
        (np.where(occ_mask, occ_pred, np.nan), "oracle-nearest predicted peak (eval only)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    image = None
    for axis, (data, panel_title) in zip(axes, panels):
        image = axis.imshow(data, cmap="inferno", vmin=vmin, vmax=vmax)
        axis.set_title(panel_title)
        axis.axis("off")
    fig.suptitle(title)
    if image is not None:
        fig.colorbar(image, ax=axes, fraction=0.02, pad=0.01, label="depth (m)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(args: argparse.Namespace) -> tuple[list[dict], dict]:
    scene = f"{int(args.scene):03d}"
    scene_name = f"scene_{scene}"
    transforms_path = args.prepared_root / scene_name / "poses" / f"transforms_{args.split}.json"
    transforms = json.loads(transforms_path.read_text(encoding="utf-8"))

    intrinsics_path = args.prepared_root / scene_name / args.intrinsics_basename
    intrinsics = np.load(intrinsics_path, allow_pickle=True).item()
    shift = np.asarray(intrinsics["shift"], dtype=np.float32).squeeze()
    if shift.shape == (256, 192):
        shift = shift.T
    if shift.shape != (192, 256):
        raise ValueError(f"Unexpected shift shape {shift.shape} in {intrinsics_path}")
    offset_valid = np.isfinite(shift) & (np.abs(shift) < float(args.invalid_offset_abs))

    annotation_dir = args.annotation_root / scene_name
    args.output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = args.output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = []
    visualization_count = 0
    for index, frame in enumerate(transforms["frames"]):
        frame_path = Path(frame.get("file_path", frame.get("filepath")))
        basename = frame_path.stem
        gt_path = annotation_dir / f"{basename}_recon_gt.npz"
        if args.raw_measurement_baseline:
            required_paths = (gt_path, frame_path)
            pred_depth_path = pred_hist_path = None
        else:
            pred_depth_path = args.pred_dir / f"test_{index}_depth.pt"
            pred_hist_path = args.pred_dir / f"test_{index}_conv.pt"
            required_paths = (gt_path, pred_depth_path, pred_hist_path)
        missing = [str(path) for path in required_paths if not path.is_file()]
        if missing:
            skipped.append({"index": index, "frame": basename, "missing": missing})
            continue

        with np.load(gt_path, allow_pickle=False) as gt:
            annotation_bin_unit = scalar(gt["bin_unit"])
            fg_mask_raw = np.asarray(gt["foreground_mask"]) > 0
            occ_mask_raw = np.asarray(gt["occluded_mask"]) > 0
            fg_depth_raw = np.asarray(gt["foreground_depth"], dtype=np.float32)
            fg_bin_raw = np.asarray(gt["foreground_bin"], dtype=np.float32)
            occ_depth_raw = np.asarray(gt["occluded_depth"], dtype=np.float32)
            occ_bin_raw = np.asarray(gt["occluded_bin"], dtype=np.float32)

        if args.raw_measurement_baseline:
            pred_depth = np.full(shift.shape, np.nan, dtype=np.float32)
            pred_hist = load_shifted_raw_histogram(frame_path, shift, args.loader_bin_width_s)
        else:
            pred_depth = np.asarray(load_tensor(pred_depth_path), dtype=np.float32).squeeze()
            pred_hist = np.asarray(
                load_tensor(pred_hist_path, average_last_channel=True), dtype=np.float32
            )
        if pred_depth.shape != shift.shape or pred_hist.shape[:2] != shift.shape:
            if not args.resize_predictions:
                raise ValueError(
                    f"Resolution mismatch for test_{index}: depth={pred_depth.shape}, "
                    f"hist={pred_hist.shape}, GT={shift.shape}; pass "
                    "--resize-predictions for native low-resolution outputs"
                )
            if pred_depth.shape != pred_hist.shape[:2]:
                raise ValueError(
                    f"Prediction depth/hist mismatch for test_{index}: "
                    f"depth={pred_depth.shape}, hist={pred_hist.shape}"
                )
            pred_depth, pred_hist = resize_prediction_spatial(
                pred_depth, pred_hist, shift.shape
            )

        # A failed renderer may emit NaN/Inf values.  Count them explicitly
        # and treat them as zero signal so Gaussian smoothing cannot spread a
        # non-finite value into otherwise valid temporal bins.  This preserves
        # the failure as a missed return instead of silently skipping it.
        pred_hist_nonfinite_fraction = float(np.mean(~np.isfinite(pred_hist)))
        pred_hist = np.nan_to_num(pred_hist, nan=0.0, posinf=0.0, neginf=0.0)

        loader_bin_unit = C * float(args.loader_bin_width_s) / 2.0
        physical_bin_unit = C * float(args.physical_bin_width_s) / 2.0
        fg_depth_from_bin = fg_bin_raw * physical_bin_unit
        occ_depth_from_bin = occ_bin_raw * physical_bin_unit
        if args.offset_mode == "add":
            # Stored annotation bin indices refer to raw device bins and are
            # valid even though the exporter's metre-per-bin metadata is not.
            # Reproduce the loader's shift using its configured bin width.
            fg_bin = fg_bin_raw + shift / loader_bin_unit
            occ_bin = occ_bin_raw + shift / loader_bin_unit
            fg_geometry_depth = fg_depth_from_bin + shift
            occ_geometry_depth = occ_depth_from_bin + shift
        elif args.offset_mode == "subtract":
            fg_bin = fg_bin_raw - shift / loader_bin_unit
            occ_bin = occ_bin_raw - shift / loader_bin_unit
            fg_geometry_depth = fg_depth_from_bin - shift
            occ_geometry_depth = occ_depth_from_bin - shift
        else:
            fg_bin, occ_bin = fg_bin_raw, occ_bin_raw
            fg_geometry_depth, occ_geometry_depth = fg_depth_from_bin, occ_depth_from_bin

        # Peak-domain distances are converted with the independently confirmed
        # physical device calibration, never the legacy exporter metadata.
        fg_peak_depth = fg_bin * physical_bin_unit
        occ_peak_depth = occ_bin * physical_bin_unit

        fg_only_mask = fg_mask_raw & ~occ_mask_raw & offset_valid & (fg_peak_depth > 0)
        occ_mask = (
            occ_mask_raw
            & offset_valid
            & (occ_peak_depth > 0)
            & np.isfinite(occ_bin)
            & (occ_bin >= 1)
            & (occ_bin < pred_hist.shape[-1] - 1)
        )

        row = {
            "scene": scene_name,
            "split": args.split,
            "test_index": index,
            "frame_name": basename,
            "annotation_bin_unit_m_stored": annotation_bin_unit,
            "physical_bin_unit_m": physical_bin_unit,
            "loader_bin_unit_m": loader_bin_unit,
            "offset_mode": args.offset_mode,
            "offset_valid_pixels": int(offset_valid.sum()),
            "pred_hist_nonfinite_fraction": pred_hist_nonfinite_fraction,
        }
        fg_pred_peak_depth_map = np.full_like(pred_depth, np.nan, dtype=np.float32)
        if fg_only_mask.any():
            hist_fg = np.maximum(pred_hist[fg_only_mask], 0.0)
            if args.peak_smooth_sigma > 0:
                hist_fg = gaussian_filter1d(
                    hist_fg, sigma=float(args.peak_smooth_sigma), axis=-1, mode="nearest"
                )
            fg_dominant_bin = np.argmax(hist_fg, axis=1).astype(np.float32)
            fg_pred_peak_depth_map[fg_only_mask] = fg_dominant_bin * physical_bin_unit
        row.update(
            depth_metrics(fg_pred_peak_depth_map, fg_peak_depth, fg_only_mask, "fg_peak_depth")
        )
        row.update(
            depth_metrics(pred_depth, fg_geometry_depth, fg_only_mask, "fg_volume_depth_diagnostic")
        )
        row.update(
            depth_metrics(
                pred_depth, occ_geometry_depth, occ_mask, "occ_single_depth_diagnostic"
            )
        )

        occ_pred_depth_map = np.full_like(pred_depth, np.nan, dtype=np.float32)
        if occ_mask.any():
            hist_occ = np.maximum(pred_hist[occ_mask], 0.0)
            if args.peak_smooth_sigma > 0:
                hist_for_peaks = gaussian_filter1d(
                    hist_occ, sigma=float(args.peak_smooth_sigma), axis=-1, mode="nearest"
                )
            else:
                hist_for_peaks = hist_occ
            target_occ = occ_bin[occ_mask]
            target_fg = fg_bin[occ_mask]
            distance, peak_index, has_candidate = nearest_peak_distance(
                hist_for_peaks, target_occ, args.peak_rel_height
            )
            fg_distance, _, fg_has_candidate = nearest_peak_distance(
                hist_for_peaks, target_fg, args.peak_rel_height
            )
            peak_mask = significant_local_peaks(hist_for_peaks, args.peak_rel_height)
            peak_axis = np.arange(hist_occ.shape[1], dtype=np.float32)[None, :]
            near_occ = np.abs(peak_axis - target_occ[:, None]) <= 3.0
            near_fg = np.abs(peak_axis - target_fg[:, None]) <= 3.0
            matched_pred = peak_mask & (near_occ | near_fg)
            pred_peak_count = peak_mask.sum(axis=1)
            matched_pred_count = matched_pred.sum(axis=1)
            fg_peak_matched = np.any(peak_mask & near_fg, axis=1)
            occ_peak_matched = np.any(peak_mask & near_occ, axis=1)
            precision_micro = float(matched_pred_count.sum() / max(pred_peak_count.sum(), 1))
            layered_recall_micro = float(
                (fg_peak_matched.sum() + occ_peak_matched.sum()) / max(2 * len(target_occ), 1)
            )
            layered_f1 = float(
                2.0 * precision_micro * layered_recall_micro
                / max(precision_micro + layered_recall_micro, 1e-12)
            )
            finite_distance = np.isfinite(distance)
            dominant = np.argmax(hist_for_peaks, axis=1).astype(np.float32)
            energy_ratio_3 = window_energy_ratio(hist_occ, target_occ, radius=3)
            energy_ratio_5 = window_energy_ratio(hist_occ, target_occ, radius=5)
            energy_ratio_10 = window_energy_ratio(hist_occ, target_occ, radius=10)

            row.update(
                {
                    "occ_pixels": int(occ_mask.sum()),
                    "occ_peak_rel_height": float(args.peak_rel_height),
                    "occ_peak_smooth_sigma_bins": float(args.peak_smooth_sigma),
                    "occ_peak_candidate_rate": float(has_candidate.mean()),
                    "occ_pred_peak_count_mean": float(pred_peak_count.mean()),
                    "occ_region_fg_peak_candidate_rate": float(
                        fg_has_candidate.mean()
                    ),
                    "occ_region_fg_peak_recall_at_1bin": float(
                        np.mean(fg_distance <= 1.0)
                    ),
                    "occ_region_fg_peak_recall_at_3bin": float(
                        np.mean(fg_distance <= 3.0)
                    ),
                    "occ_region_fg_peak_recall_at_5bin": float(
                        np.mean(fg_distance <= 5.0)
                    ),
                    "occ_region_fg_peak_nearest_bin_mae": finite_mean(
                        fg_distance[np.isfinite(fg_distance)]
                    ),
                    "occ_region_fg_peak_nearest_depth_mae_m": finite_mean(
                        fg_distance[np.isfinite(fg_distance)] * physical_bin_unit
                    ),
                    "two_layer_peak_precision_at3bin": precision_micro,
                    "two_layer_peak_recall_at3bin": layered_recall_micro,
                    "two_layer_peak_f1_at3bin": layered_f1,
                    "occ_peak_recall_at_1bin": float(np.mean(distance <= 1.0)),
                    "occ_peak_recall_at_3bin": float(np.mean(distance <= 3.0)),
                    "occ_peak_recall_at_5bin": float(np.mean(distance <= 5.0)),
                    "occ_peak_recall_at_10bin": float(np.mean(distance <= 10.0)),
                    "occ_peak_nearest_bin_mae": finite_mean(distance[finite_distance]),
                    "occ_peak_nearest_depth_mae_m": finite_mean(
                        distance[finite_distance] * physical_bin_unit
                    ),
                    "occ_peak_matched_bin_mae_at5": finite_mean(distance[distance <= 5.0]),
                    "occ_peak_matched_bin_mae_at10": finite_mean(distance[distance <= 10.0]),
                    "occ_peak_dominant_bin_mae": finite_mean(np.abs(dominant - target_occ)),
                    "occ_peak_dominant_depth_mae_m": finite_mean(
                        np.abs(dominant - target_occ) * physical_bin_unit
                    ),
                    "occ_window3_energy_ratio": finite_mean(energy_ratio_3),
                    "occ_window5_energy_ratio": finite_mean(energy_ratio_5),
                    "occ_window10_energy_ratio": finite_mean(energy_ratio_10),
                }
            )
            for top_k in (2, 3, 5):
                for tolerance in (3.0, 5.0):
                    row.update(
                        topk_layer_metrics(
                            hist_for_peaks,
                            target_fg,
                            target_occ,
                            args.peak_rel_height,
                            top_k,
                            tolerance,
                        )
                    )
            pred_depth_values = np.where(
                peak_index >= 0, peak_index * physical_bin_unit, np.nan
            )
            occ_pred_depth_map[occ_mask] = pred_depth_values
        else:
            row.update(
                {
                    "occ_pixels": 0,
                    "occ_peak_rel_height": float(args.peak_rel_height),
                    "occ_peak_smooth_sigma_bins": float(args.peak_smooth_sigma),
                    "occ_peak_candidate_rate": float("nan"),
                    "occ_pred_peak_count_mean": float("nan"),
                    "occ_region_fg_peak_candidate_rate": float("nan"),
                    "occ_region_fg_peak_recall_at_1bin": float("nan"),
                    "occ_region_fg_peak_recall_at_3bin": float("nan"),
                    "occ_region_fg_peak_recall_at_5bin": float("nan"),
                    "occ_region_fg_peak_nearest_bin_mae": float("nan"),
                    "occ_region_fg_peak_nearest_depth_mae_m": float("nan"),
                    "two_layer_peak_precision_at3bin": float("nan"),
                    "two_layer_peak_recall_at3bin": float("nan"),
                    "two_layer_peak_f1_at3bin": float("nan"),
                    "occ_peak_recall_at_1bin": float("nan"),
                    "occ_peak_recall_at_3bin": float("nan"),
                    "occ_peak_recall_at_5bin": float("nan"),
                    "occ_peak_recall_at_10bin": float("nan"),
                    "occ_peak_nearest_bin_mae": float("nan"),
                    "occ_peak_nearest_depth_mae_m": float("nan"),
                    "occ_peak_matched_bin_mae_at5": float("nan"),
                    "occ_peak_matched_bin_mae_at10": float("nan"),
                    "occ_peak_dominant_bin_mae": float("nan"),
                    "occ_peak_dominant_depth_mae_m": float("nan"),
                    "occ_window3_energy_ratio": float("nan"),
                    "occ_window5_energy_ratio": float("nan"),
                    "occ_window10_energy_ratio": float("nan"),
                }
            )
            for top_k in (2, 3, 5):
                for tolerance in (3, 5):
                    prefix = f"top{top_k}"
                    suffix = f"at{tolerance}bin"
                    row.update(
                        {
                            f"{prefix}_fg_peak_recall_{suffix}": float("nan"),
                            f"{prefix}_occ_peak_recall_{suffix}": float("nan"),
                            f"{prefix}_two_layer_precision_{suffix}": float("nan"),
                            f"{prefix}_two_layer_recall_{suffix}": float("nan"),
                            f"{prefix}_two_layer_f1_{suffix}": float("nan"),
                            f"{prefix}_false_peaks_per_pixel_{suffix}": float("nan"),
                            f"{prefix}_selected_peaks_per_pixel": float("nan"),
                        }
                    )

        rows.append(row)
        if visualization_count < args.max_visualizations and occ_mask.any():
            save_visualization(
                viz_dir / f"test_{index:03d}_{basename}_occlusion_eval.png",
                fg_peak_depth,
                fg_pred_peak_depth_map,
                occ_peak_depth,
                occ_pred_depth_map,
                fg_only_mask,
                occ_mask,
                f"{scene_name} {args.split} test_{index}",
            )
            visualization_count += 1
        del pred_hist, pred_depth, fg_pred_peak_depth_map, occ_pred_depth_map
        gc.collect()

    metric_keys = [
        key
        for key in (rows[0].keys() if rows else [])
        if key not in {"scene", "split", "test_index", "frame_name", "offset_mode"}
        and isinstance(rows[0][key], (int, float))
        and not key.endswith("pixels")
    ]
    summary = {
        "scene": scene_name,
        "split": args.split,
        "prediction_source": "shifted_raw_measurement" if args.raw_measurement_baseline else "model",
        "pred_dir": None if args.raw_measurement_baseline else str(args.pred_dir.resolve()),
        "annotation_dir": str(annotation_dir.resolve()),
        "intrinsics_path": str(intrinsics_path.resolve()),
        "offset_mode": args.offset_mode,
        "peak_rel_height": float(args.peak_rel_height),
        "peak_smooth_sigma_bins": float(args.peak_smooth_sigma),
        "resize_predictions": bool(args.resize_predictions),
        "annotation_bin_unit_m_stored": finite_mean(
            [row["annotation_bin_unit_m_stored"] for row in rows]
        ),
        "physical_bin_width_s": float(args.physical_bin_width_s),
        "physical_bin_unit_m": C * float(args.physical_bin_width_s) / 2.0,
        "loader_bin_width_s": float(args.loader_bin_width_s),
        "loader_bin_unit_m": C * float(args.loader_bin_width_s) / 2.0,
        "frames_in_split": len(transforms["frames"]),
        "frames_evaluated": len(rows),
        "frames_skipped": len(skipped),
        "skipped": skipped,
        "macro_frame_metrics": {key: finite_mean([row[key] for row in rows]) for key in metric_keys},
        "total_fg_only_pixels": int(sum(row["fg_peak_depth_pixels"] for row in rows)),
        "total_occ_pixels": int(sum(row["occ_pixels"] for row in rows)),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, help="Scene number, e.g. 030")
    parser.add_argument("--pred-dir", type=Path)
    parser.add_argument("--raw-measurement-baseline", action="store_true")
    parser.add_argument("--annotation-root", type=Path, default=Path("/home/lurui/output"))
    parser.add_argument(
        "--prepared-root", type=Path, default=Path("/home/lurui/transientnerf/prepared_spadis")
    )
    parser.add_argument(
        "--intrinsics-basename",
        default="intrinsics_opencv.npy",
        help="Intrinsics/shift file under each prepared scene directory.",
    )
    parser.add_argument("--split", default="test", choices=("test", "train"))
    parser.add_argument("--offset-mode", default="add", choices=("add", "subtract", "none"))
    parser.add_argument("--invalid-offset-abs", type=float, default=10.0)
    parser.add_argument("--peak-rel-height", type=float, default=0.05)
    parser.add_argument("--peak-smooth-sigma", type=float, default=3.0)
    parser.add_argument("--loader-bin-width-s", type=float, default=7.5e-10)
    parser.add_argument("--physical-bin-width-s", type=float, default=7.5e-10)
    parser.add_argument("--max-visualizations", type=int, default=4)
    parser.add_argument(
        "--resize-predictions",
        action="store_true",
        help=(
            "Bilinearly resize native spatial predictions to the annotation "
            "resolution without resampling temporal bins (needed by Angelo 2x downsampling)"
        ),
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not args.raw_measurement_baseline and args.pred_dir is None:
        parser.error("--pred-dir is required unless --raw-measurement-baseline is set")

    rows, summary = evaluate(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_frame_metrics.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
