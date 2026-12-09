#!/usr/bin/env python3
"""Common full-frame audit for SPADIS NeRF-style evaluation exports.

The same audit is used for held-out front views and independent behind views.
It deliberately reports both amplitude-sensitive and per-waveform
shape-sensitive scores, plus an all-zero baseline for sparse histograms.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as torch_functional
import lpips
from scipy.ndimage import gaussian_filter1d
from skimage.metrics import structural_similarity


def mean(rows, key):
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    return float(np.nanmean(values))


def load_prediction_histogram(path):
    value = torch.load(path, map_location="cpu")
    if isinstance(value, dict):
        for key in ("hist", "transient", "rgb", "prediction"):
            if key in value:
                value = value[key]
                break
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float32).squeeze()
    if value.ndim == 4 and value.shape[-1] == 3:
        value = value.mean(axis=-1)
    if value.ndim != 3:
        raise ValueError(f"Expected [H,W,B] prediction in {path}, got {value.shape}")
    return value


def resize_histogram_spatial(hist, target_hw):
    if hist.shape[:2] == tuple(target_hw):
        return hist
    tensor = torch.from_numpy(hist).permute(2, 0, 1).unsqueeze(0)
    resized = torch_functional.interpolate(
        tensor, size=tuple(target_hw), mode="bilinear", align_corners=False
    )
    return resized.squeeze(0).permute(1, 2, 0).numpy()


def intensity_metrics(gt_hist, pred_hist, mask, lpips_model):
    gt = np.maximum(gt_hist, 0.0).max(axis=-1)
    pred = np.maximum(pred_hist, 0.0).max(axis=-1)
    gt = np.clip(gt, 0.0, 1.0) ** (1.0 / 2.2)
    pred = np.clip(pred, 0.0, 1.0) ** (1.0 / 2.2)
    gt_eval = np.where(mask, gt, 0.0).astype(np.float32)
    pred_eval = np.where(mask, pred, 0.0).astype(np.float32)
    ssim = float(structural_similarity(gt_eval, pred_eval, data_range=1.0))
    gt_tensor = torch.from_numpy(np.repeat(gt_eval[..., None], 3, axis=2))
    pred_tensor = torch.from_numpy(np.repeat(pred_eval[..., None], 3, axis=2))
    gt_tensor = gt_tensor.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    pred_tensor = pred_tensor.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    perceptual = float(lpips_model(gt_tensor, pred_tensor).detach().cpu().item())
    return ssim, perceptual


def waveform_shape_metrics(gt_hist, pred_hist, mask):
    """Return amplitude-invariant waveform metrics on valid pixels."""
    gt = np.clip(np.asarray(gt_hist[mask], dtype=np.float32), 0.0, None)
    pred = np.clip(np.asarray(pred_hist[mask], dtype=np.float32), 0.0, None)
    if gt.size == 0:
        return {
            "waveform_cosine_similarity": float("nan"),
            "waveform_total_variation_distance": float("nan"),
            "waveform_wasserstein_bins": float("nan"),
        }

    gt_norm = np.linalg.norm(gt, axis=1)
    pred_norm = np.linalg.norm(pred, axis=1)
    cosine = np.sum(gt * pred, axis=1) / np.maximum(gt_norm * pred_norm, 1e-12)

    gt_prob = gt / np.maximum(np.sum(gt, axis=1, keepdims=True), 1e-12)
    pred_prob = pred / np.maximum(np.sum(pred, axis=1, keepdims=True), 1e-12)
    total_variation = 0.5 * np.sum(np.abs(gt_prob - pred_prob), axis=1)
    wasserstein_bins = np.sum(
        np.abs(np.cumsum(gt_prob, axis=1) - np.cumsum(pred_prob, axis=1)),
        axis=1,
    )
    return {
        "waveform_cosine_similarity": float(np.mean(cosine, dtype=np.float64)),
        "waveform_total_variation_distance": float(
            np.mean(total_variation, dtype=np.float64)
        ),
        "waveform_wasserstein_bins": float(
            np.mean(wasserstein_bins, dtype=np.float64)
        ),
    }


def _topk_peak_indices(hist, top_k, relative_height, smooth_sigma):
    hist = np.maximum(np.asarray(hist, dtype=np.float32), 0.0)
    if smooth_sigma > 0:
        hist = gaussian_filter1d(hist, sigma=smooth_sigma, axis=1, mode="nearest")
    is_peak = np.zeros_like(hist, dtype=bool)
    is_peak[:, 1:-1] = (hist[:, 1:-1] >= hist[:, :-2]) & (
        hist[:, 1:-1] >= hist[:, 2:]
    )
    is_peak &= hist >= relative_height * np.max(hist, axis=1, keepdims=True)
    scores = np.where(is_peak, hist, -np.inf)
    k = min(int(top_k), hist.shape[1])
    selected = np.argpartition(scores, -k, axis=1)[:, -k:]
    selected_scores = np.take_along_axis(scores, selected, axis=1)
    order = np.argsort(selected_scores, axis=1)[:, ::-1]
    selected = np.take_along_axis(selected, order, axis=1).astype(np.int32)
    selected_scores = np.take_along_axis(selected_scores, order, axis=1)
    selected[~np.isfinite(selected_scores)] = -1
    return selected


def topk_peak_set_metrics(
    gt_hist, pred_hist, mask, top_k=2, relative_height=0.05, smooth_sigma=3.0
):
    """One-to-one matching of strongest measured and rendered histogram peaks."""
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return {}
    permutations = list(itertools.permutations(range(top_k)))
    gt_total = pred_total = 0
    matched_total = {3: 0, 5: 0}
    false_total = {3: 0, 5: 0}
    batch_size = 4096
    for start in range(0, len(coordinates), batch_size):
        coord = coordinates[start : start + batch_size]
        yy, xx = coord[:, 0], coord[:, 1]
        gt = np.asarray(gt_hist[yy, xx], dtype=np.float32)
        pred = np.asarray(pred_hist[yy, xx], dtype=np.float32)
        gt_idx = _topk_peak_indices(gt, top_k, relative_height, smooth_sigma)
        pred_idx = _topk_peak_indices(pred, top_k, relative_height, smooth_sigma)
        gt_count = np.sum(gt_idx >= 0, axis=1)
        pred_count = np.sum(pred_idx >= 0, axis=1)
        gt_total += int(np.sum(gt_count))
        pred_total += int(np.sum(pred_count))
        for tolerance in (3, 5):
            match_counts = []
            for permutation in permutations:
                count = np.zeros(gt_idx.shape[0], dtype=np.int16)
                for gt_slot, pred_slot in enumerate(permutation):
                    valid = (gt_idx[:, gt_slot] >= 0) & (pred_idx[:, pred_slot] >= 0)
                    count += valid & (
                        np.abs(gt_idx[:, gt_slot] - pred_idx[:, pred_slot]) <= tolerance
                    )
                match_counts.append(count)
            matched = np.max(np.stack(match_counts, axis=1), axis=1)
            matched_total[tolerance] += int(np.sum(matched))
            false_total[tolerance] += int(np.sum(pred_count - matched))

    result = {
        f"top{top_k}_gt_peaks_per_pixel": float(gt_total / len(coordinates)),
        f"top{top_k}_pred_peaks_per_pixel": float(pred_total / len(coordinates)),
    }
    for tolerance in (3, 5):
        precision = float(matched_total[tolerance] / max(pred_total, 1))
        recall = float(matched_total[tolerance] / max(gt_total, 1))
        f1 = float(2 * precision * recall / max(precision + recall, 1e-12))
        result.update(
            {
                f"top{top_k}_peak_set_precision_at{tolerance}bin": precision,
                f"top{top_k}_peak_set_recall_at{tolerance}bin": recall,
                f"top{top_k}_peak_set_f1_at{tolerance}bin": f1,
                f"top{top_k}_false_peaks_per_pixel_at{tolerance}bin": float(
                    false_total[tolerance] / len(coordinates)
                ),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        help="Optional Angelo/Flying directory containing test_INDEX_conv.pt.",
    )
    parser.add_argument(
        "--prediction-label",
        default="transientnerf",
        help="Method/run label recorded in the output summary.",
    )
    parser.add_argument(
        "--resize-predictions",
        action="store_true",
        help="Resize only spatial dimensions to the canonical GT resolution.",
    )
    parser.add_argument(
        "--regime",
        choices=("train_fit", "front_heldout", "behind_independent"),
        required=True,
        help="Evaluation track; tracks are never aggregated together.",
    )
    parser.add_argument("--bin-unit-m", type=float, default=0.11242217175)
    parser.add_argument("--far-plane", type=float, default=30.0)
    args = parser.parse_args()

    source_rows = json.loads(
        (args.results_dir / f"{args.prefix}_metrics_per_image.json").read_text()
    )
    lpips_model = lpips.LPIPS(net="vgg").eval().cpu()
    rows = []
    for prediction_index, source in enumerate(source_rows):
        stem = args.results_dir / f"{args.prefix}_test{source['frame_id']}"
        mask = np.load(str(stem) + "_valid_mask.npy").astype(bool)
        gt_depth = np.load(str(stem) + "_depth_gt.npy", mmap_mode="r")
        if args.prediction_dir is None:
            pred_hist = np.load(str(stem) + "_hist_pred.npy", mmap_mode="r")
        else:
            pred_path = args.prediction_dir / f"test_{prediction_index}_conv.pt"
            if not pred_path.is_file():
                raise FileNotFoundError(pred_path)
            pred_hist = load_prediction_histogram(pred_path)
        gt_hist = np.load(str(stem) + "_hist_gt.npy", mmap_mode="r")
        if pred_hist.shape[:2] != gt_hist.shape[:2]:
            if not args.resize_predictions:
                raise ValueError(
                    f"Prediction {prediction_index} spatial shape {pred_hist.shape[:2]} "
                    f"does not match canonical GT {gt_hist.shape[:2]}"
                )
            pred_hist = resize_histogram_spatial(pred_hist, gt_hist.shape[:2])
        if pred_hist.shape[-1] != gt_hist.shape[-1]:
            raise ValueError(
                f"Prediction {prediction_index} has {pred_hist.shape[-1]} bins; "
                f"canonical GT has {gt_hist.shape[-1]}"
            )
        pred_hist = np.nan_to_num(pred_hist, nan=0.0, posinf=0.0, neginf=0.0)
        pred_depth = np.argmax(pred_hist, axis=-1).astype(np.float32) * args.bin_unit_m
        valid = mask & np.isfinite(gt_depth) & np.isfinite(pred_depth)
        within = valid & (gt_depth <= args.far_plane)
        beyond = valid & (gt_depth > args.far_plane)
        error = np.abs(np.asarray(gt_depth) - np.asarray(pred_depth))
        gt_eval = np.clip(np.asarray(gt_hist[mask], dtype=np.float32), 0.0, 1.0)
        pred_eval = np.clip(np.asarray(pred_hist[mask], dtype=np.float32), 0.0, 1.0)
        zero_mse = float(np.mean(gt_eval * gt_eval, dtype=np.float64))
        model_mse = float(np.mean((gt_eval - pred_eval) ** 2, dtype=np.float64))
        zero_psnr = float(20.0 * np.log10(1.0 / np.sqrt(zero_mse + 1e-12)))
        model_psnr = float(20.0 * np.log10(1.0 / np.sqrt(model_mse + 1e-12)))

        # One global gain diagnoses shape quality without allowing an
        # independent, overly generous rescaling of every pixel.
        gain = float(
            np.sum(gt_eval * pred_eval, dtype=np.float64)
            / max(np.sum(pred_eval * pred_eval, dtype=np.float64), 1e-12)
        )
        gain_mse = float(
            np.mean((gt_eval - gain * pred_eval) ** 2, dtype=np.float64)
        )
        gain_psnr = float(20.0 * np.log10(1.0 / np.sqrt(gain_mse + 1e-12)))
        shape_metrics = waveform_shape_metrics(gt_hist, pred_hist, mask)
        peak_set_metrics = topk_peak_set_metrics(gt_hist, pred_hist, mask)

        gt_intensity = np.maximum(gt_hist, 0.0).max(axis=-1)
        pred_intensity = np.maximum(pred_hist, 0.0).max(axis=-1)
        intensity_ssim, intensity_lpips = intensity_metrics(
            gt_hist, pred_hist, mask, lpips_model
        )
        row = dict(source)
        row.update(
            {
                "intensity_ssim": intensity_ssim,
                "intensity_lpips": intensity_lpips,
                "depth_l1": float(np.mean(error[valid])) if valid.any() else float("nan"),
                "valid_pixels": int(valid.sum()),
                "within_far_pixels": int(within.sum()),
                "beyond_far_pixels": int(beyond.sum()),
                "beyond_far_fraction": float(beyond.sum() / max(valid.sum(), 1)),
                "depth_l1_within_far_m": float(np.mean(error[within])) if within.any() else float("nan"),
                "gt_depth_median_m": float(np.median(gt_depth[valid])),
                "pred_depth_median_m": float(np.median(pred_depth[valid])),
                "pred_depth_le_1m_fraction": float(np.mean(pred_depth[valid] <= 1.0)),
                "dominant_recall_at_3bin_within_far": float(np.mean(error[within] <= 3 * args.bin_unit_m)),
                "dominant_recall_at_5bin_within_far": float(np.mean(error[within] <= 5 * args.bin_unit_m)),
                "dominant_recall_at_10bin_within_far": float(np.mean(error[within] <= 10 * args.bin_unit_m)),
                "zero_waveform_psnr": zero_psnr,
                "fixed_range_waveform_psnr": model_psnr,
                "waveform_psnr_gain_over_zero_db": model_psnr - zero_psnr,
                "waveform_optimal_global_gain": gain,
                "waveform_gain_aligned_psnr": gain_psnr,
                "waveform_gain_aligned_psnr_gain_over_zero_db": gain_psnr - zero_psnr,
                "raw_hist_energy_pred_over_gt": float(
                    np.sum(pred_hist[mask], dtype=np.float64)
                    / max(np.sum(gt_hist[mask], dtype=np.float64), 1e-12)
                ),
                "peak_intensity_sum_pred_over_gt": float(
                    np.sum(pred_intensity[mask], dtype=np.float64)
                    / max(np.sum(gt_intensity[mask], dtype=np.float64), 1e-12)
                ),
                **shape_metrics,
                **peak_set_metrics,
            }
        )
        rows.append(row)

    total_valid = sum(row["valid_pixels"] for row in rows)
    total_beyond = sum(row["beyond_far_pixels"] for row in rows)
    summary = {
        "prefix": args.prefix,
        "prediction_label": args.prediction_label,
        "prediction_dir": str(args.prediction_dir) if args.prediction_dir else None,
        "resize_predictions": bool(args.resize_predictions),
        "regime": args.regime,
        "num_images": len(rows),
        "bin_unit_m": args.bin_unit_m,
        "far_plane_m": args.far_plane,
        "total_valid_pixels": total_valid,
        "beyond_far_fraction_micro": float(total_beyond / max(total_valid, 1)),
        "macro_frame_metrics": {
            key: mean(rows, key)
            for key in (
                "intensity_ssim",
                "intensity_lpips",
                "depth_l1",
                "depth_l1_within_far_m",
                "gt_depth_median_m",
                "pred_depth_median_m",
                "pred_depth_le_1m_fraction",
                "dominant_recall_at_3bin_within_far",
                "dominant_recall_at_5bin_within_far",
                "dominant_recall_at_10bin_within_far",
                "fixed_range_waveform_psnr",
                "zero_waveform_psnr",
                "waveform_psnr_gain_over_zero_db",
                "waveform_optimal_global_gain",
                "waveform_gain_aligned_psnr",
                "waveform_gain_aligned_psnr_gain_over_zero_db",
                "waveform_cosine_similarity",
                "waveform_total_variation_distance",
                "waveform_wasserstein_bins",
                "raw_hist_energy_pred_over_gt",
                "peak_intensity_sum_pred_over_gt",
                "top2_gt_peaks_per_pixel",
                "top2_pred_peaks_per_pixel",
                "top2_peak_set_precision_at3bin",
                "top2_peak_set_recall_at3bin",
                "top2_peak_set_f1_at3bin",
                "top2_false_peaks_per_pixel_at3bin",
                "top2_peak_set_precision_at5bin",
                "top2_peak_set_recall_at5bin",
                "top2_peak_set_f1_at5bin",
                "top2_false_peaks_per_pixel_at5bin",
            )
        },
    }

    summary["macro_frame_metrics"]["waveform_wasserstein_m"] = (
        summary["macro_frame_metrics"]["waveform_wasserstein_bins"] * args.bin_unit_m
    )

    output_dir = args.output_dir or args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in args.prediction_label
    )
    output_stem = f"{args.prefix}_{safe_label}_common_audit"
    csv_path = output_dir / f"{output_stem}_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / f"{output_stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
