#!/usr/bin/env python3
"""Evaluate front-view intensity reconstruction for the three transient baselines.

The measured transient is shifted exactly as in the training loader, normalized
by the maximum over the scene's training split, reduced with a temporal maximum,
and mapped to display space with gamma 2.2.  All methods use the same GT and
valid-pixel mask.  Results are reported separately for scenes 001--035 and
036--054.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity


HOME = Path("/home/lurui")
NERF_CODE = HOME / "transientnerf_new/transientnerf"
sys.path.insert(0, str(NERF_CODE))

from loaders.loader_captured_ours import (  # noqa: E402
    _apply_shift,
    _load_measurement_histogram,
    _load_valid_mask_from_offset,
)


PREP = HOME / "transientnerf/prepared_spadis"
NERF_OLD = NERF_CODE / "results_spadis_offsetcorrected50k"
NERF_NEW = NERF_CODE / "results_spadis_multipeak50k"
NERF_053 = NERF_CODE / "results_spadis_scene053_split25_gt27_50k"
FLYING = HOME / "angelo_flying1/FlyingWithPhotons_min/results"
ANGELO = HOME / "transientangelo_min"

CALIBRATION_EXPONENTS = (
    0.35,
    0.45,
    0.55,
    0.65,
    0.75,
    0.85,
    1.0,
    1.15,
    1.35,
    1.6,
    1.9,
    2.3,
    2.8,
    3.4,
)


def read_frames(scene: int, split: str) -> list[dict]:
    path = PREP / f"scene_{scene:03d}/poses/transforms_{split}.json"
    return json.loads(path.read_text())["frames"]


def intrinsics_path(scene: int) -> Path:
    name = "intrinsics_opencv_offsetminus_global2.npy" if scene <= 49 else "intrinsics_opencv.npy"
    return PREP / f"scene_{scene:03d}/{name}"


def prediction_dir(method: str, scene: int, expected: int) -> Path:
    sid = f"{scene:03d}"
    if method == "TransientNeRF":
        if scene == 53:
            path = NERF_053 / f"spadis_scene_{sid}_new_multipeak50k"
        elif scene <= 49:
            path = NERF_OLD / f"spadis_scene_{sid}_offsetcorrected50k"
        else:
            path = NERF_NEW / f"spadis_scene_{sid}_new_multipeak50k"
        return path

    if method == "TransientAngelo":
        def is_complete(path: Path) -> bool:
            return len(list(path.glob("test_*_conv.pt"))) >= expected

        def has_signal(path: Path) -> bool:
            metric_files = sorted(path.glob("it50000-val-view*_metrics.npz"))
            for metric_file in metric_files[: min(3, len(metric_files))]:
                with np.load(metric_file) as obj:
                    key = "intensity_metric_pred" if "intensity_metric_pred" in obj else "intensity_pred"
                    if float(np.nanmax(np.asarray(obj[key], dtype=np.float32))) > 0.0:
                        return True
            conv_files = sorted(path.glob("test_*_conv.pt"))
            for conv_file in conv_files[: min(3, len(conv_files))]:
                x = torch.load(conv_file, map_location="cpu", weights_only=True)
                if x.is_sparse:
                    x = x.to_dense()
                if float(x.float().abs().max()) > 0.0:
                    return True
            return False

        candidates: list[Path]
        if scene == 53:
            candidates = [
                ANGELO / "front_test_exports_split25_gt27/scene_053",
                ANGELO / "front_test_exports_final/scene_053",
            ]
        elif scene <= 35:
            candidates = [
                ANGELO / f"occlusion_exports_offsetcorrected_original50k/scene_{sid}/test",
                ANGELO / f"occlusion_exports/scene_{sid}",
                ANGELO / f"fullres4096_exports/scene_{sid}",
            ]
        elif scene == 50:
            candidates = [ANGELO / "occlusion_exports_original50k/scene_050/front_test"]
        elif scene == 36:
            candidates = [
                ANGELO / "front_test_exports_rerun/scene_036",
                ANGELO / "front_test_exports_final/scene_036",
            ]
        else:
            candidates = [ANGELO / f"front_test_exports_final/scene_{sid}"]

        complete = [p for p in candidates if is_complete(p)]
        for path in complete:
            if has_signal(path):
                return path
        if complete:
            return complete[0]
        raise FileNotFoundError(f"No complete TransientAngelo result for scene {sid}")

    # Select the newest complete 50k Flying run.  Prefer offset-corrected runs
    # for scenes 001--049 and the corrected split for scene053.
    candidates = list(FLYING.glob(f"spadis_scene{sid}*full50k*"))
    if scene == 53:
        preferred = [p for p in candidates if "split25_gt27" in p.name]
    elif scene <= 49:
        preferred = [p for p in candidates if "offsetcorrected" in p.name]
    else:
        preferred = [p for p in candidates if "offsetcorrected" not in p.name]
    candidates = preferred or candidates
    complete = [
        p for p in candidates
        if len(list(p.glob("test_*_conv.pt"))) >= expected
        and (p / "radiance_field_50000.pth").exists()
    ]
    if not complete:
        raise FileNotFoundError(f"No complete Flying result for scene {sid}")
    return max(complete, key=lambda p: p.stat().st_mtime)


def load_raw(frame: dict, shift: np.ndarray) -> torch.Tensor:
    path = Path(frame.get("file_path", frame.get("filepath")))
    hist = _load_measurement_histogram(str(path), (192, 256)).float().clamp_min_(0)
    return _apply_shift(hist, shift=shift, bin_width_s=7.5e-10)


def cache_token(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def compute_train_max(scene: int) -> float:
    info = np.load(intrinsics_path(scene), allow_pickle=True).item()
    shift = np.asarray(info["shift"], dtype=np.float32)
    train_max = 0.0
    for frame in read_frames(scene, "train"):
        train_max = max(train_max, float(load_raw(frame, shift).max()))
    return max(train_max, 1e-8)


def scene_train_max(scene: int, cache_dir: Path) -> float:
    cache = cache_dir / f"scene_{scene:03d}_train_max.npy"
    if cache.exists():
        return float(np.load(cache))

    # Newer GT caches include train_max.  Older caches can still be reused for
    # intensity/mask, and this sidecar avoids rebuilding them just for Flying.
    for gt_cache in sorted(cache_dir.glob(f"scene_{scene:03d}_peak*.npz")):
        with np.load(gt_cache) as obj:
            if "train_max" in obj:
                train_max = float(np.asarray(obj["train_max"]).reshape(-1)[0])
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, np.asarray(train_max, dtype=np.float32))
                return train_max

    train_max = compute_train_max(scene)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, np.asarray(train_max, dtype=np.float32))
    return train_max


def build_gt(
    scene: int,
    cache_dir: Path,
    peak_min: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    cache = cache_dir / f"scene_{scene:03d}_peak{cache_token(peak_min)}.npz"
    if cache.exists():
        obj = np.load(cache)
        return list(obj["intensity"]), list(obj["mask"].astype(bool))

    info = np.load(intrinsics_path(scene), allow_pickle=True).item()
    shift = np.asarray(info["shift"], dtype=np.float32)
    train_max = scene_train_max(scene, cache_dir)

    offset = PREP / f"scene_{scene:03d}/offset.txt"
    valid = _load_valid_mask_from_offset(
        str(offset), source_hw=(192, 256), target_hw=(192, 256), invalid_gt=10.0
    ).numpy().astype(bool)

    intensities, masks = [], []
    for frame in read_frames(scene, "test"):
        hist = load_raw(frame, shift).numpy()
        peak = hist.max(axis=-1)
        intensity = np.clip(peak / train_max, 0.0, 1.0)
        mask = valid & (peak >= peak_min) & np.isfinite(intensity)
        intensities.append(intensity.astype(np.float32))
        masks.append(mask)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        intensity=np.stack(intensities),
        mask=np.stack(masks),
        train_max=np.asarray(train_max, dtype=np.float32),
    )
    return intensities, masks


def flying_output_params(path: Path) -> tuple[float, float]:
    params = path / "params.txt"
    if not params.exists():
        return 1.0, 1.0
    text = params.read_text()

    def read_float(name: str, default: float) -> float:
        match = re.search(rf"^{name}\s*=\s*([0-9.eE+-]+)", text, flags=re.MULTILINE)
        return float(match.group(1)) if match else default

    return read_float("dataset_scale", 1.0), read_float("gamma", 1.0)


def predicted_intensity(
    path: Path,
    shape: tuple[int, int],
    clip_upper: bool = True,
    scene_train_max_value: float | None = None,
    linearize_flying_gamma: bool = False,
    flying_linear_source: str = "auto",
) -> np.ndarray:
    # Angelo's evaluator stores the exact pre-gamma intensity in a compact NPZ;
    # use it instead of rereading a ~100--400 MB transient tensor.
    if "transientangelo_min" in str(path):
        view = int(path.stem.split("_")[1])
        compact = path.parent / f"it50000-val-view{view}_metrics.npz"
        if compact.exists():
            with np.load(compact) as obj:
                # intensity_pred is the temporal integral used for visualization;
                # intensity_metric_pred is the temporal peak used by the metric.
                key = "intensity_metric_pred" if "intensity_metric_pred" in obj else "intensity_pred"
                x_np = np.asarray(obj[key], dtype=np.float32)
            if x_np.shape != shape:
                x = torch.from_numpy(x_np)
                x = F.interpolate(x[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
                x_np = x.numpy()
            x_np = np.maximum(x_np, 0.0)
            return np.clip(x_np, 0.0, 1.0) if clip_upper else x_np

    if "FlyingWithPhotons_min" in str(path) and flying_linear_source in {"auto", "linear_peak"}:
        linear_peak = path.with_name(path.name.replace("_conv.pt", "_intensity_linear.pt"))
        if linear_peak.exists():
            x = torch.load(linear_peak, map_location="cpu", weights_only=True)
            if x.is_sparse:
                x = x.to_dense()
            x = x.float()
            if x.ndim == 3 and x.shape[-1] == 1:
                x = x[..., 0]
            if x.ndim != 2:
                raise ValueError(f"Unexpected linear peak shape {tuple(x.shape)}: {linear_peak}")
            if tuple(x.shape) != shape:
                x = F.interpolate(x[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
            x_np = np.maximum(x.numpy(), 0.0)
            return np.clip(x_np, 0.0, 1.0) if clip_upper else x_np
        if flying_linear_source == "linear_peak":
            raise FileNotFoundError(linear_peak)

    x = torch.load(path, map_location="cpu", weights_only=True)
    if x.is_sparse:
        x = x.to_dense()
    x = x.float()
    if x.ndim == 4:
        x = x[..., 0]
    if x.ndim != 3:
        raise ValueError(f"Unexpected tensor shape {tuple(x.shape)}: {path}")
    if (
        linearize_flying_gamma
        and "FlyingWithPhotons_min" in str(path)
        and scene_train_max_value is not None
    ):
        dataset_scale, gamma = flying_output_params(path.parent)
        x = x.clamp_min(0.0).pow(gamma) * (dataset_scale / max(scene_train_max_value, 1e-8))
    x = x.amax(dim=-1)
    if tuple(x.shape) != shape:
        x = F.interpolate(x[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
    x_np = np.maximum(x.numpy(), 0.0)
    return np.clip(x_np, 0.0, 1.0) if clip_upper else x_np


def scene_scale(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    percentile: float | None = None,
) -> float:
    vmax = 0.0
    for image, mask in zip(images, masks):
        if mask.any():
            values = image[mask]
            if percentile is None:
                value = float(np.nanmax(values))
            else:
                value = float(np.nanpercentile(values, percentile))
            vmax = max(vmax, value)
    return max(vmax, 1e-8)


def _fit_calibration_one(
    gt_images: list[np.ndarray],
    pred_images: list[np.ndarray],
    masks: list[np.ndarray],
    mode: str,
) -> tuple[float, float, float]:
    use_power = "power" in mode
    use_affine = "affine" in mode
    exponents = CALIBRATION_EXPONENTS if use_power else (1.0,)
    best: tuple[float, float, float, float] | None = None

    for exponent in exponents:
        xs, ys = [], []
        for gt, pred, mask in zip(gt_images, pred_images, masks):
            if mask.any():
                xs.append(np.clip(pred[mask], 0.0, None).astype(np.float64) ** exponent)
                ys.append(np.clip(gt[mask], 0.0, 1.0).astype(np.float64))
        if not xs:
            return 1.0, 1.0, 0.0
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        if use_affine:
            design = np.stack([x, np.ones_like(x)], axis=1)
            scale, bias = np.linalg.lstsq(design, y, rcond=None)[0]
            scale = max(float(scale), 0.0)
            bias = float(bias)
        else:
            denom = float(np.dot(x, x))
            scale = float(np.dot(x, y) / denom) if denom > 1e-12 else 1.0
            scale = max(scale, 0.0)
            bias = 0.0

        losses = []
        for gt, pred, mask in zip(gt_images, pred_images, masks):
            if mask.any():
                calibrated = np.clip(
                    scale * (np.clip(pred, 0.0, None) ** exponent) + bias,
                    0.0,
                    1.0,
                )
                diff = (
                    np.clip(gt[mask], 0.0, 1.0) ** (1.0 / 2.2)
                    - calibrated[mask] ** (1.0 / 2.2)
                )
                losses.append(float(np.mean(diff * diff)))
        loss = float(np.mean(losses)) if losses else float("inf")
        if best is None or loss < best[0]:
            best = (loss, float(exponent), scale, bias)

    assert best is not None
    _, exponent, scale, bias = best
    return exponent, scale, bias


def fit_flying_calibration(
    gt_images: list[np.ndarray],
    pred_images: list[np.ndarray],
    masks: list[np.ndarray],
    mode: str,
) -> tuple[float, float, float] | list[tuple[float, float, float]] | None:
    if mode == "none":
        return None
    if mode.startswith("image_"):
        inner = mode.removeprefix("image_")
        return [
            _fit_calibration_one([gt], [pred], [mask], inner)
            for gt, pred, mask in zip(gt_images, pred_images, masks)
        ]
    inner = mode.removeprefix("scene_")
    return _fit_calibration_one(gt_images, pred_images, masks, inner)


def apply_calibration(
    image: np.ndarray,
    params: tuple[float, float, float] | None,
) -> np.ndarray:
    if params is None:
        return image
    exponent, scale, bias = params
    return np.clip(
        scale * (np.clip(image, 0.0, None) ** exponent) + bias,
        0.0,
        1.0,
    ).astype(np.float32)


def gamma_image(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    y = np.clip(x, 0.0, 1.0) ** (1.0 / 2.2)
    return np.where(mask, y, 0.0).astype(np.float32)


def resize_image(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if image.shape == shape:
        return image
    x = torch.from_numpy(image.astype(np.float32))
    return F.interpolate(x[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0].numpy()


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask
    x = torch.from_numpy(mask.astype(np.float32))
    return F.interpolate(x[None, None], size=shape, mode="nearest")[0, 0].numpy() > 0.5


def resize_eval_triplet(
    gt: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    shape: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if shape is None:
        return gt, pred, mask
    return resize_image(gt, shape), resize_image(pred, shape), resize_mask(mask, shape)


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (a - b) if mask is None else (a[mask] - b[mask])
    if d.size == 0:
        return float("nan")
    return float(-10.0 * math.log10(float(np.mean(d * d)) + 1e-12))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values) -> float:
    a = np.asarray(list(values), dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--gt-cache-dir",
        type=Path,
        default=None,
        help="Optional existing GT cache directory. Defaults to OUTPUT/gt_cache.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scene-start", type=int, default=1)
    parser.add_argument("--scene-end", type=int, default=54)
    parser.add_argument(
        "--methods",
        default="TransientNeRF,Flying with Photons,TransientAngelo",
        help="Comma-separated method labels to evaluate.",
    )
    parser.add_argument(
        "--mask-peak-min",
        type=float,
        default=27.0,
        help="Raw GT peak threshold used for the intensity metric mask.",
    )
    parser.add_argument(
        "--eval-height",
        type=int,
        default=0,
        help="Optional metric-space height; 0 keeps the native prediction resolution.",
    )
    parser.add_argument(
        "--eval-width",
        type=int,
        default=0,
        help="Optional metric-space width; 0 keeps the native prediction resolution.",
    )
    parser.add_argument(
        "--normalization",
        choices=["strict", "scene", "scene_percentile"],
        default="strict",
        help=(
            "strict uses the fixed training-set normalization; scene rescales "
            "GT and each method's predictions independently by the scene max; "
            "scene_percentile uses a robust scene percentile instead."
        ),
    )
    parser.add_argument(
        "--scene-percentile",
        type=float,
        default=99.5,
        help="Percentile used by --normalization scene_percentile.",
    )
    parser.add_argument(
        "--linearize-flying-gamma",
        action="store_true",
        help=(
            "Interpret Flying with Photons tensors as gamma-space transient bins "
            "and convert them back to the train-max-normalized linear scale."
        ),
    )
    parser.add_argument(
        "--flying-linear-source",
        choices=["auto", "gamma", "linear_peak"],
        default="gamma",
        help=(
            "auto uses Flying test_INDEX_intensity_linear.pt when present; "
            "gamma always uses test_INDEX_conv.pt; linear_peak requires the "
            "precomputed train-max-normalized peak file."
        ),
    )
    parser.add_argument(
        "--flying-calibration",
        choices=[
            "none",
            "scene_scale",
            "scene_affine",
            "scene_power_scale",
            "scene_power_affine",
            "image_scale",
            "image_affine",
            "image_power_scale",
            "image_power_affine",
        ],
        default="none",
        help=(
            "Evaluation-only Flying calibration. scene_power_scale applies "
            "pred' = a * pred**p with one fitted pair per scene."
        ),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.gt_cache_dir if args.gt_cache_dir is not None else args.output / "gt_cache"
    eval_shape = None
    if args.eval_height or args.eval_width:
        if args.eval_height <= 0 or args.eval_width <= 0:
            raise ValueError("--eval-height and --eval-width must be provided together")
        eval_shape = (args.eval_height, args.eval_width)

    device = torch.device(args.device)
    lpips_model = lpips.LPIPS(net="vgg").eval().to(device)
    valid_methods = ["TransientNeRF", "Flying with Photons", "TransientAngelo"]
    methods = [part.strip() for part in args.methods.split(",") if part.strip()]
    unknown_methods = sorted(set(methods) - set(valid_methods))
    if unknown_methods:
        raise ValueError(f"Unknown methods: {unknown_methods}")
    per_image = []

    scenes = list(range(args.scene_start, args.scene_end + 1))
    for scene in scenes:
        gt_list, masks = build_gt(scene, cache_dir, args.mask_peak_min)
        train_max = scene_train_max(scene, cache_dir) if args.linearize_flying_gamma else None
        expected = len(gt_list)
        dirs = {m: prediction_dir(m, scene, expected) for m in methods}
        print(f"scene {scene:03d}: {expected} views", flush=True)
        pred_lists = {}
        if args.normalization in {"scene", "scene_percentile"}:
            percentile = args.scene_percentile if args.normalization == "scene_percentile" else None
            gt_scale = scene_scale(gt_list, masks, percentile)
            pred_scales = {}
            for method in methods:
                pred_list = []
                for view, gt in enumerate(gt_list):
                    pred_path = dirs[method] / f"test_{view}_conv.pt"
                    if not pred_path.exists():
                        raise FileNotFoundError(pred_path)
                    pred_list.append(
                        predicted_intensity(
                            pred_path,
                            gt.shape,
                            clip_upper=False,
                            scene_train_max_value=train_max,
                            linearize_flying_gamma=args.linearize_flying_gamma,
                            flying_linear_source=args.flying_linear_source,
                        )
                    )
                pred_lists[method] = pred_list
                pred_scales[method] = scene_scale(pred_list, masks, percentile)

        flying_calibration = None
        flying_calibration_preds = None
        if args.flying_calibration != "none" and "Flying with Photons" in methods:
            if args.normalization in {"scene", "scene_percentile"}:
                flying_calibration_gt = [
                    np.clip(gt / gt_scale, 0.0, 1.0) for gt in gt_list
                ]
                flying_calibration_preds = [
                    np.clip(pred / pred_scales["Flying with Photons"], 0.0, 1.0)
                    for pred in pred_lists["Flying with Photons"]
                ]
            else:
                flying_calibration_gt = gt_list
                flying_calibration_preds = []
                for view, gt in enumerate(gt_list):
                    pred_path = dirs["Flying with Photons"] / f"test_{view}_conv.pt"
                    if not pred_path.exists():
                        raise FileNotFoundError(pred_path)
                    flying_calibration_preds.append(
                        predicted_intensity(
                            pred_path,
                            gt.shape,
                            scene_train_max_value=train_max,
                            linearize_flying_gamma=args.linearize_flying_gamma,
                            flying_linear_source=args.flying_linear_source,
                        )
                    )
            flying_calibration = fit_flying_calibration(
                flying_calibration_gt,
                flying_calibration_preds,
                masks,
                args.flying_calibration,
            )
            if isinstance(flying_calibration, list):
                preview = "per-image"
            elif flying_calibration is None:
                preview = "none"
            else:
                preview = (
                    f"p={flying_calibration[0]:.4g}, "
                    f"a={flying_calibration[1]:.4g}, "
                    f"b={flying_calibration[2]:.4g}"
                )
            print(f"scene {scene:03d}: Flying calibration {preview}", flush=True)
        for view, (gt, mask) in enumerate(zip(gt_list, masks)):
            if args.normalization in {"scene", "scene_percentile"}:
                gt_for_eval = np.clip(gt / gt_scale, 0.0, 1.0)
            else:
                gt_for_eval = gt
            for method in methods:
                pred_path = dirs[method] / f"test_{view}_conv.pt"
                if not pred_path.exists():
                    raise FileNotFoundError(pred_path)
                if args.normalization in {"scene", "scene_percentile"}:
                    pred = np.clip(pred_lists[method][view] / pred_scales[method], 0.0, 1.0)
                elif method == "Flying with Photons" and flying_calibration_preds is not None:
                    pred = flying_calibration_preds[view]
                else:
                    pred = predicted_intensity(
                        pred_path,
                        gt.shape,
                        scene_train_max_value=train_max,
                        linearize_flying_gamma=args.linearize_flying_gamma,
                        flying_linear_source=args.flying_linear_source,
                    )
                calibration_params = None
                if method == "Flying with Photons" and flying_calibration is not None:
                    calibration_params = (
                        flying_calibration[view]
                        if isinstance(flying_calibration, list)
                        else flying_calibration
                    )
                    pred = apply_calibration(pred, calibration_params)
                gt_metric, pred_metric, mask_metric = resize_eval_triplet(
                    gt_for_eval, pred, mask, eval_shape
                )
                gt_eval = gamma_image(gt_metric, mask_metric)
                pred_eval = gamma_image(pred_metric, mask_metric)
                gt_lp = torch.from_numpy(np.repeat(gt_eval[None, None], 3, axis=1)).to(device)
                gt_lp = gt_lp * 2.0 - 1.0
                pred_lp = torch.from_numpy(np.repeat(pred_eval[None, None], 3, axis=1)).to(device)
                pred_lp = pred_lp * 2.0 - 1.0
                with torch.no_grad():
                    lp = float(lpips_model(gt_lp, pred_lp).item())
                per_image.append({
                    "scene": scene,
                    "group": "001-035" if scene <= 35 else "036-054",
                    "view": view,
                    "method": method,
                    "valid_pixels": int(mask_metric.sum()),
                    "valid_fraction": float(mask_metric.mean()),
                    "psnr_canvas": psnr(gt_eval, pred_eval),
                    "psnr_valid": psnr(gt_eval, pred_eval, mask_metric),
                    "ssim": float(structural_similarity(gt_eval, pred_eval, data_range=1.0)),
                    "lpips": lp,
                    "prediction_dir": str(dirs[method]),
                    "flying_calibration": args.flying_calibration if method == "Flying with Photons" else "",
                    "calibration_exponent": "" if calibration_params is None else calibration_params[0],
                    "calibration_scale": "" if calibration_params is None else calibration_params[1],
                    "calibration_bias": "" if calibration_params is None else calibration_params[2],
                })
        write_csv(args.output / "per_image.csv", per_image)

    per_scene = []
    for scene in scenes:
        for method in methods:
            rr = [r for r in per_image if r["scene"] == scene and r["method"] == method]
            per_scene.append({
                "scene": scene,
                "group": "001-035" if scene <= 35 else "036-054",
                "method": method,
                "num_views": len(rr),
                "psnr_canvas": finite_mean(r["psnr_canvas"] for r in rr),
                "psnr_valid": finite_mean(r["psnr_valid"] for r in rr),
                "ssim": finite_mean(r["ssim"] for r in rr),
                "lpips": finite_mean(r["lpips"] for r in rr),
            })
    write_csv(args.output / "per_scene.csv", per_scene)

    groups = []
    present_groups = sorted({r["group"] for r in per_scene})
    for group in present_groups:
        for method in methods:
            scene_rows = [r for r in per_scene if r["group"] == group and r["method"] == method]
            image_rows = [r for r in per_image if r["group"] == group and r["method"] == method]
            groups.append({
                "group": group,
                "method": method,
                "num_scenes": len(scene_rows),
                "num_images": len(image_rows),
                "psnr_canvas_macro_scene": finite_mean(r["psnr_canvas"] for r in scene_rows),
                "psnr_valid_macro_scene": finite_mean(r["psnr_valid"] for r in scene_rows),
                "ssim_macro_scene": finite_mean(r["ssim"] for r in scene_rows),
                "lpips_macro_scene": finite_mean(r["lpips"] for r in scene_rows),
                "psnr_canvas_macro_image": finite_mean(r["psnr_canvas"] for r in image_rows),
                "psnr_valid_macro_image": finite_mean(r["psnr_valid"] for r in image_rows),
                "ssim_macro_image": finite_mean(r["ssim"] for r in image_rows),
                "lpips_macro_image": finite_mean(r["lpips"] for r in image_rows),
            })
    write_csv(args.output / "group_summary.csv", groups)
    (args.output / "group_summary.json").write_text(json.dumps(groups, indent=2))
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    main()
