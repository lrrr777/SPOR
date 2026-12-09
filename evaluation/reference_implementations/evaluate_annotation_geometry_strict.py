#!/usr/bin/env python3
"""Evaluate strict annotation-derived rear point-cloud geometry metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from complete_annotated_table_metrics import PHYSICAL_BIN_UNIT_M, load_prediction
from evaluate_annotation_derived_pointcloud import camera_to_world
from evaluate_gt_pointcloud import nn_distances
from evaluate_transient_rear_layer_coverage import top2_bins
from run_annotated_gt_scenes_batch import parse_scenes, prediction_dir


ROOT = Path("/home/lurui")
PREPARED_ROOT = ROOT / "transientnerf/prepared_spadis"
ANNOTATION_ROOT = ROOT / "output"
REFERENCE_DEPTH_ROOT_001_035 = (
    ROOT / "occlusion_eval/results_offsetcorrected_final/depth_lann_scene001_035"
)
REFERENCE_DEPTH_ROOT_036_054 = (
    ROOT / "occlusion_eval/results_offsetcorrected_final/depth_lann_scene036_054"
)
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "occlusion_eval/results_offsetcorrected_final/"
    "annotation_point_metrics_protocol_scene001_035"
)
VOXEL_SIZE_M = 0.05
METHODS = ("nerf", "flying", "angelo")
DISPLAY_NAMES = {
    "nerf": "TransientNeRF",
    "flying": "Flying with Photons",
    "angelo": "TransientAngelo",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reference_depth_root(scene: int) -> Path:
    return (
        REFERENCE_DEPTH_ROOT_001_035
        if 1 <= scene <= 35
        else REFERENCE_DEPTH_ROOT_036_054
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def prefix_metrics(prefix: str, metrics: dict) -> dict:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def complete_empty_scores(metrics: dict, value: float) -> dict:
    result = dict(metrics)
    for label in ("0p1m", "0p2m", "0p5m"):
        result[f"precision_{label}"] = value
        result[f"recall_{label}"] = value
        result[f"fscore_{label}"] = value
    return result


def voxel_centroid(points: np.ndarray, voxel_size: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return points.reshape(0, 3)
    voxel_index = np.floor(points / voxel_size).astype(np.int64)
    unique_index, inverse = np.unique(voxel_index, axis=0, return_inverse=True)
    centroids = np.zeros((len(unique_index), 3), dtype=np.float64)
    np.add.at(centroids, inverse, points.astype(np.float64))
    counts = np.bincount(inverse, minlength=len(unique_index))
    return (centroids / counts[:, None]).astype(np.float32)


def annotation_point_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    pred_to_target = nn_distances(pred, target)
    target_to_pred = nn_distances(target, pred)
    if pred.size and target.size:
        accuracy = float(np.mean(pred_to_target))
        completeness = float(np.mean(target_to_pred))
        cd_l1 = 0.5 * (accuracy + completeness)
    else:
        accuracy = float("nan")
        completeness = float("nan")
        cd_l1 = float("nan")
    result = {
        "accuracy_m": accuracy,
        "completeness_m": completeness,
        "cd_l1_m": cd_l1,
    }
    for threshold, label in ((0.1, "0p1m"), (0.2, "0p2m"), (0.5, "0p5m")):
        precision = float(np.mean(pred_to_target <= threshold)) if pred.size else 0.0
        recall = float(np.mean(target_to_pred <= threshold)) if target.size else 0.0
        fscore = (
            0.0
            if precision + recall <= 1e-12
            else 2.0 * precision * recall / (precision + recall)
        )
        result[f"precision_{label}"] = precision
        result[f"recall_{label}"] = recall
        result[f"fscore_{label}"] = fscore
    return result


def load_intrinsics(scene: int) -> tuple[np.ndarray, np.ndarray, Path]:
    prepared = PREPARED_ROOT / f"scene_{scene:03d}"
    name = (
        "intrinsics_opencv_offsetminus_global2.npy"
        if scene <= 49
        else "intrinsics_opencv.npy"
    )
    path = prepared / name
    intrinsics = np.load(path, allow_pickle=True).item()
    rays = np.asarray(intrinsics["rays"], dtype=np.float32)
    shift = np.asarray(intrinsics["shift"], dtype=np.float32).squeeze()
    if rays.shape[:2] == (256, 192):
        rays = rays.transpose(1, 0, 2)
    if shift.shape == (256, 192):
        shift = shift.T
    if rays.shape[:2] != shift.shape:
        raise ValueError(f"Ray/shift shape mismatch in {path}: {rays.shape}, {shift.shape}")
    ray_unit = rays / np.maximum(
        np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9
    )
    return ray_unit, shift, path


def select_strict_rear_depth(
    histogram: np.ndarray,
    flat_pixels: np.ndarray,
    semantic: np.ndarray,
    layer: np.ndarray,
    shift: np.ndarray,
    relative_height: float,
    smooth_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    bins, peak_valid = top2_bins(
        histogram.reshape(-1, histogram.shape[-1])[flat_pixels],
        relative_height=relative_height,
        sigma=smooth_sigma,
    )
    predicted_range = bins.astype(np.float32) * PHYSICAL_BIN_UNIT_M
    raw_bins = np.rint(
        (predicted_range - shift.reshape(-1)[flat_pixels, None])
        / PHYSICAL_BIN_UNIT_M
    ).astype(np.int32)
    in_range = (raw_bins >= 0) & (raw_bins < semantic.shape[1])
    clipped = np.clip(raw_bins, 0, semantic.shape[1] - 1)
    labels = semantic[flat_pixels[:, None], clipped]
    valid_prediction = (
        peak_valid
        & np.isfinite(predicted_range)
        & (predicted_range > 0)
        & in_range
    )
    rear = (
        valid_prediction
        & (
            labels.astype(np.int32)
            == layer.reshape(-1)[flat_pixels, None].astype(np.int32) + 1
        )
    )
    rear_depth = np.where(rear, predicted_range, np.inf).min(axis=1)
    covered = np.isfinite(rear_depth) & (rear_depth > 0)
    return rear_depth, covered


def validate_depth_row(row: dict, reference: dict[str, str]) -> None:
    integer_fields = (
        ("annotation_valid_pixels", "annotation_valid_pixels"),
        ("common_pixels", "common_pixels"),
    )
    for actual_key, reference_key in integer_fields:
        if int(row[actual_key]) != int(reference[reference_key]):
            raise RuntimeError(
                f"Strict-depth count mismatch for {row['scene']} {row['method']} "
                f"test={row['test_index']}: {actual_key}={row[actual_key]} vs "
                f"{reference[reference_key]}"
            )
    for actual_key, reference_key in (
        ("coverage", "coverage"),
        ("depth_lann_m", "depth_lann_m"),
    ):
        actual = float(row[actual_key])
        expected = float(reference[reference_key])
        if not (
            (not np.isfinite(actual) and not np.isfinite(expected))
            or np.isclose(actual, expected, atol=2e-6, rtol=0.0)
        ):
            raise RuntimeError(
                f"Strict-depth mismatch for {row['scene']} {row['method']} "
                f"test={row['test_index']}: {actual_key}={actual} vs {expected}"
            )


def evaluate_scene(
    scene: int,
    method: str,
    relative_height: float,
    smooth_sigma: float,
) -> tuple[list[dict], dict]:
    scene_name = f"scene_{scene:03d}"
    prepared = PREPARED_ROOT / scene_name
    frames = json.loads(
        (prepared / "poses/transforms_test.json").read_text(encoding="utf-8")
    )["frames"]
    ray_unit, shift, intrinsics_path = load_intrinsics(scene)
    height, width = shift.shape
    annotation_dir = ANNOTATION_ROOT / scene_name
    pred_dir = prediction_dir(method, scene)
    reference_path = (
        reference_depth_root(scene) / scene_name / method / "per_frame_metrics.csv"
    )
    references = {
        int(row["test_index"]): row for row in read_csv(reference_path)
    }

    rows = []
    skipped = []
    for index, frame in enumerate(frames):
        basename = Path(frame["file_path"]).stem
        annotation_path = annotation_dir / f"{basename}_recon_gt.npz"
        semantic_path = annotation_dir / f"{basename}_semantic.npy"
        prediction_path = pred_dir / f"test_{index}_conv.pt"
        missing = [
            str(path)
            for path in (annotation_path, semantic_path, prediction_path)
            if not path.is_file()
        ]
        if missing:
            skipped.append({"test_index": index, "frame": basename, "missing": missing})
            continue

        with np.load(annotation_path, allow_pickle=False) as annotation:
            manual_mask = np.asarray(annotation["occluded_mask"]) > 0
            raw_target_bin = np.asarray(annotation["occluded_bin"], dtype=np.float32)
            layer = np.asarray(annotation["occluded_layer"], dtype=np.int16)
        semantic = np.load(semantic_path, mmap_mode="r")
        if semantic.shape == (height, width, 672):
            semantic = semantic.reshape(height * width, 672)
        elif semantic.shape != (height * width, 672):
            raise ValueError(f"Unexpected semantic shape {semantic.shape}: {semantic_path}")

        target_depth = (raw_target_bin * PHYSICAL_BIN_UNIT_M + shift).astype(np.float32)
        target_mask = (
            manual_mask
            & np.isfinite(raw_target_bin)
            & (raw_target_bin >= 0)
            & (raw_target_bin < semantic.shape[1])
            & np.isfinite(shift)
            & np.isfinite(target_depth)
            & (target_depth > 0)
            & np.all(np.isfinite(ray_unit), axis=-1)
        )
        flat_pixels = np.flatnonzero(target_mask.reshape(-1))
        if not len(flat_pixels):
            skipped.append(
                {"test_index": index, "frame": basename, "reason": "no valid annotation depth"}
            )
            continue

        histogram = load_prediction(prediction_path, method)
        rear_depth, covered = select_strict_rear_depth(
            histogram,
            flat_pixels,
            semantic,
            layer,
            shift,
            relative_height,
            smooth_sigma,
        )
        target_flat = target_depth.reshape(-1)[flat_pixels]
        common_error = np.abs(rear_depth[covered] - target_flat[covered])
        rays_flat = ray_unit.reshape(-1, 3)[flat_pixels]
        c2w = np.asarray(frame["transform_matrix"], dtype=np.float32)

        pred_camera = rays_flat[covered] * rear_depth[covered, None]
        target_camera = rays_flat * target_flat[:, None]
        pred_world = voxel_centroid(camera_to_world(pred_camera, c2w), VOXEL_SIZE_M)
        target_world = voxel_centroid(
            camera_to_world(target_camera, c2w), VOXEL_SIZE_M
        )
        ann_geometry = annotation_point_metrics(pred_world, target_world)

        row = {
            "scene": scene_name,
            "method": method,
            "test_index": index,
            "frame": basename,
            "annotation_valid_pixels": int(len(flat_pixels)),
            "common_pixels": int(covered.sum()),
            "coverage": float(covered.mean()),
            "depth_lann_m": (
                float(common_error.mean()) if covered.any() else float("nan")
            ),
            "depth_abs_error_sum_m": float(common_error.sum()),
            "pred_points_before_voxel": int(covered.sum()),
            "target_points_before_voxel": int(len(flat_pixels)),
            "pred_points_after_voxel": int(len(pred_world)),
            "target_points_after_voxel": int(len(target_world)),
            **prefix_metrics("ann", ann_geometry),
        }
        if index not in references:
            raise RuntimeError(
                f"No strict Depth L1 reference for {scene_name} {method} test={index}"
            )
        validate_depth_row(row, references[index])
        rows.append(row)
        print(
            f"{scene_name} {method} test={index:02d} "
            f"common={row['common_pixels']}/{row['annotation_valid_pixels']} "
            f"CD={row['ann_cd_l1_m']:.4f} "
            f"F={row['ann_fscore_0p5m']:.4f}",
            flush=True,
        )

    if set(references) != {int(row["test_index"]) for row in rows}:
        missing_reference_frames = sorted(
            set(references) - {int(row["test_index"]) for row in rows}
        )
        raise RuntimeError(
            f"Did not reproduce all strict-depth frames for {scene_name} {method}: "
            f"{missing_reference_frames}"
        )

    metric_fields = (
        "coverage",
        "depth_lann_m",
        "ann_accuracy_m",
        "ann_completeness_m",
        "ann_cd_l1_m",
        "ann_precision_0p5m",
        "ann_recall_0p5m",
        "ann_fscore_0p5m",
    )
    summary = {
        "scene": scene_name,
        "method": method,
        "protocol": "ANNOTATION_POINT_METRICS_PROTOCOL.md",
        "target_depth_definition": "occluded_bin * 0.11242217175 + shift",
        "primary_point_support": "all annotation targets; predictions on annotation_common",
        "aggregation": "frame_macro_then_scene_macro",
        "bin_unit_m": PHYSICAL_BIN_UNIT_M,
        "peak_relative_height": relative_height,
        "peak_smooth_sigma_bins": smooth_sigma,
        "fscore_threshold_m": 0.5,
        "voxel_downsampling": True,
        "voxel_size_m": VOXEL_SIZE_M,
        "geometric_alignment": "none",
        "intrinsics_path": str(intrinsics_path),
        "prediction_dir": str(pred_dir),
        "frames_available": len(frames),
        "frames_evaluated": len(rows),
        "frames_skipped": len(skipped),
        "skipped": skipped,
        "annotation_valid_pixels": sum(row["annotation_valid_pixels"] for row in rows),
        "common_pixels": sum(row["common_pixels"] for row in rows),
        "macro_frame_metrics": {
            field: finite_mean(row[field] for row in rows) for field in metric_fields
        },
        "valid_frame_counts": {
            field: sum(np.isfinite(float(row[field])) for row in rows)
            for field in metric_fields
        },
    }
    return rows, summary


def summarize(output_root: Path, methods: list[str], scenes: list[int]) -> None:
    scene_rows = []
    all_frame_rows = []
    for method in methods:
        for scene in scenes:
            method_dir = output_root / f"scene_{scene:03d}" / method
            summary = json.loads((method_dir / "summary.json").read_text(encoding="utf-8"))
            metrics = summary["macro_frame_metrics"]
            valid = summary["valid_frame_counts"]
            all_frame_rows.extend(read_csv(method_dir / "per_frame_metrics.csv"))
            scene_rows.append(
                {
                    "method": method,
                    "scene": f"scene_{scene:03d}",
                    "frames_available": summary["frames_available"],
                    "frames_evaluated": summary["frames_evaluated"],
                    "frames_skipped": summary["frames_skipped"],
                    "ann_cd_valid_frames": valid["ann_cd_l1_m"],
                    "coverage_ann": metrics["coverage"],
                    "depth_lann_m": metrics["depth_lann_m"],
                    "ann_accuracy_m": metrics["ann_accuracy_m"],
                    "ann_completeness_m": metrics["ann_completeness_m"],
                    "ann_cd_l1_m": metrics["ann_cd_l1_m"],
                    "ann_precision_0p5m": metrics["ann_precision_0p5m"],
                    "ann_recall_0p5m": metrics["ann_recall_0p5m"],
                    "ann_fscore_0p5m": metrics["ann_fscore_0p5m"],
                }
            )

    macro_rows = []
    for method in methods:
        selected = [row for row in scene_rows if row["method"] == method]
        macro_rows.append(
            {
                "method": DISPLAY_NAMES[method],
                "scenes": len(selected),
                "frames_available": sum(row["frames_available"] for row in selected),
                "frames_evaluated": sum(row["frames_evaluated"] for row in selected),
                "frames_skipped": sum(row["frames_skipped"] for row in selected),
                "cd_l1_ann_valid_scenes": sum(
                    np.isfinite(float(row["ann_cd_l1_m"])) for row in selected
                ),
                "depth_l1_ann_m": finite_mean(row["depth_lann_m"] for row in selected),
                "coverage_ann": finite_mean(row["coverage_ann"] for row in selected),
                "ann_accuracy_m": finite_mean(row["ann_accuracy_m"] for row in selected),
                "ann_completeness_m": finite_mean(
                    row["ann_completeness_m"] for row in selected
                ),
                "ann_cd_l1_m": finite_mean(row["ann_cd_l1_m"] for row in selected),
                "ann_precision_0p5m": finite_mean(
                    row["ann_precision_0p5m"] for row in selected
                ),
                "ann_recall_0p5m": finite_mean(
                    row["ann_recall_0p5m"] for row in selected
                ),
                "ann_fscore_0p5m": finite_mean(
                    row["ann_fscore_0p5m"] for row in selected
                ),
            }
        )

    write_csv(output_root / "all_per_frame.csv", all_frame_rows)
    write_csv(output_root / "per_scene.csv", scene_rows)
    write_csv(output_root / "dataset_macro.csv", macro_rows)
    rounded = [
        {
            key: f"{value:.4f}"
            if isinstance(value, float) and np.isfinite(value)
            else value
            for key, value in row.items()
        }
        for row in macro_rows
    ]
    write_csv(output_root / "dataset_macro_4dec.csv", rounded)
    (output_root / "summary.json").write_text(
        json.dumps(macro_rows, indent=2, allow_nan=True, default=json_default) + "\n",
        encoding="utf-8",
    )

    readme = """# Annotation-derived point metrics: scenes 001-035

This output follows `ANNOTATION_POINT_METRICS_PROTOCOL.md`. Annotation targets
contain all valid annotated rear pixels. Predictions contain only semantic
rear-layer returns on `annotation_common`. Both clouds are independently
voxelized with 0.05 m centroid voxels before nearest-neighbor metrics.

Predictions use Gaussian sigma 3 bins, a 5% relative peak threshold, Top-2,
`semantic == occluded_layer + 1`, and the nearest valid rear return. No ICP,
fitted scale, translation, or GT-based selection is used. Metrics are averaged
per frame, then per scene, then over scenes without weighting.

For an empty prediction, Coverage and F are zero; CD-L1 is NaN as specified by
the protocol. The CSV files retain full precision; `_4dec` is display-only.
"""
    (output_root / "README.md").write_text(readme, encoding="utf-8")
    print(
        json.dumps(rounded, indent=2, ensure_ascii=False, default=json_default),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default="nerf,flying,angelo")
    parser.add_argument("--scenes", default="1-35")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--peak-relative-height", type=float, default=0.05)
    parser.add_argument("--peak-smooth-sigma", type=float, default=3.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise SystemExit(f"Unknown methods: {unknown}")
    scenes = parse_scenes(args.scenes)
    if any(scene < 1 or scene > 54 for scene in scenes):
        raise SystemExit("This evaluation supports scenes 001-054")

    args.output_root.mkdir(parents=True, exist_ok=True)
    for method in methods:
        for scene in scenes:
            output = args.output_root / f"scene_{scene:03d}" / method
            summary_path = output / "summary.json"
            if args.force or not summary_path.is_file():
                rows, summary = evaluate_scene(
                    scene,
                    method,
                    args.peak_relative_height,
                    args.peak_smooth_sigma,
                )
                output.mkdir(parents=True, exist_ok=True)
                write_csv(output / "per_frame_metrics.csv", rows)
                summary_path.write_text(
                    json.dumps(summary, indent=2, allow_nan=True, default=json_default)
                    + "\n",
                    encoding="utf-8",
                )
            print(f"completed scene_{scene:03d} {method}", flush=True)
        summarize(args.output_root, methods[: methods.index(method) + 1], scenes)
    summarize(args.output_root, methods, scenes)


if __name__ == "__main__":
    main()
