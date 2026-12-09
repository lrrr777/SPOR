#!/usr/bin/env python3
"""Visualize Top-2 semantic rear-layer reconstruction against available GT.

Scenes with an independent rear-view split use projected rear-view GT. Other
scenes use the annotation-derived rear depth in each held-out front view.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from complete_annotated_table_metrics import PHYSICAL_BIN_UNIT_M, load_prediction
from evaluate_annotated_reprojected_gt import project_annotation_selected
from evaluate_reprojected_behind_gt import camera_to_world, fuse_rear_gt, ray_matcher
from evaluate_transient_rear_layer_coverage import top2_bins
from run_annotated_gt_scenes_batch import prediction_dir


ROOT = Path("/home/lurui")
PREPARED_ROOT = ROOT / "transientnerf/prepared_spadis"
ANNOTATION_ROOT = ROOT / "output"
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "occlusion_eval/results_offsetcorrected_final/"
    "top2_rear_layer_pointcloud_visuals"
)

METHODS = ("nerf", "flying", "angelo")
DISPLAY_NAMES = {
    "nerf": "TransientNeRF",
    "flying": "Flying with Photons",
    "angelo": "TransientAngelo",
}
PRED_COLOR = "#F04432"
GT_COLOR = "#16B979"


def write_ply(path: Path, prediction: np.ndarray, target: np.ndarray) -> None:
    """Write red predictions and green GT to a CloudCompare-readable PLY."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(prediction) + len(target)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        if len(target):
            np.savetxt(
                handle,
                np.c_[target, np.tile([22, 185, 121], (len(target), 1))],
                fmt="%.6f %.6f %.6f %d %d %d",
            )
        if len(prediction):
            np.savetxt(
                handle,
                np.c_[prediction, np.tile([240, 68, 50], (len(prediction), 1))],
                fmt="%.6f %.6f %.6f %d %d %d",
            )


def render_single_cloud(
    output_stem: Path,
    prediction: np.ndarray,
    target: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    elev: float,
    azim: float,
    dpi: int,
    title: str,
    target_legend: str,
    seed: int,
) -> tuple[Path, Path]:
    """Render one point-cloud component with the shared paper view."""
    point_parts = []
    color_parts = []
    handles = []
    if len(target):
        point_parts.append(target)
        color_parts.append(np.full(len(target), GT_COLOR, dtype=object))
        handles.append(
            Line2D(
                [0], [0], marker="o", color="none", markerfacecolor=GT_COLOR,
                markeredgecolor="none", markersize=7, label=target_legend,
            )
        )
    if len(prediction):
        point_parts.append(prediction)
        color_parts.append(np.full(len(prediction), PRED_COLOR, dtype=object))
        handles.insert(
            0,
            Line2D(
                [0], [0], marker="o", color="none", markerfacecolor=PRED_COLOR,
                markeredgecolor="none", markersize=7,
                label="Predicted occluded rear points",
            ),
        )

    fig = plt.figure(figsize=(6.0, 5.0), facecolor="white")
    axis = fig.add_subplot(1, 1, 1, projection="3d")
    if point_parts:
        points = np.concatenate(point_parts, axis=0)
        colors = np.concatenate(color_parts, axis=0)
        order = np.random.default_rng(seed).permutation(len(points))
        axis.scatter(
            points[order, 0],
            points[order, 1],
            points[order, 2],
            c=colors[order],
            s=2.0,
            alpha=0.9,
            linewidths=0,
            rasterized=True,
        )
    axis.set_xlim(low[0], high[0])
    axis.set_ylim(low[1], high[1])
    axis.set_zlim(low[2], high[2])
    axis.set_box_aspect(np.maximum(high - low, 1e-3))
    axis.view_init(elev=elev, azim=azim)
    axis.dist = 8.5
    axis.set_title(title, fontsize=12, pad=4)
    axis.set_facecolor("white")
    axis.set_axis_off()
    if handles:
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.015),
        )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.12)

    png = output_stem.with_suffix(".png")
    pdf = output_stem.with_suffix(".pdf")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return png, pdf


def select_rear_prediction(
    histogram: np.ndarray,
    target_mask: np.ndarray,
    semantic: np.ndarray,
    layer: np.ndarray,
    shift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a z-buffered rear-depth map and its valid-pixel mask."""
    flat_pixels = np.flatnonzero(target_mask.reshape(-1))
    rear_depth_map = np.full(target_mask.size, np.nan, dtype=np.float32)
    if not len(flat_pixels):
        return rear_depth_map.reshape(target_mask.shape), np.zeros_like(target_mask)

    flat_histogram = histogram.reshape(-1, histogram.shape[-1])
    bins, peak_valid = top2_bins(
        flat_histogram[flat_pixels], relative_height=0.05, sigma=3.0
    )
    raw_bins = np.rint(
        bins.astype(np.float32)
        - shift.reshape(-1)[flat_pixels, None] / PHYSICAL_BIN_UNIT_M
    ).astype(np.int32)
    in_range = (raw_bins >= 0) & (raw_bins < semantic.shape[1])
    clipped_bins = np.clip(raw_bins, 0, semantic.shape[1] - 1)
    labels = semantic[flat_pixels[:, None], clipped_bins]
    belongs_to_rear = (
        peak_valid
        & in_range
        & (
            labels.astype(np.int32)
            == layer.reshape(-1)[flat_pixels, None].astype(np.int32) + 1
        )
    )

    candidate_depth = np.where(
        belongs_to_rear,
        bins.astype(np.float32) * PHYSICAL_BIN_UNIT_M,
        np.inf,
    )
    nearest_depth = candidate_depth.min(axis=1)
    covered = np.isfinite(nearest_depth)
    rear_depth_map[flat_pixels[covered]] = nearest_depth[covered]
    rear_depth_map = rear_depth_map.reshape(target_mask.shape)
    return rear_depth_map, np.isfinite(rear_depth_map)


def load_intrinsics(prepared: Path, scene: int) -> tuple[np.ndarray, np.ndarray]:
    name = "intrinsics_opencv_offsetminus_global2.npy" if scene <= 49 else "intrinsics_opencv.npy"
    intrinsics = np.load(prepared / name, allow_pickle=True).item()
    rays = np.asarray(intrinsics["rays"], dtype=np.float32)
    shift = np.asarray(intrinsics["shift"], dtype=np.float32).squeeze()
    if rays.shape[:2] == (256, 192):
        rays = rays.transpose(1, 0, 2)
    if shift.shape == (256, 192):
        shift = shift.T
    ray_unit = rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9)
    return ray_unit, shift


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, required=True)
    parser.add_argument("--test-index", type=int, default=5)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--target-source",
        choices=("auto", "independent", "annotation"),
        default="auto",
    )
    parser.add_argument("--azim", type=float, default=-58.0)
    parser.add_argument("--elev", type=float, default=22.0)
    parser.add_argument("--dpi", type=int, default=280)
    parser.add_argument("--display-percentile-low", type=float, default=0.5)
    parser.add_argument("--display-percentile-high", type=float, default=99.5)
    parser.add_argument(
        "--export-components",
        action="store_true",
        help="Export overlay, GT-only, and prediction-only clouds per method.",
    )
    args = parser.parse_args()
    if not (
        0.0 <= args.display_percentile_low
        < args.display_percentile_high <= 100.0
    ):
        raise ValueError("Display percentiles must satisfy 0 <= low < high <= 100")

    scene_name = f"scene_{args.scene:03d}"
    prepared = PREPARED_ROOT / scene_name
    annotation_dir = ANNOTATION_ROOT / scene_name
    independent_path = prepared / "poses/transforms_gt_behind.json"
    target_source = args.target_source
    if target_source == "auto":
        target_source = (
            "independent" if independent_path.is_file() else "annotation"
        )
    if target_source == "independent" and not independent_path.is_file():
        raise FileNotFoundError(
            f"{scene_name} has no independent rear-view GT split: "
            f"{independent_path}"
        )

    ray_unit, shift = load_intrinsics(prepared, args.scene)
    height, width = ray_unit.shape[:2]
    front_frames = json.loads(
        (prepared / "poses/transforms_test.json").read_text(encoding="utf-8")
    )["frames"]
    if args.test_index < 0 or args.test_index >= len(front_frames):
        raise IndexError(
            f"--test-index {args.test_index} outside 0..{len(front_frames)-1}"
        )
    frame = front_frames[args.test_index]
    basename = Path(frame["file_path"]).stem
    c2w = np.asarray(frame["transform_matrix"], dtype=np.float32)

    with np.load(annotation_dir / f"{basename}_recon_gt.npz", allow_pickle=False) as annotation:
        manual_mask = np.asarray(annotation["occluded_mask"]) > 0
        layer = np.asarray(annotation["occluded_layer"], dtype=np.int16)
        raw_target_bin = np.asarray(
            annotation["occluded_bin"], dtype=np.float32
        )
    semantic = np.load(annotation_dir / f"{basename}_semantic.npy", mmap_mode="r")
    if semantic.shape == (height, width, 672):
        semantic = semantic.reshape(height * width, 672)
    elif semantic.shape != (height * width, 672):
        raise ValueError(f"Unexpected semantic shape: {semantic.shape}")

    if target_source == "independent":
        rear_frames = json.loads(
            independent_path.read_text(encoding="utf-8")
        )["frames"]
        world_gt, _ = fuse_rear_gt(
            rear_frames,
            ray_unit,
            height,
            width,
            shift,
            "direct_xyz",
            27.0,
            1.4,
            0.1,
            30.0,
            0.05,
        )
        tree, maximum_ray_distance = ray_matcher(ray_unit)
        target_depth, selected_count = project_annotation_selected(
            world_gt,
            c2w,
            ray_unit,
            shift,
            tree,
            maximum_ray_distance,
            semantic,
            layer,
            manual_mask,
            0.1,
            30.0,
        )
        target_mask = manual_mask & np.isfinite(target_depth) & (layer >= 0)
        target_source_label = "projected_independent_rear_view_gt"
        target_legend = "Projected independent rear-view GT"
    else:
        target_depth = (
            raw_target_bin * PHYSICAL_BIN_UNIT_M + shift
        ).astype(np.float32)
        target_mask = (
            manual_mask
            & np.isfinite(target_depth)
            & (target_depth > 0)
            & (layer >= 0)
        )
        selected_count = int(target_mask.sum())
        target_source_label = "annotation_derived_rear_gt"
        target_legend = "Annotation-derived rear GT"

    target_camera = ray_unit[target_mask] * target_depth[target_mask, None]
    target_world = camera_to_world(target_camera, c2w)
    if not len(target_world):
        raise RuntimeError(f"{scene_name} test {args.test_index:02d} has no target points")

    output = args.output_root / scene_name
    output.mkdir(parents=True, exist_ok=True)
    predictions: dict[str, np.ndarray] = {}
    metadata = {
        "scene": scene_name,
        "test_index": args.test_index,
        "frame": basename,
        "target_source": target_source_label,
        "target_depth_definition": (
            "occluded_bin * 0.11242217175 + shift"
            if target_source == "annotation"
            else "annotation-selected independent rear-view projection"
        ),
        "selection": {
            "peak_top_k": 2,
            "peak_relative_height": 0.05,
            "peak_smooth_sigma_bins": 3.0,
            "rear_filter": "semantic == occluded_layer + 1",
            "per_pixel_zbuffer": "nearest valid rear peak",
        },
        "manual_occlusion_pixels": int(manual_mask.sum()),
        "target_pixels": int(target_mask.sum()),
        "selected_target_points_before_zbuffer": int(selected_count),
        "methods": {},
    }

    for method in METHODS:
        pred_dir = prediction_dir(method, args.scene)
        histogram = load_prediction(pred_dir / f"test_{args.test_index}_conv.pt", method)
        rear_depth, covered = select_rear_prediction(
            histogram, target_mask, semantic, layer, shift
        )
        predicted_camera = ray_unit[covered] * rear_depth[covered, None]
        predicted_world = camera_to_world(predicted_camera, c2w)
        predictions[method] = predicted_world
        coverage = float(covered.sum() / max(target_mask.sum(), 1))
        conditional_l1 = (
            float(np.mean(np.abs(rear_depth[covered] - target_depth[covered])))
            if covered.any()
            else float("nan")
        )
        metadata["methods"][method] = {
            "prediction_dir": str(pred_dir),
            "target_pixels": int(target_mask.sum()),
            "predicted_rear_points": int(covered.sum()),
            "coverage": coverage,
            "conditional_depth_l1_m": conditional_l1,
        }
        write_ply(
            output / f"{scene_name}_test{args.test_index:02d}_{method}_top2_rear.ply",
            predicted_world,
            target_world,
        )

    low = np.percentile(
        target_world, args.display_percentile_low, axis=0
    )
    high = np.percentile(
        target_world, args.display_percentile_high, axis=0
    )
    padding = np.maximum((high - low) * 0.08, 0.12)
    low -= padding
    high += padding

    def inside_display_bounds(points: np.ndarray) -> int:
        if not len(points):
            return 0
        return int(np.all((points >= low) & (points <= high), axis=1).sum())

    metadata["display"] = {
        "bounds_source": "target_world_axiswise_percentiles_plus_padding",
        "percentile_low": float(args.display_percentile_low),
        "percentile_high": float(args.display_percentile_high),
        "world_bounds_min": low.tolist(),
        "world_bounds_max": high.tolist(),
        "target_points_visible": inside_display_bounds(target_world),
        "target_points_total": int(len(target_world)),
        "point_files_retain_all_points": True,
    }
    for method in METHODS:
        visible = inside_display_bounds(predictions[method])
        metadata["methods"][method]["predicted_points_visible"] = visible
        metadata["methods"][method]["predicted_points_total"] = int(
            len(predictions[method])
        )

    if args.export_components:
        empty = np.empty((0, 3), dtype=np.float32)
        component_root = output / (
            f"{scene_name}_test{args.test_index:02d}_components"
        )
        metadata["component_outputs"] = {}
        for method_index, method in enumerate(METHODS):
            method_dir = component_root / method
            method_dir.mkdir(parents=True, exist_ok=True)
            pred = predictions[method]
            method_meta = metadata["methods"][method]
            components = (
                (
                    "01_overlay_red_green",
                    pred,
                    target_world,
                    f"{DISPLAY_NAMES[method]}: prediction and rear GT\n"
                    f"GT={len(target_world):,}, prediction={len(pred):,}",
                ),
                (
                    "02_gt_only_green",
                    empty,
                    target_world,
                    f"{target_legend}\npoints={len(target_world):,}",
                ),
                (
                    "03_prediction_only_red",
                    pred,
                    empty,
                    f"{DISPLAY_NAMES[method]}: predicted rear points\n"
                    f"points={len(pred):,}, Coverage={method_meta['coverage']:.4f}",
                ),
            )
            method_outputs = {}
            for component_index, (
                component_name,
                component_prediction,
                component_target,
                component_title,
            ) in enumerate(components):
                stem = method_dir / component_name
                ply = stem.with_suffix(".ply")
                write_ply(ply, component_prediction, component_target)
                png_component, pdf_component = render_single_cloud(
                    stem,
                    component_prediction,
                    component_target,
                    low,
                    high,
                    args.elev,
                    args.azim,
                    args.dpi,
                    component_title,
                    target_legend,
                    args.scene * 1000
                    + args.test_index * 10
                    + method_index * 3
                    + component_index,
                )
                method_outputs[component_name] = {
                    "ply": str(ply),
                    "png": str(png_component),
                    "pdf": str(pdf_component),
                    "prediction_points_total": int(len(component_prediction)),
                    "target_points_total": int(len(component_target)),
                }
            metadata["component_outputs"][method] = method_outputs

    fig = plt.figure(figsize=(15.0, 4.5), facecolor="white")
    axes = [fig.add_subplot(1, 3, index + 1, projection="3d") for index in range(3)]
    rng = np.random.default_rng(args.scene * 100 + args.test_index)
    for axis, method in zip(axes, METHODS):
        pred = predictions[method]
        points = np.concatenate([target_world, pred], axis=0)
        colors = np.concatenate(
            [
                np.full(len(target_world), GT_COLOR, dtype=object),
                np.full(len(pred), PRED_COLOR, dtype=object),
            ]
        )
        order = rng.permutation(len(points))
        axis.scatter(
            points[order, 0],
            points[order, 1],
            points[order, 2],
            c=colors[order],
            s=2.0,
            alpha=0.9,
            linewidths=0,
            rasterized=True,
        )
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_zlim(low[2], high[2])
        axis.set_box_aspect(np.maximum(high - low, 1e-3))
        axis.view_init(elev=args.elev, azim=args.azim)
        axis.dist = 8.5
        method_meta = metadata["methods"][method]
        axis.set_title(
            f"{DISPLAY_NAMES[method]}\n"
            f"Coverage={method_meta['coverage']:.3f}, "
            f"points={method_meta['predicted_rear_points']:,}",
            fontsize=11,
            pad=2,
        )
        axis.set_facecolor("white")
        axis.set_axis_off()

    handles = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=PRED_COLOR,
            markeredgecolor="none", markersize=7,
            label="Predicted occluded rear points",
        ),
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=GT_COLOR,
            markeredgecolor="none", markersize=7,
            label=target_legend,
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle(
        f"{scene_name} test {args.test_index:02d}: "
        "Top-2 semantic rear-layer reconstruction",
        fontsize=13,
        y=0.985,
    )
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.14, wspace=0.005)
    png = output / f"{scene_name}_test{args.test_index:02d}_three_method_top2_rear_white.png"
    pdf = output / f"{scene_name}_test{args.test_index:02d}_three_method_top2_rear_white.pdf"
    fig.savefig(png, dpi=args.dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)

    metadata["output_png"] = str(png)
    metadata["output_pdf"] = str(pdf)
    (output / f"{scene_name}_test{args.test_index:02d}_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(png)
    print(json.dumps(metadata["methods"], indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
