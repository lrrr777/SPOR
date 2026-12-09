#!/usr/bin/env python3
"""Aggregate annotation-selected rear-GT reprojection results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "annotated_reprojected_gt_top2"
)
ANNOTATION_MACRO = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/annotated/"
    "table_metric_completion_scene036_054/method_macro_summary.csv"
)
ANNOTATION_DEPTH_MACRO = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "depth_lann_scene036_054/depth_lann_summary.csv"
)
METHODS = ("nerf", "flying", "angelo")
DISPLAY_NAMES = {
    "nerf": "TransientNeRF",
    "flying": "Flying with Photons",
    "angelo": "TransientAngelo",
}
METRICS = (
    "annotation_projection_coverage",
    "coverage_projgt",
    "candidate_coverage",
    "topk_recall_at3bin",
    "topk_recall_at5bin",
    "depth_l1_projgt_m",
    "rear_depth_l1_m",
    "chamfer_l1_m",
    "fscore_0p5m",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def main() -> None:
    scene_rows: list[dict] = []
    missing: list[str] = []
    for method in METHODS:
        for scene in range(36, 55):
            path = ROOT / f"scene_{scene:03d}" / method / "summary.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            metrics = summary["macro_frame_metrics"]
            per_frame_path = path.parent / "per_frame_metrics.csv"
            with per_frame_path.open(newline="", encoding="utf-8") as handle:
                per_frame = list(csv.DictReader(handle))
            scene_rows.append(
                {
                    "method": method,
                    "scene": f"scene_{scene:03d}",
                    "frames_available": summary["frames_available"],
                    "frames_evaluated": summary["frames_evaluated"],
                    "frames_with_projected_gt": sum(
                        int(row["annotation_projected_pixels"]) > 0
                        for row in per_frame
                    ),
                    "frames_skipped": summary["frames_skipped"],
                    "manual_occlusion_pixels": summary[
                        "total_manual_occlusion_pixels"
                    ],
                    "annotation_projected_pixels": summary[
                        "total_annotation_projected_pixels"
                    ],
                    **{metric: metrics.get(metric, float("nan")) for metric in METRICS},
                }
            )
    if missing:
        raise SystemExit("Missing summaries:\n" + "\n".join(missing))

    macro_rows: list[dict] = []
    for method in METHODS:
        selected = [row for row in scene_rows if row["method"] == method]
        macro_rows.append(
            {
                "method": method,
                "scenes": len(selected),
                "frames_available": sum(row["frames_available"] for row in selected),
                "frames_evaluated": sum(row["frames_evaluated"] for row in selected),
                "frames_with_projected_gt": sum(
                    row["frames_with_projected_gt"] for row in selected
                ),
                "frames_skipped": sum(row["frames_skipped"] for row in selected),
                "manual_occlusion_pixels": sum(
                    row["manual_occlusion_pixels"] for row in selected
                ),
                "annotation_projected_pixels": sum(
                    row["annotation_projected_pixels"] for row in selected
                ),
                **{
                    metric: finite_mean([row[metric] for row in selected])
                    for metric in METRICS
                },
            }
        )

    write_csv(ROOT / "all_methods_scene_summary.csv", scene_rows)
    write_csv(ROOT / "method_macro_summary.csv", macro_rows)
    (ROOT / "method_macro_summary.json").write_text(
        json.dumps(macro_rows, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )

    with ANNOTATION_MACRO.open(newline="", encoding="utf-8") as handle:
        annotation_rows = {
            row["method"]: row for row in csv.DictReader(handle)
        }
    with ANNOTATION_DEPTH_MACRO.open(
        newline="", encoding="utf-8"
    ) as handle:
        annotation_depth_rows = {
            row["method"]: row for row in csv.DictReader(handle)
        }
    combined_rows = []
    for geometry in macro_rows:
        annotation = annotation_rows[geometry["method"]]
        annotation_depth = annotation_depth_rows[
            DISPLAY_NAMES[geometry["method"]]
        ]
        combined_rows.append(
            {
                "method": geometry["method"],
                "scenes": geometry["scenes"],
                "annotation_frames": annotation["frames"],
                "normalized_hist_psnr": float(
                    annotation["normalized_hist_psnr"]
                ),
                "annotation_top2_recall_at3bin": float(
                    annotation["top2_occ_recall_at3bin_check"]
                ),
                "annotation_top2_recall_at5bin": float(
                    annotation["top2_occ_recall_at5bin_check"]
                ),
                "depth_l1_ann_m": float(annotation_depth["depth_lann_m"]),
                "coverage_ann": float(annotation_depth["coverage"]),
                "annotation_depth_valid_frames": annotation_depth[
                    "depth_lann_valid_frames"
                ],
                "gt_frames_loaded": geometry["frames_evaluated"],
                "gt_frames_with_valid_projection": geometry[
                    "frames_with_projected_gt"
                ],
                "annotation_projection_coverage": geometry[
                    "annotation_projection_coverage"
                ],
                "gt_projected_coverage": geometry["coverage_projgt"],
                "gt_projected_top2_recall_at3bin": geometry[
                    "topk_recall_at3bin"
                ],
                "gt_projected_top2_recall_at5bin": geometry[
                    "topk_recall_at5bin"
                ],
                "gt_projected_depth_l1_m": geometry[
                    "depth_l1_projgt_m"
                ],
                "gt_projected_chamfer_l1_m": geometry["chamfer_l1_m"],
                "gt_projected_fscore_0p5m": geometry["fscore_0p5m"],
            }
        )
    write_csv(ROOT / "final_table_values_scene036_054.csv", combined_rows)
    rounded_combined_rows = [
        {
            key: f"{value:.4f}" if isinstance(value, float) else value
            for key, value in row.items()
        }
        for row in combined_rows
    ]
    write_csv(
        ROOT / "final_table_values_scene036_054_4dec.csv",
        rounded_combined_rows,
    )
    print(json.dumps(macro_rows, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
