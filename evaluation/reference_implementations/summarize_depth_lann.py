#!/usr/bin/env python3
"""Summarize strict annotation-only Depth L1^Ann. results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run_annotated_gt_scenes_batch import parse_scenes


DEFAULT_ROOT = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "depth_lann_scene001_035"
)
DEFAULT_PROJGT_SUMMARY = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "annotated_reprojected_gt_top2/method_macro_summary.csv"
)
METHODS = ("nerf", "flying", "angelo")
DISPLAY_NAMES = {
    "nerf": "TransientNeRF",
    "flying": "Flying with Photons",
    "angelo": "TransientAngelo",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def round_fields(rows: list[dict], fields: set[str]) -> list[dict]:
    return [
        {
            key: f"{value:.4f}"
            if key in fields
            and isinstance(value, float)
            and np.isfinite(value)
            else value
            for key, value in row.items()
        }
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scenes", default="1-35")
    parser.add_argument(
        "--projgt-summary", type=Path, default=DEFAULT_PROJGT_SUMMARY
    )
    args = parser.parse_args()
    scenes = parse_scenes(args.scenes)
    if not scenes:
        raise SystemExit("No scenes selected")

    method_rows = []
    scene_rows = []
    for method in METHODS:
        method_path = args.root / f"{method}_summary.json"
        if not method_path.is_file():
            raise FileNotFoundError(method_path)
        method_summary = json.loads(method_path.read_text(encoding="utf-8"))
        method_rows.append(
            {
                "method": DISPLAY_NAMES[method],
                "scenes": method_summary["scenes"],
                "depth_lann_valid_scenes": method_summary[
                    "depth_lann_valid_scenes"
                ],
                "frames_available": method_summary["frames_available"],
                "frames_evaluated": method_summary["frames_evaluated"],
                "frames_skipped": method_summary["frames_skipped"],
                "depth_lann_valid_frames": 0,
                "depth_lann_m": method_summary["depth_lann_m"],
                "coverage": method_summary["coverage"],
            }
        )

        for scene in scenes:
            path = args.root / f"scene_{scene:03d}" / method / "summary.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            summary = json.loads(path.read_text(encoding="utf-8"))
            method_rows[-1]["depth_lann_valid_frames"] += summary[
                "depth_lann_valid_frames"
            ]
            scene_rows.append(
                {
                    "method": DISPLAY_NAMES[method],
                    "scene": f"scene_{scene:03d}",
                    "frames_available": summary["frames_available"],
                    "frames_evaluated": summary["frames_evaluated"],
                    "frames_skipped": summary["frames_skipped"],
                    "depth_lann_valid_frames": summary[
                        "depth_lann_valid_frames"
                    ],
                    "depth_lann_m": summary["depth_lann_macro_frame_m"],
                    "coverage": summary["coverage_macro_frame"],
                }
            )

    rounded_method_rows = round_fields(
        method_rows, {"depth_lann_m", "coverage"}
    )
    rounded_scene_rows = round_fields(
        scene_rows, {"depth_lann_m", "coverage"}
    )
    write_csv(args.root / "depth_lann_summary.csv", method_rows)
    write_csv(args.root / "depth_lann_summary_4dec.csv", rounded_method_rows)
    write_csv(args.root / "depth_lann_per_scene.csv", scene_rows)
    write_csv(args.root / "depth_lann_per_scene_4dec.csv", rounded_scene_rows)
    (args.root / "depth_lann_summary.json").write_text(
        json.dumps(method_rows, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )

    with args.projgt_summary.open(newline="", encoding="utf-8") as handle:
        projgt = {
            row["method"]: row for row in csv.DictReader(handle)
        }
    comparison_rows = []
    for method, annotation in zip(METHODS, method_rows):
        projected = projgt[method]
        comparison_rows.append(
            {
                "method": DISPLAY_NAMES[method],
                "depth_l1_ann_m": annotation["depth_lann_m"],
                "ann_common_coverage": annotation["coverage"],
                "ann_frames_available": annotation["frames_available"],
                "ann_frames_evaluated": annotation["frames_evaluated"],
                "ann_depth_valid_frames": annotation[
                    "depth_lann_valid_frames"
                ],
                "depth_l1_projgt_m": float(
                    projected["depth_l1_projgt_m"]
                ),
                "projgt_common_coverage": float(
                    projected["coverage_projgt"]
                ),
                "projgt_annotation_projection_coverage": float(
                    projected["annotation_projection_coverage"]
                ),
                "projgt_frames_available": int(projected["frames_available"]),
                "projgt_frames_evaluated": int(projected["frames_evaluated"]),
                "projgt_frames_with_projected_gt": int(
                    projected["frames_with_projected_gt"]
                ),
            }
        )
    rounded_comparison_rows = round_fields(
        comparison_rows,
        {
            "depth_l1_ann_m",
            "ann_common_coverage",
            "depth_l1_projgt_m",
            "projgt_common_coverage",
            "projgt_annotation_projection_coverage",
        },
    )
    write_csv(
        args.root / "depth_lann_vs_existing_projgt.csv", comparison_rows
    )
    write_csv(
        args.root / "depth_lann_vs_existing_projgt_4dec.csv",
        rounded_comparison_rows,
    )
    print(json.dumps(rounded_method_rows, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
