#!/usr/bin/env python3
"""Summarize scene036--054 independent rear-view projected-GT Depth L1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "annotated_reprojected_gt_top2"
)
METHODS = ("nerf", "flying", "angelo")
DISPLAY_NAMES = {
    "nerf": "TransientNeRF",
    "flying": "Flying with Photons",
    "angelo": "TransientAngelo",
}


def finite_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    method_rows = []
    scene_rows = []
    for method in METHODS:
        selected = []
        for scene in range(36, 55):
            path = args.root / f"scene_{scene:03d}" / method / "summary.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            summary = json.loads(path.read_text(encoding="utf-8"))
            metrics = summary["macro_frame_metrics"]
            with (path.parent / "per_frame_metrics.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                frame_rows = list(csv.DictReader(handle))
            row = {
                "method": DISPLAY_NAMES[method],
                "scene": f"scene_{scene:03d}",
                "frames_available": summary["frames_available"],
                "frames_evaluated": summary["frames_evaluated"],
                "frames_skipped": summary["frames_skipped"],
                "frames_with_projected_gt": sum(
                    int(frame["annotation_projected_pixels"]) > 0
                    for frame in frame_rows
                ),
                "depth_l1_projgt_m": metrics["depth_l1_projgt_m"],
                "projection_coverage": metrics.get(
                    "annotation_projection_coverage", float("nan")
                ),
                "coverage_projgt": metrics["coverage_projgt"],
            }
            selected.append(row)
            scene_rows.append(row)

        method_rows.append(
            {
                "method": DISPLAY_NAMES[method],
                "scenes": len(selected),
                "depth_l1_projgt_valid_scenes": int(
                    sum(
                        bool(np.isfinite(row["depth_l1_projgt_m"]))
                        for row in selected
                    )
                ),
                "frames_available": sum(row["frames_available"] for row in selected),
                "frames_evaluated": sum(row["frames_evaluated"] for row in selected),
                "frames_skipped": sum(row["frames_skipped"] for row in selected),
                "frames_with_projected_gt": sum(
                    row["frames_with_projected_gt"] for row in selected
                ),
                "depth_l1_projgt_m": finite_mean(
                    [row["depth_l1_projgt_m"] for row in selected]
                ),
                "projection_coverage": finite_mean(
                    [row["projection_coverage"] for row in selected]
                ),
                "coverage_projgt": finite_mean(
                    [row["coverage_projgt"] for row in selected]
                ),
            }
        )

    rounded = [
        {
            key: f"{value:.4f}"
            if key in {
                "depth_l1_projgt_m",
                "projection_coverage",
                "coverage_projgt",
            }
            and isinstance(value, float)
            and np.isfinite(value)
            else value
            for key, value in row.items()
        }
        for row in method_rows
    ]
    write_csv(args.root / "depth_projgt_summary.csv", method_rows)
    write_csv(args.root / "depth_projgt_summary_4dec.csv", rounded)
    write_csv(args.root / "depth_projgt_per_scene.csv", scene_rows)
    (args.root / "depth_projgt_summary.json").write_text(
        json.dumps(method_rows, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(rounded, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
