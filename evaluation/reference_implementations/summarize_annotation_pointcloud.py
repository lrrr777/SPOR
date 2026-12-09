#!/usr/bin/env python3
"""Aggregate annotation-derived point-cloud metrics over a scene range."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run_annotated_gt_scenes_batch import parse_scenes


ROOT = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "annotation_derived_pointcloud_top2"
)
METHODS = ("nerf", "flying", "angelo")
METRICS = (
    "annotation_depth_l1_m",
    "chamfer_l1_m",
    "fscore_0p5m",
    "top2_recall_at3bin",
    "top2_recall_at5bin",
    "candidate_coverage",
)


def finite(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scenes", default="1-35")
    args = parser.parse_args()
    scenes = parse_scenes(args.scenes)

    scene_rows = []
    for method in METHODS:
        for scene in scenes:
            path = args.root / f"scene_{scene:03d}" / method / "summary.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            summary = json.loads(path.read_text(encoding="utf-8"))
            metric = summary["macro_frame_metrics"]
            row = {
                "method": method,
                "scene": f"scene_{scene:03d}",
                "frames_evaluated": summary["frames_evaluated"],
                "frames_skipped": summary["frames_skipped"],
                **{key: metric.get(key, float("nan")) for key in METRICS},
            }
            # An empty prediction is a complete miss for F-score, not an
            # unobserved sample.  Depth and Chamfer remain undefined.
            if not np.isfinite(row["fscore_0p5m"]) and row["candidate_coverage"] == 0:
                row["fscore_0p5m"] = 0.0
            scene_rows.append(row)

    macro_rows = []
    for method in METHODS:
        selected = [row for row in scene_rows if row["method"] == method]
        row = {
            "method": method,
            "scenes": len(selected),
            "frames_evaluated": sum(item["frames_evaluated"] for item in selected),
            "frames_skipped": sum(item["frames_skipped"] for item in selected),
        }
        for metric in METRICS:
            values = finite([item[metric] for item in selected])
            row[metric] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_valid_scenes"] = int(len(values))
        macro_rows.append(row)

    write_csv(args.root / "all_methods_scene_summary.csv", scene_rows)
    write_csv(args.root / "method_macro_summary.csv", macro_rows)
    rounded_rows = [
        {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in row.items()
        }
        for row in macro_rows
    ]
    write_csv(args.root / "method_macro_summary_4dec.csv", rounded_rows)
    write_csv(
        args.root / "depth_lann_summary_4dec.csv",
        [
            {
                "method": row["method"],
                "scenes": row["scenes"],
                "frames_evaluated": row["frames_evaluated"],
                "frames_skipped": row["frames_skipped"],
                "depth_lann_m": round(row["annotation_depth_l1_m"], 4),
            }
            for row in macro_rows
        ],
    )
    (args.root / "method_macro_summary.json").write_text(
        json.dumps(macro_rows, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(macro_rows, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
