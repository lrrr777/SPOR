#!/usr/bin/env python3
"""Combine scene050-054 histogram-projected point-cloud summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "gt_behind/histogram_projected_pointcloud"
)
METHODS = ("nerf", "flying", "angelo")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


scene_rows: list[dict] = []
macro_rows: list[dict] = []
for method in METHODS:
    scene_rows.extend(read_csv(ROOT / method / "scene_summary.csv"))
    summary = json.loads((ROOT / method / "macro_summary.json").read_text(encoding="utf-8"))
    macro_rows.append(
        {
            "method": method,
            "gt_source": "histogram_projected",
            "scenes_summarized": summary["scenes_summarized"],
            "frames_evaluated": summary["frames_evaluated"],
            **summary["macro_scene_metrics"],
        }
    )

for name, rows in (
    ("all_methods_scene_summary.csv", scene_rows),
    ("all_methods_macro_summary.csv", macro_rows),
):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print(f"Wrote histogram-projected summaries under {ROOT}")
