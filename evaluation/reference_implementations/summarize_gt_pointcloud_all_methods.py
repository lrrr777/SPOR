#!/usr/bin/env python3
"""Combine rear-view GT point-cloud summaries from all evaluated methods."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path("/home/lurui/occlusion_eval/results_offsetcorrected_final/gt_behind/pointcloud")
METHODS = ("nerf", "flying", "angelo")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


rows: list[dict] = []
macro: list[dict] = []
for method in METHODS:
    rows.extend(read_csv(ROOT / method / "scene_summary.csv"))
    summary = json.loads((ROOT / method / "macro_summary.json").read_text(encoding="utf-8"))
    macro.append(
        {
            "method": method,
            "scenes_summarized": summary["scenes_summarized"],
            "frames_evaluated": summary["frames_evaluated"],
            **summary["macro_scene_metrics"],
        }
    )

for path, data in (
    (ROOT / "all_methods_scene_summary.csv", rows),
    (ROOT / "all_methods_macro_summary.csv", macro),
):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
print(f"Wrote {ROOT / 'all_methods_scene_summary.csv'}")
print(f"Wrote {ROOT / 'all_methods_macro_summary.csv'}")
