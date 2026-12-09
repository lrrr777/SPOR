#!/usr/bin/env python3
"""Create scene-level and method-level tables for annotated occlusion evaluation."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path("/home/lurui/occlusion_eval/results_offsetcorrected_final/annotated")
METHODS = ("nerf", "flying", "angelo")
METRICS = (
    "occ_region_fg_peak_recall_at_3bin",
    "occ_region_fg_peak_recall_at_5bin",
    "occ_region_fg_peak_nearest_depth_mae_m",
    "top2_fg_peak_recall_at3bin",
    "top2_fg_peak_recall_at5bin",
    "occ_peak_recall_at_3bin",
    "occ_peak_recall_at_5bin",
    "occ_peak_nearest_depth_mae_m",
    "top2_occ_peak_recall_at3bin",
    "top2_occ_peak_recall_at5bin",
    "top2_two_layer_f1_at3bin",
    "top2_false_peaks_per_pixel_at3bin",
    "occ_window3_energy_ratio",
    "occ_window5_energy_ratio",
)


def finite_mean(values: list[float]) -> float:
    valid = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(valid) / len(valid) if valid else float("nan")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    scene_rows: list[dict] = []
    for method in METHODS:
        for scene in range(1, 36):
            path = ROOT / method / f"scene_{scene:03d}" / "summary.json"
            if not path.is_file():
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            metrics = summary.get("macro_frame_metrics", {})
            row = {
                "method": method,
                "scene": f"scene_{scene:03d}",
                "frames_evaluated": summary.get("frames_evaluated"),
                "frames_skipped": summary.get("frames_skipped"),
                "total_occ_pixels": summary.get("total_occ_pixels"),
            }
            row.update({metric: metrics.get(metric) for metric in METRICS})
            scene_rows.append(row)

    method_rows: list[dict] = []
    for method in METHODS:
        rows = [row for row in scene_rows if row["method"] == method]
        result = {
            "method": method,
            "scenes_evaluated": len(rows),
            "frames_evaluated": sum(int(row["frames_evaluated"] or 0) for row in rows),
            "frames_skipped": sum(int(row["frames_skipped"] or 0) for row in rows),
            "total_occ_pixels": sum(int(row["total_occ_pixels"] or 0) for row in rows),
        }
        result.update(
            {
                metric: finite_mean([row.get(metric) for row in rows])
                for metric in METRICS
            }
        )
        method_rows.append(result)

    write_csv(ROOT / "all_methods_scene_summary.csv", scene_rows)
    write_csv(ROOT / "method_macro_summary.csv", method_rows)
    print(json.dumps(method_rows, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
