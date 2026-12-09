#!/usr/bin/env python3
"""Summarize unified rear-layer Coverage and conditional Depth L1."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "rear_layer_coverage"
)
METHODS = ("nerf", "flying", "angelo")
GROUPS = {
    "scene001_035": range(1, 36),
    "scene036_054": range(36, 55),
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finite(value: str) -> bool:
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    output = []
    zero_rows = []
    for method in METHODS:
        rows = read_csv(ROOT / f"{method}_scene_summary.csv")
        by_scene = {int(row["scene"][-3:]): row for row in rows}
        missing = sorted(set(range(1, 55)) - set(by_scene))
        if missing:
            raise RuntimeError(f"{method}: missing scene summaries {missing}")

        for group, scene_ids in GROUPS.items():
            selected = [by_scene[scene] for scene in scene_ids]
            target = sum(int(row["target_pixels"]) for row in selected)
            covered = sum(int(row["covered_pixels"]) for row in selected)
            weighted_error = sum(
                float(row["conditional_depth_l1_m_micro"])
                * int(row["covered_pixels"])
                for row in selected
                if int(row["covered_pixels"]) > 0
                and finite(row["conditional_depth_l1_m_micro"])
            )
            macro_coverage = np.mean(
                [float(row["coverage_micro"]) for row in selected]
            )
            macro_l1 = np.mean(
                [
                    float(row["conditional_depth_l1_m_micro"])
                    for row in selected
                    if finite(row["conditional_depth_l1_m_micro"])
                ]
            )
            output.append(
                {
                    "scene_group": group,
                    "method": method,
                    "scenes": len(selected),
                    "target_pixels": target,
                    "covered_pixels": covered,
                    "coverage_micro": covered / target,
                    "coverage_macro_scene": float(macro_coverage),
                    "depth_l1_cov_micro_m": weighted_error / covered,
                    "depth_l1_cov_macro_scene_m": float(macro_l1),
                }
            )

        for scene in range(1, 55):
            per_frame = (
                ROOT / f"scene_{scene:03d}" / method / "per_frame_metrics.csv"
            )
            if not per_frame.is_file():
                continue
            for row in read_csv(per_frame):
                if int(row["target_pixels"]) > 0 and int(row["covered_pixels"]) == 0:
                    zero_rows.append(
                        {
                            "method": method,
                            "scene": row["scene"],
                            "test_index": row["test_index"],
                            "frame": row["frame"],
                            "target_pixels": row["target_pixels"],
                        }
                    )

    write_csv(ROOT / "unified_rear_layer_metrics.csv", output)
    (ROOT / "unified_rear_layer_metrics.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    if zero_rows:
        write_csv(ROOT / "zero_coverage_frames.csv", zero_rows)
    print(json.dumps(output, indent=2))
    print(f"zero-coverage method-frames: {len(zero_rows)}")


if __name__ == "__main__":
    main()
