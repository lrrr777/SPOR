#!/usr/bin/env python3
"""Summarize rear-GT reprojection metrics across scenes and methods."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(
    "/home/lurui/occlusion_eval/results_offsetcorrected_final/"
    "reprojected_behind_gt"
)
METHODS = ("nerf", "flying", "angelo")


def weighted(rows: list[dict], metric: str, weight: str) -> float:
    values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
    weights = np.asarray([float(row[weight]) for row in rows], dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return (
        float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))
        if valid.any()
        else float("nan")
    )


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(scene: int, method: str, rows: list[dict], summary: dict) -> dict:
    return {
        "scene": f"scene_{scene:03d}",
        "gt_category": (
            "direct_xyz" if scene <= 49 else "histogram_projected"
        ),
        "method": method,
        "frames": len(rows),
        "projected_gt_pixels": sum(int(row["projected_gt_pixels"]) for row in rows),
        "occluded_pixels": sum(
            int(row["occluded_projected_pixels"]) for row in rows
        ),
        "measurement_supported_pixels": sum(
            int(row["measurement_supported_occluded_pixels"]) for row in rows
        ),
        "measurement_support_fraction": (
            sum(int(row["measurement_supported_occluded_pixels"]) for row in rows)
            / max(sum(int(row["occluded_projected_pixels"]) for row in rows), 1)
        ),
        "occluded_top5_recall_at3bin": weighted(
            rows, "occluded_topk_recall_at3bin", "occluded_projected_pixels"
        ),
        "occluded_top5_recall_at5bin": weighted(
            rows, "occluded_topk_recall_at5bin", "occluded_projected_pixels"
        ),
        "occluded_top5_recall_at10bin": weighted(
            rows, "occluded_topk_recall_at10bin", "occluded_projected_pixels"
        ),
        "occluded_dominant_recall_at3bin": weighted(
            rows, "occluded_dominant_recall_at3bin", "occluded_projected_pixels"
        ),
        "occluded_dominant_depth_l1_m": weighted(
            rows, "occluded_dominant_depth_l1_m", "occluded_projected_pixels"
        ),
        "supported_top5_recall_at3bin": weighted(
            rows, "supported_topk_recall_at3bin", "supported_pixels"
        ),
        "supported_top5_recall_at5bin": weighted(
            rows, "supported_topk_recall_at5bin", "supported_pixels"
        ),
        "supported_top5_recall_at10bin": weighted(
            rows, "supported_topk_recall_at10bin", "supported_pixels"
        ),
        "rear_gt_source": summary["rear_gt_source"],
    }


def main() -> None:
    scene_rows = []
    frame_groups = defaultdict(list)
    for scene in range(36, 55):
        for method in METHODS:
            directory = ROOT / f"scene_{scene:03d}" / method
            summary_path = directory / "summary.json"
            frame_path = directory / "per_frame_metrics.csv"
            if not summary_path.is_file() or not frame_path.is_file():
                continue
            summary = json.loads(summary_path.read_text())
            rows = read_csv(frame_path)
            scene_rows.append(aggregate(scene, method, rows, summary))
            frame_groups[
                ("direct_xyz" if scene <= 49 else "histogram_projected", method)
            ].extend(rows)

    group_rows = []
    for (category, method), rows in sorted(frame_groups.items()):
        fake_summary = {
            "rear_gt_source": category,
        }
        result = aggregate(0, method, rows, fake_summary)
        result["scene"] = "ALL"
        result["gt_category"] = category
        group_rows.append(result)

    write_csv(ROOT / "scene_method_summary.csv", scene_rows)
    write_csv(ROOT / "group_method_summary.csv", group_rows)
    status = {
        "expected_scene_method_pairs": 19 * len(METHODS),
        "completed_scene_method_pairs": len(scene_rows),
        "missing": [
            f"scene_{scene:03d}/{method}"
            for scene in range(36, 55)
            for method in METHODS
            if not (ROOT / f"scene_{scene:03d}" / method / "summary.json").is_file()
        ],
    }
    (ROOT / "status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(status, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
