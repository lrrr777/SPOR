#!/usr/bin/env python3
"""Merge calibrated Flying intensity rows into a complete three-method table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def number(value) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def finite_mean(values) -> float:
    arr = np.asarray([number(v) for v in values], dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")


def recompute(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    scene_keys = sorted(
        {(int(row["scene"]), row["group"], row["method"]) for row in rows}
    )
    per_scene = []
    for scene, group, method in scene_keys:
        rr = [
            row
            for row in rows
            if int(row["scene"]) == scene and row["group"] == group and row["method"] == method
        ]
        per_scene.append(
            {
                "scene": scene,
                "group": group,
                "method": method,
                "num_views": len(rr),
                "psnr_canvas": finite_mean(row["psnr_canvas"] for row in rr),
                "psnr_valid": finite_mean(row["psnr_valid"] for row in rr),
                "ssim": finite_mean(row["ssim"] for row in rr),
                "lpips": finite_mean(row["lpips"] for row in rr),
            }
        )

    groups = []
    order = ["TransientNeRF", "Flying with Photons", "TransientAngelo"]
    for group in sorted({row["group"] for row in per_scene}):
        for method in order:
            scene_rows = [
                row for row in per_scene if row["group"] == group and row["method"] == method
            ]
            image_rows = [
                row for row in rows if row["group"] == group and row["method"] == method
            ]
            if not scene_rows:
                continue
            groups.append(
                {
                    "group": group,
                    "method": method,
                    "num_scenes": len(scene_rows),
                    "num_images": len(image_rows),
                    "psnr_canvas_macro_scene": finite_mean(row["psnr_canvas"] for row in scene_rows),
                    "psnr_valid_macro_scene": finite_mean(row["psnr_valid"] for row in scene_rows),
                    "ssim_macro_scene": finite_mean(row["ssim"] for row in scene_rows),
                    "lpips_macro_scene": finite_mean(row["lpips"] for row in scene_rows),
                    "psnr_canvas_macro_image": finite_mean(row["psnr_canvas"] for row in image_rows),
                    "psnr_valid_macro_image": finite_mean(row["psnr_valid"] for row in image_rows),
                    "ssim_macro_image": finite_mean(row["ssim"] for row in image_rows),
                    "lpips_macro_image": finite_mean(row["lpips"] for row in image_rows),
                }
            )
    return per_scene, groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--flying-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    baseline = read_csv(args.baseline_dir / "per_image.csv")
    flying = read_csv(args.flying_dir / "per_image.csv")
    rows = [row for row in baseline if row["method"] != "Flying with Photons"]
    rows.extend(flying)
    rows.sort(key=lambda row: (int(row["scene"]), int(row["view"]), row["method"]))

    per_scene, groups = recompute(rows)
    write_csv(args.output_dir / "per_image.csv", rows)
    write_csv(args.output_dir / "per_scene.csv", per_scene)
    write_csv(args.output_dir / "group_summary.csv", groups)
    (args.output_dir / "group_summary.json").write_text(json.dumps(groups, indent=2))
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    main()
