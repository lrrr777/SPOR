#!/usr/bin/env python3
"""Evaluate completed offset-corrected checkpoints on annotated scenes 001-035."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path("/home/lurui")
EVALUATOR = ROOT / "occlusion_eval/evaluate_annotated_occlusion.py"
OUTPUT_ROOT = ROOT / "occlusion_eval/results_offsetcorrected_final/annotated"
NERF_ROOT = (
    ROOT
    / "transientnerf_new/transientnerf/results_spadis_offsetcorrected50k"
)
FLYING_ROOT = ROOT / "angelo_flying1/FlyingWithPhotons_min/results"
CORRECTED_INTRINSICS = "intrinsics_opencv_offsetminus_global2.npy"

REPORT_METRICS = (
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


def parse_scenes(value: str) -> list[int]:
    scenes: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(item) for item in part.split("-", 1))
            scenes.extend(range(lo, hi + 1))
        else:
            scenes.append(int(part))
    return sorted(set(scenes))


def prediction_dir(method: str, scene: int) -> Path:
    if method == "nerf":
        return NERF_ROOT / f"spadis_scene_{scene:03d}_offsetcorrected50k"

    candidates = []
    pattern = f"spadis_scene{scene:03d}_offsetcorrected_full50k_*"
    for directory in FLYING_ROOT.glob(pattern):
        checkpoint = directory / "radiance_field_50000.pth"
        if checkpoint.is_file():
            candidates.append((checkpoint.stat().st_mtime_ns, directory))
    if not candidates:
        raise FileNotFoundError(
            f"No corrected Flying 50k checkpoint for scene_{scene:03d}"
        )
    return max(candidates)[1]


def summary_row(method: str, scene: int, summary: dict) -> dict:
    metrics = summary.get("macro_frame_metrics", {})
    row = {
        "method": method,
        "scene": f"scene_{scene:03d}",
        "frames_in_split": summary.get("frames_in_split"),
        "frames_evaluated": summary.get("frames_evaluated"),
        "frames_skipped": summary.get("frames_skipped"),
        "total_occ_pixels": summary.get("total_occ_pixels"),
        "pred_dir": summary.get("pred_dir"),
        "intrinsics_path": summary.get("intrinsics_path"),
    }
    row.update({key: metrics.get(key) for key in REPORT_METRICS})
    return row


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=("nerf", "flying"))
    parser.add_argument("--scenes", default="1-35")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    method_root = OUTPUT_ROOT / args.method
    method_root.mkdir(parents=True, exist_ok=True)
    logs = method_root / "logs"
    logs.mkdir(exist_ok=True)
    rows: list[dict] = []
    failures: list[dict] = []
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"

    for scene in parse_scenes(args.scenes):
        scene_name = f"scene_{scene:03d}"
        output_dir = method_root / scene_name
        summary_path = output_dir / "summary.json"
        try:
            pred_dir = prediction_dir(args.method, scene)
            if args.force or not summary_path.is_file():
                output_dir.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable,
                    str(EVALUATOR),
                    "--scene",
                    str(scene),
                    "--pred-dir",
                    str(pred_dir),
                    "--split",
                    "test",
                    "--offset-mode",
                    "add",
                    "--intrinsics-basename",
                    CORRECTED_INTRINSICS,
                    "--max-visualizations",
                    "0",
                    "--output-dir",
                    str(output_dir),
                ]
                log_path = logs / f"{scene_name}.log"
                with log_path.open("w", encoding="utf-8") as log:
                    result = subprocess.run(
                        command,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                if result.returncode:
                    raise RuntimeError(
                        f"evaluator exited {result.returncode}; see {log_path}"
                    )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("frames_evaluated", 0) == 0:
                raise RuntimeError("no frames evaluated")
            rows.append(summary_row(args.method, scene, summary))
            write_table(method_root / "scene_summary.csv", rows)
            print(
                f"{args.method} {scene_name}: "
                f"{summary['frames_evaluated']}/{summary['frames_in_split']} frames",
                flush=True,
            )
        except Exception as exc:
            failures.append({"method": args.method, "scene": scene_name, "error": repr(exc)})
            print(f"{args.method} {scene_name}: FAILED {exc!r}", flush=True)

    write_table(method_root / "scene_summary.csv", rows)
    if failures:
        write_table(method_root / "failures.csv", failures)
    print(
        f"method={args.method} completed={len(rows)} failures={len(failures)}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
