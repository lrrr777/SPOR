#!/usr/bin/env python3
"""Batch annotation-derived point-cloud evaluation for captured scenes."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from run_annotated_gt_scenes_batch import parse_scenes, prediction_dir


ROOT = Path("/home/lurui")
EVALUATOR = ROOT / "occlusion_eval/evaluate_annotation_derived_pointcloud.py"
OUTPUT_ROOT = (
    ROOT
    / "occlusion_eval/results_offsetcorrected_final/"
    "annotation_derived_pointcloud_top2"
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("nerf", "flying", "angelo"), required=True)
    parser.add_argument("--scenes", default="1-35")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fuse-scenes", default="")
    parser.add_argument("--fuse-views", type=int, default=5)
    args = parser.parse_args()
    output_root = args.output_root
    fuse_scenes = set(parse_scenes(args.fuse_scenes))
    rows: list[dict] = []
    failures: list[dict] = []
    logs = output_root / "logs" / args.method
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "4"
    environment["MKL_NUM_THREADS"] = "4"
    for scene in parse_scenes(args.scenes):
        scene_name = f"scene_{scene:03d}"
        output = output_root / scene_name / args.method
        summary_path = output / "summary.json"
        try:
            prediction = prediction_dir(args.method, scene)
            if args.force or not summary_path.is_file():
                output.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable,
                    str(EVALUATOR),
                    "--scene", str(scene),
                    "--method", args.method,
                    "--prediction-dir", str(prediction),
                    "--output-dir", str(output),
                    "--fuse-views", str(args.fuse_views if scene in fuse_scenes else 0),
                ]
                with (logs / f"{scene_name}.log").open("w", encoding="utf-8") as log:
                    result = subprocess.run(
                        command, env=environment, stdout=log, stderr=subprocess.STDOUT
                    )
                if result.returncode:
                    raise RuntimeError(f"exit {result.returncode}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            metrics = summary["macro_frame_metrics"]
            rows.append(
                {
                    "method": args.method,
                    "scene": scene_name,
                    "frames_evaluated": summary["frames_evaluated"],
                    "frames_skipped": summary["frames_skipped"],
                    "annotation_depth_l1_m": metrics["annotation_depth_l1_m"],
                    "chamfer_l1_m": metrics["chamfer_l1_m"],
                    "fscore_0p5m": metrics["fscore_0p5m"],
                    "top2_recall_at3bin": metrics["top2_recall_at3bin"],
                    "top2_recall_at5bin": metrics["top2_recall_at5bin"],
                    "candidate_coverage": metrics["candidate_coverage"],
                }
            )
            write_csv(output_root / f"{args.method}_scene_summary.csv", rows)
            print(
                f"{args.method} {scene_name}: "
                f"Depth={metrics['annotation_depth_l1_m']:.3f}, "
                f"CD={metrics['chamfer_l1_m']:.3f}, "
                f"F={metrics['fscore_0p5m']:.3f}",
                flush=True,
            )
        except Exception as error:
            failures.append(
                {"method": args.method, "scene": scene_name, "error": repr(error)}
            )
            print(f"{args.method} {scene_name}: FAILED {error!r}", flush=True)
    write_csv(output_root / f"{args.method}_scene_summary.csv", rows)
    failure_path = output_root / f"{args.method}_failures.csv"
    if failures:
        write_csv(failure_path, failures)
        raise SystemExit(1)
    if failure_path.exists():
        failure_path.unlink()


if __name__ == "__main__":
    main()
