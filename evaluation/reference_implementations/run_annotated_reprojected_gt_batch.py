#!/usr/bin/env python3
"""Batch annotation-selected rear-GT reprojection evaluation."""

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
EVALUATOR = ROOT / "occlusion_eval/evaluate_annotated_reprojected_gt.py"
OUTPUT_ROOT = (
    ROOT
    / "occlusion_eval/results_offsetcorrected_final/"
    "annotated_reprojected_gt_top2"
)
LABELS = {"nerf": "NeRF", "flying": "Flying", "angelo": "Angelo"}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=tuple(LABELS))
    parser.add_argument("--scenes", default="36-54")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-visualizations", type=int, default=0)
    args = parser.parse_args()

    rows = []
    failures = []
    output_root = args.output_root
    log_root = output_root / "logs" / args.method
    log_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "4"
    environment["MKL_NUM_THREADS"] = "4"
    for scene in parse_scenes(args.scenes):
        scene_name = f"scene_{scene:03d}"
        output = output_root / scene_name / args.method
        summary_path = output / "summary.json"
        log_path = log_root / f"{scene_name}.log"
        try:
            prediction = prediction_dir(args.method, scene)
            if args.force or not summary_path.is_file():
                output.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable,
                    str(EVALUATOR),
                    "--scene",
                    str(scene),
                    "--prediction-dir",
                    str(prediction),
                    "--method-label",
                    LABELS[args.method],
                    "--output-dir",
                    str(output),
                    "--prediction-top-k",
                    "2",
                    "--max-visualizations",
                    str(args.max_visualizations),
                ]
                with log_path.open("w", encoding="utf-8") as log:
                    result = subprocess.run(
                        command,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                if result.returncode:
                    raise RuntimeError(
                        f"Evaluator exited {result.returncode}; see {log_path}"
                    )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            metric = summary["macro_frame_metrics"]
            rows.append(
                {
                    "method": args.method,
                    "scene": scene_name,
                    "frames_evaluated": summary["frames_evaluated"],
                    "frames_skipped": summary["frames_skipped"],
                    "manual_occlusion_pixels": summary[
                        "total_manual_occlusion_pixels"
                    ],
                    "annotation_projected_pixels": summary[
                        "total_annotation_projected_pixels"
                    ],
                    "annotation_projection_coverage": metric[
                        "annotation_projection_coverage"
                    ],
                    "projected_gt_valid_pixels": metric[
                        "projected_gt_valid_pixels"
                    ],
                    "common_pixels": metric["common_pixels"],
                    "coverage_projgt": metric["coverage_projgt"],
                    "top2_recall_at3bin": metric["topk_recall_at3bin"],
                    "top2_recall_at5bin": metric["topk_recall_at5bin"],
                    "depth_l1_projgt_m": metric["depth_l1_projgt_m"],
                    "rear_depth_l1_m": metric["rear_depth_l1_m"],
                    "depth_l1_m": metric["depth_l1_projgt_m"],
                    "chamfer_l1_m": metric["chamfer_l1_m"],
                    "fscore_0p5m": metric["fscore_0p5m"],
                    "candidate_coverage": metric["candidate_coverage"],
                }
            )
            write_csv(
                output_root / f"{args.method}_scene_summary.csv", rows
            )
            print(
                f"{args.method} {scene_name}: "
                f"{summary['frames_evaluated']} frames, "
                f"projection={metric['annotation_projection_coverage']:.3f}, "
                f"coverage={metric['coverage_projgt']:.3f}, "
                f"L1={metric['depth_l1_projgt_m']:.4f} m, "
                f"R@3={metric['topk_recall_at3bin']:.3f}",
                flush=True,
            )
        except Exception as error:
            failures.append(
                {
                    "method": args.method,
                    "scene": scene_name,
                    "error": repr(error),
                }
            )
            print(f"{args.method} {scene_name}: FAILED {error!r}", flush=True)

    write_csv(output_root / f"{args.method}_scene_summary.csv", rows)
    failure_path = output_root / f"{args.method}_failures.csv"
    if failures:
        write_csv(failure_path, failures)
        raise SystemExit(1)
    if failure_path.exists():
        failure_path.unlink()
    print(
        f"method={args.method} completed={len(rows)} failures=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
