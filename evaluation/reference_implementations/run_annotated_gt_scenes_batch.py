#!/usr/bin/env python3
"""Evaluate scene036--054 front test predictions against manual rear labels."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


HOME = Path("/home/lurui")
EVALUATOR = HOME / "occlusion_eval/evaluate_annotated_occlusion.py"
OUTPUT_ROOT = HOME / "occlusion_eval/results_offsetcorrected_final/annotated"
PREPARED_ROOT = HOME / "transientnerf/prepared_spadis"
NERF_ROOT = HOME / "transientnerf_new/transientnerf"
NERF_SCENE053_ROOT = NERF_ROOT / "results_spadis_scene053_split25_gt27_50k"
FLYING_RESULTS = HOME / "angelo_flying1/FlyingWithPhotons_min/results"
ANGELO_ROOT = HOME / "transientangelo_min"
METHODS = ("nerf", "flying", "angelo")


def parse_scenes(text: str) -> list[int]:
    scenes: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = (int(value) for value in item.split("-", 1))
            scenes.extend(range(start, end + 1))
        else:
            scenes.append(int(item))
    return sorted(set(scenes))


def expected_frames(scene: int) -> int:
    path = (
        PREPARED_ROOT
        / f"scene_{scene:03d}/poses/transforms_test.json"
    )
    return len(json.loads(path.read_text(encoding="utf-8"))["frames"])


def complete_prediction_dir(path: Path, expected: int) -> bool:
    return (
        path.is_dir()
        and len(list(path.glob("test_*_conv.pt"))) >= expected
        and len(list(path.glob("test_*_depth.pt"))) >= expected
    )


def prediction_dir(method: str, scene: int) -> Path:
    expected = expected_frames(scene)
    if method == "nerf":
        if scene == 53:
            path = (
                NERF_SCENE053_ROOT
                / "spadis_scene_053_new_multipeak50k"
            )
        elif scene <= 49:
            path = (
                NERF_ROOT
                / "results_spadis_offsetcorrected50k"
                / f"spadis_scene_{scene:03d}_offsetcorrected50k"
            )
        else:
            path = (
                NERF_ROOT
                / "results_spadis_multipeak50k"
                / f"spadis_scene_{scene:03d}_new_multipeak50k"
            )
        if not complete_prediction_dir(path, expected):
            raise FileNotFoundError(f"Incomplete NeRF prediction directory: {path}")
        return path

    if method == "flying":
        if scene == 53:
            pattern = "spadis_scene053_split25_gt27_full50k_*"
        elif scene <= 49:
            pattern = f"spadis_scene{scene:03d}_offsetcorrected_full50k_*"
        else:
            pattern = f"spadis_scene{scene:03d}_full50k_*"
        candidates = [
            path
            for path in FLYING_RESULTS.glob(pattern)
            if (path / "radiance_field_50000.pth").is_file()
            and complete_prediction_dir(path, expected)
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No complete Flying prediction matching {pattern}"
            )
        return max(candidates, key=lambda path: path.stat().st_mtime_ns)

    if method == "angelo":
        candidates = [
            ANGELO_ROOT / f"front_test_exports_split25_gt27/scene_{scene:03d}",
            # Prefer explicitly re-exported predictions from the newer rerun
            # checkpoint when present.  The original scene_036 front export
            # was complete by file count but contained only zero tensors.
            ANGELO_ROOT / f"front_test_exports_rerun/scene_{scene:03d}",
            ANGELO_ROOT / f"front_test_exports_final/scene_{scene:03d}",
            (
                ANGELO_ROOT
                / "occlusion_exports_offsetcorrected_original50k"
                / f"scene_{scene:03d}/test"
            ),
            (
                ANGELO_ROOT
                / f"occlusion_exports_original50k/scene_{scene:03d}/front_test"
            ),
        ]
        complete = [
            path for path in candidates if complete_prediction_dir(path, expected)
        ]
        if not complete:
            raise FileNotFoundError(
                f"No complete Angelo front-test export for scene_{scene:03d}"
            )
        return complete[0]

    raise ValueError(method)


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
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--scenes", default="36-54")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-visualizations", type=int, default=0)
    args = parser.parse_args()

    method_root = OUTPUT_ROOT / args.method
    log_root = method_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    failures: list[dict] = []
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "4"
    environment["MKL_NUM_THREADS"] = "4"

    for scene in parse_scenes(args.scenes):
        scene_name = f"scene_{scene:03d}"
        output_dir = method_root / scene_name
        summary_path = output_dir / "summary.json"
        log_path = log_root / f"{scene_name}_manual_gt.log"
        try:
            prediction = prediction_dir(args.method, scene)
            if args.force or not summary_path.is_file():
                output_dir.mkdir(parents=True, exist_ok=True)
                intrinsics = (
                    "intrinsics_opencv_offsetminus_global2.npy"
                    if scene <= 49
                    else "intrinsics_opencv.npy"
                )
                command = [
                    sys.executable,
                    str(EVALUATOR),
                    "--scene",
                    str(scene),
                    "--pred-dir",
                    str(prediction),
                    "--split",
                    "test",
                    "--offset-mode",
                    "add",
                    "--intrinsics-basename",
                    intrinsics,
                    "--max-visualizations",
                    str(args.max_visualizations),
                    "--output-dir",
                    str(output_dir),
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
            if summary.get("frames_evaluated", 0) <= 0:
                raise RuntimeError("No annotated test frames evaluated")
            macro = summary.get("macro_frame_metrics", {})
            rows.append(
                {
                    "method": args.method,
                    "scene": scene_name,
                    "frames_in_split": summary.get("frames_in_split"),
                    "frames_evaluated": summary.get("frames_evaluated"),
                    "frames_skipped": summary.get("frames_skipped"),
                    "total_occ_pixels": summary.get("total_occ_pixels"),
                    "top2_occ_peak_recall_at3bin": macro.get(
                        "top2_occ_peak_recall_at3bin"
                    ),
                    "top2_occ_peak_recall_at5bin": macro.get(
                        "top2_occ_peak_recall_at5bin"
                    ),
                    "occ_peak_nearest_depth_mae_m": macro.get(
                        "occ_peak_nearest_depth_mae_m"
                    ),
                    "occ_peak_dominant_depth_mae_m": macro.get(
                        "occ_peak_dominant_depth_mae_m"
                    ),
                    "occ_window3_energy_ratio": macro.get(
                        "occ_window3_energy_ratio"
                    ),
                    "prediction_dir": str(prediction),
                    "intrinsics_path": summary.get("intrinsics_path"),
                }
            )
            write_csv(method_root / "scene036_054_summary.csv", rows)
            print(
                f"{args.method} {scene_name}: "
                f"{summary['frames_evaluated']}/{summary['frames_in_split']} "
                f"frames, occ_pixels={summary['total_occ_pixels']}",
                flush=True,
            )
        except Exception as error:
            failure = {
                "method": args.method,
                "scene": scene_name,
                "error": repr(error),
            }
            failures.append(failure)
            print(f"{args.method} {scene_name}: FAILED {error!r}", flush=True)

    write_csv(method_root / "scene036_054_summary.csv", rows)
    failure_path = method_root / "scene036_054_failures.csv"
    if failures:
        write_csv(failure_path, failures)
    elif failure_path.exists():
        failure_path.unlink()
    print(
        f"method={args.method} completed={len(rows)} failures={len(failures)}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
