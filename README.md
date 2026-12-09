# SPOR: three transient reconstruction baselines

Training and evaluation code for TransientNeRF (`nerf`), Flying with Photons
(`flying`), and TransientAngelo (`angelo`).

## 1. Install

Use Linux or WSL2 with Python 3.10 and an NVIDIA CUDA GPU. Follow
[INSTALL.md](docs/INSTALL.md) to create the baseline environments.
NeRF and Flying use nerfacc 0.5.3; Angelo uses nerfacc 0.3.3 in a separate environment.

Run commands from this repository's root, using the selected method's environment:

```bash
python tools/check_environment.py --method nerf --gpu 0 --require-gpu
python tools/check_configs.py
```

## 2. Place the dataset

Set `DATA` to the SPOR dataset directory. Keep the scene ZIP files compressed:

```text
SPOR/
  transients/scene_001.zip ... scene_054.zip
  annotations/scene_001.zip ... scene_054.zip
  scenes/scene_XXX/calibration/
  scenes/scene_XXX/poses/transforms_train.json
  scenes/scene_XXX/poses/transforms_test.json
  references/livox/scene_036/rear_world_voxel.npz ... scene_054/
  metadata/frames.csv
  metadata/scenes.csv
  metadata/dataset_version.json
  splits/paper-v2-livox-20261208/train.csv
  splits/paper-v2-livox-20261208/test.csv
```

Each transient ZIP contains `scenes/scene_XXX/transients/FRAME_ID.txt`.
The loader streams TXT files from the ZIP into a shared float32 CSR NPZ cache.
No manual TXT extraction or conversion is required.
See [DATASET.md](docs/DATASET.md) for archive contents and calibration files.

```bash
export DATA=/data/SPOR
export RUNS=/data/SPOR_runs
export CACHE=/data/SPOR_cache
export PREDS=/data/SPOR_predictions
python tools/validate_dataset.py --data-root "$DATA" --scenes 1
```

## 3. Train with the paper configuration

```bash
python tools/train.py --method nerf --scene 1 --data-root "$DATA" \
  --output-root "$RUNS" --cache-root "$CACHE" --gpu 0 --execute
```

Replace `nerf` with `flying` or `angelo` in that method's environment.
`--scene` accepts 1--54. The launcher reads the corresponding file in
`configs/METHOD/`, including its AABB, calibration, IRF, sampling, loss,
learning-rate, and seed settings. The paper profile retains the saved
50K-step checkpoint schedule. NeRF's `max_steps=50001` includes the zero-based
50000-step checkpoint; Flying and Angelo use their saved 50000-step settings.

To train all scenes for one method:

```bash
for scene in $(seq 1 54); do
  python tools/train.py --method nerf --scene "$scene" --data-root "$DATA" \
    --output-root "$RUNS" --cache-root "$CACHE" --gpu 0 --execute || break
done
```

Omit `--execute` to inspect a command without preparing data or starting training.
Resolved configurations and run records are saved under
`RUNS/resolved_configs/` and `RUNS/run_manifests/`.
Model files are saved under `RUNS/METHOD/scene_XXX/`.
Use a new output root to repeat an existing method/scene run.

## 4. Export test predictions

```bash
python tools/export.py --method nerf --scene 1 --data-root "$DATA" \
  --training-root "$RUNS" --step 50000 --prediction-root "$PREDS" \
  --cache-root "$CACHE" --gpu 0 --execute
```

Run the command for each trained method/scene. The exporter finds its checkpoint,
loads it, and renders the released held-out test poses without optimizer updates.
To select a checkpoint directly, replace `--training-root` with
`--checkpoint /path/to/checkpoint`: use an Angelo `.ckpt` file or a NeRF/Flying
directory containing `radiance_field_50000.pth` and `occupancy_grid_50000.pth`.

Predictions are written to:

```text
SPOR_predictions/METHOD/scene_XXX/test_INDEX_conv.pt
SPOR_predictions/METHOD/scene_XXX/export_manifest.json
```

`INDEX` is the zero-based index in the released test split.
`--ray-chunk 64` selects smaller inference chunks. Use a new prediction root
when repeating an export.

## 5. Evaluate

Install [environments/evaluation_cpu.txt](environments/evaluation_cpu.txt) in an
evaluation environment and run:

```bash
python tools/evaluate.py --data-root "$DATA" --prediction-root "$PREDS" \
  --cache-root "$CACHE" --output /data/SPOR_scores
```

The evaluator extracts the required annotation files and writes:

- `per_frame.csv`: individual held-out-view metrics;
- `per_scene.csv`: scene summaries;
- `main_table.csv`: the two scene-subset summaries;
- `PROTOCOL.json`: evaluation settings;
- `flying_intensity_coefficients.csv`: intensity-transform parameters.

Select a subset with `--scenes 1 36 54 --methods nerf flying angelo`.
Use `--metrics geometry` to compute depth, support, point-set, and peak-recall
metrics without intensity or waveform evaluation. Evaluation outputs must use
a new directory. Definitions are in [METRICS.md](docs/METRICS.md).

To evaluate only the six Livox-reference columns for scenes 036--054:

```bash
python tools/prepare_data.py --data-root "$DATA" --scenes 36 --annotations-only
python tools/evaluate_livox.py --data-root "$DATA" --prediction-root "$PREDS" \
  --output /data/SPOR_livox_scores --scenes 36
```

## 6. Run a short hardware test

```bash
python tools/smoke_test.py --method nerf --scene 1 --data-root "$DATA" \
  --cache-root "$CACHE" --output /data/SPOR_smoke_nerf \
  --steps 20 --ray-batch 32 --ray-chunk 64 --gpu 0
```

Run each method sequentially in its environment. This uses a separate smoke
profile, trains briefly, exports one held-out view, and saves `SMOKE_REPORT.json`.
The files in `configs/` remain unchanged. Formal training uses the paper profile
in Section 3.

## 7. Run code and reference checks

```bash
python -m unittest discover -s tests -v
python tools/check_configs.py
python tools/reaggregate_saved_scores.py
python tools/verify_release.py
```

`reference/expected_table.json` contains the paper's three transient rows.
`reaggregate_saved_scores.py` aggregates the accompanying saved metric records;
`evaluate.py` computes metrics from exported predictions and dataset inputs.

## License

Original SPOR contributions use CC BY-NC-SA 4.0. Upstream baseline licenses
are retained in `LICENSES/`; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
