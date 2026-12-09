SPOR: three transient baselines, paper-aligned release candidate
==============================================================

Release target: ``paper-v2-livox-20261208``. Only TransientNeRF (``nerf``),
TransientAngelo (``angelo``), and Flying with Photons (``flying``) are included.
The target table is ``reference/expected_table.json``, NOT the older SPL-reference
table. Original project folders are not modified by this release candidate.

Verification levels
-------------------

* ``tools/reaggregate_saved_scores.py`` recomputes all 63 applicable table cells
  from saved per-view/per-scene metric records. This is an aggregation check,
  not a claim that new training or inference reproduced those cells.
* ``tools/evaluate_livox.py`` is a portable CPU evaluator for six revised
  scenes036--054 metrics, starting from prediction tensors and released Livox
  caches, calibration, poses, and annotations. It does not read saved scores.
* All 162 scene configurations are parsed without CUDA by
  ``tools/check_configs.py``. This verifies serialization and command arguments,
  not convergence, GPU kernels, checkpoint export lineage, or training randomness.
* Fresh training, all historical intensity preprocessing, and checkpoint-to-export
  replay have NOT been certified end to end in a clean environment. Do not
  advertise guaranteed reproduction of four decimal places from fresh training.

The local check completed all 19 Livox scenes: 675 method/view records, 663
valid and 12 skipped. All 3,978 valid per-view metric comparisons equal the
frozen run exactly, and all 18 aggregate table cells match to four decimals.
See ``reference/LOCAL_VERIFICATION.json`` and ``reference/TABLE_LINEAGE.csv``.
The other 45 cells are currently certified at saved-score aggregation level,
with their historical implementation sources retained for further replay.

Directory map
-------------

::

  vendor/                    # source snapshots of the three baseline adaptations
  configs/{nerf,angelo,flying}/
                             # 54 scene-specific saved effective settings each
  manifests/training_runs.csv # per-scene configuration and provenance status
  evaluation/kernels.py      # frozen mathematical kernels
  evaluation/reference_implementations/
                             # historical sources; NOT portable CLI entry points
  reference/expected_table.json
  reference/evidence/        # saved score evidence for aggregation checks
  reference/flying_test_fitted_intensity_calibration.csv
  environments/              # requirements and installed-version snapshots
  LICENSES/                  # retained upstream notices; see licensing below
  tools/                     # explicit, portable orchestration

Protocol map: do not interchange targets or support
-------------------------------------------------

Scenes001--035 use annotation-derived targets. The retained CD/F implementation
selects the Top2 candidate nearest the annotation target, compares camera-space
point sets without voxel downsampling, and limits the target set to pixels with
valid peak candidates. Annotation Depth/Coverage instead use semantic rear-layer
selection and pooled-pixel conditional aggregation. These are different metric
definitions retained for paper compatibility, not one newly unified protocol.

Scenes036--054 revised geometry and peak recall use rear-Livox geometry ONLY.
The released fused world cache is projected with the actual inverse front pose.
The annotation mask and annotated rear semantic layer select eligible targets.
For geometry, predictions are selected from Top2 peaks in the saved output
domain using the rear layer, without choosing the peak closest to the GT depth.
Depth is radial MAE on common valid pixels; Coverage is common/target pixels.
CD/F compare predictions against ALL valid projected target pixels after separate
0.05-m voxel downsampling, without ICP. Per-view scores are averaged within each
scene, then equally across valid scenes, separately for each metric. Empty
prediction: Coverage=F=0, Depth/CD undefined. Missing annotations or empty target
support are skipped and logged, not silently fabricated.

Livox Top2 R@3/R@5 use any valid Top2 peak within 3/5 calibrated bins of the
projected Livox radial target; no rear-layer filtering is applied to the candidate
peaks for recall. Zero waveforms are misses. The projected target already uses
the annotation mask/layer. Thus this is not annotation-free target evaluation.

DepthAnn in scenes036--054 remains an annotation diagnostic. Hist.PSNR compares
front measured SPL waveforms with predictions after separate unit-area
normalization; rear geometry does not provide a measured waveform. Neither
column should be described as a Livox waveform measurement.

Flying intensity disclosure
--------------------------

The Flying intensity row is ``paper-compat, test-GT-fitted``. A power/scale
transform is fitted per scene using test GT. The exact 54 saved coefficients,
formula, and fitting procedure are disclosed in
``reference/FLYING_INTENSITY_DISCLOSURE.txt``. This is NOT unfitted intensity
accuracy or training-only calibration. Keep this label with released tables.

Flying's historical Hist.PSNR convention applies ``prediction**2.2`` before
waveform normalization. Peak/geometry evaluation uses saved output as-is.
Do not interpret this compatibility convention as validated physical gamma
inversion, or silently use it for the other metrics.

Data and CPU evaluation
-----------------------

The dataset root is separate from this code repository. Extract scene ZIPs into
that root, preserving ``scenes/scene_XXX/...``. The selected benchmark contains
1,280 front frames (653 train, 627 test); 1,285 refers to the older converted
pool before exclusion of five old scene053 front frames. Six frames lack
``recon_gt.npz`` and are explicitly listed in dataset metadata.

Install the CPU evaluation requirements in a separate environment. The recorded
local environment used PyTorch 2.7.1+cu128 but the evaluator uses CPU only::

  pip install -r environments/evaluation_cpu.txt
  python tools/check_configs.py
  python tools/reaggregate_saved_scores.py --output aggregation_check.json
  python tools/verify_release.py

Prediction layout is ``PRED_ROOT/METHOD/scene_XXX/test_INDEX_conv.pt`` where
INDEX is the zero-based position in the released test split. An optional CSV
manifest can supply ``method,scene,test_index,available_prediction`` instead::

  python tools/evaluate_livox.py --data-root /path/to/SPOR \
    --prediction-root /path/to/predictions --output /path/to/new_eval

For a smoke test, add ``--scenes 36 50 53 54 --max-views 1``. Partial runs are
not benchmark summaries. Existing output directories are rejected. Main outputs
are ``per_frame.csv``, ``per_scene.csv``, ``aggregate.csv``, and ``PROTOCOL.json``.
This command computes six Livox metrics, not intensity/Hist.PSNR/DepthAnn.

Runtime preparation and training
-------------------------------

Public calibration is numeric NPZ without pickle. A local adapter creates
trusted legacy NPY dictionaries for the frozen loaders. Counts are unshifted
float32 sparse CSR NPZ, with no additional shift, gamma, clipping, or fitted
radiometry. Calibration/IRF/AABB and loss settings are not reestimated::

  python tools/prepare_runtime.py --data-root /path/to/SPOR \
    --runtime-root /path/to/runtime --scene 53
  python tools/train.py --method nerf --scene 53 --data-root /path/to/SPOR \
    --runtime-root /path/to/runtime --output-root /path/to/new_training \
    --gpu 0 --cuda-arch 86

The second command is DRY RUN by default. Append ``--execute`` to start training
in a correctly built baseline environment. ``86`` is the RTX3080 profile and
``120`` is the RTX5090 profile. The launcher checks the actual device capability.
Use separate environments for baseline dependencies; installed snapshots are
NOT certified historical lockfiles. No training is launched by preparation,
config checking, data packing, or CPU evaluation.

Config sources for NeRF/Flying are saved ``params_full.txt``, not stale template
``params.txt``. Scene053 uses 25 front views (13 train/12 test). Angelo scene036
and scene053 use the identified corrected-run configs. Remaining source snapshots
are candidates without a per-run historical commit/export hash-chain certificate.
Config conversion adapts paths/device binding and faithfully serializes null
options and nested plotting lists; original numerical training settings remain.

Exact model replay should ship versioned selected checkpoints and a verified
export command per method. Checkpoints are NOT in this candidate. Load only
trusted checkpoints: legacy Angelo/Lightning checkpoints may require pickle.

Publication checklist
---------------------

* Choose dataset and SPOR-added-code licenses; retain each upstream notice.
  No blanket license is assigned by this candidate.
* Complete clean-environment checkpoint/export/intensity replay before promising
  end-to-end paper reproduction. Saved-score agreement is not sufficient.
* The other four main-table baselines have NOT been reevaluated with this revised
  Livox protocol. Do not present their old SPL-reference rows as a uniform Livox
  ranking with these three revised methods.
* Keep local ``private_audit`` and ``build_release.py`` OUTSIDE public uploads.
  Do not upload arbitrary experiment folders, machine/account state, or deleted
  raw-data placeholders. Dataset payload archives and model weights are separate.
* Upload only after author review. No repository or public upload was created.
