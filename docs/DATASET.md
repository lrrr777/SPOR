# Dataset layout used by the code

The dataset root follows the SPOR scene-ZIP layout. The selected front-view
benchmark contains 1,280 frames: 653 training frames and 627 test frames.
Use the provided split and pose files without renumbering frames.

| Input | Dataset-relative path |
| --- | --- |
| Histogram archive | `transients/scene_XXX.zip` |
| Histogram member | `scenes/scene_XXX/transients/FRAME_ID.txt` |
| Annotation archive | `annotations/scene_XXX.zip` |
| Annotation members | `scenes/scene_XXX/annotations/FRAME_ID_recon_gt.npz`, `FRAME_ID_semantic.npy`, `FRAME_ID_semantic_meta.json` |
| Numeric calibration | `scenes/scene_XXX/calibration/intrinsics_numeric.npz` |
| Calibration metadata | `scenes/scene_XXX/calibration/metadata.json` |
| Pinhole loader parameters | `scenes/scene_XXX/calibration/pinhole_loader_parameters.json` |
| IRF and offset mask | `scenes/scene_XXX/calibration/IRF.csv`, `offset.txt` |
| Train/test poses | `scenes/scene_XXX/poses/transforms_train.json`, `transforms_test.json` |
| Rear Livox reference | `references/livox/scene_XXX/rear_world_voxel.npz`, scenes 036--054 |
| Frame manifest | `metadata/frames.csv` |
| Scene manifest | `metadata/scenes.csv` |
| Version information | `metadata/dataset_version.json` |

Histogram TXT files contain 49,152 rows by 672 columns, representing
192x256 pixels and 672 temporal bins. Counts are parsed as nonnegative,
finite float32 values. The bin duration is 750 ps.

The TXT-to-NPZ cache stores the same unshifted counts as SciPy CSR matrices.
Conversion does not normalize, clip, gamma-transform, or apply temporal shifts.
The baseline loaders subsequently apply their saved calibration and input
processing. All three methods share the count cache.

Numeric calibration is loaded without pickle. Runtime preparation builds
local legacy loader files and points their train/test JSON files at cached
counts. Camera-to-world matrices are retained from the released poses.

Raw Livox data can accompany the release at:

```text
raw/livox/scene_XXX.zip
raw/livox/scene_XXX_poses.json
raw/livox/calibration/scene_XXX/spl_livox_extrinsics.json
```

Training does not read raw Livox scans or rear references. Geometry evaluation
for scenes 036--054 reads the supplied fused rear-Livox reference caches.
