SPOR data layout
================

Preferred original-data profile: raw-txt-scene-zip-v1
---------------------------------------------------

Each scene has one ``transients/scene_XXX.zip`` (Deflate, ZIP64 enabled).
It directly contains original TXT bytes at
``scenes/scene_XXX/transients/FRAME_ID.txt``; no .txt.gz is nested inside ZIP.
The per-frame manifest stores:

* histogram_archive: transients/scene_XXX.zip
* histogram_path: scenes/scene_XXX/transients/FRAME_ID.txt (logical member path)
* payload_format: txt-in-scene-zip
* member_sha256/source_txt_sha256: SHA256 of the uncompressed original TXT bytes
* archive_sha256: SHA256 of the complete ZIP container

The logical member path need not exist as an extracted file. Poses retain exact
matrices/frame order and use that logical path; the adapter resolves it via the
manifest rather than asking users to modify JSON paths.

The training adapter streams one ZIP member at a time with float32 and
converts to compressed SciPy CSR NPZ in a separate shared cache. No unpacked
TXT copy, shift, gamma, normalization, bin selection, or peak removal occurs
at this stage. Historical loaders perform their own original processing.
The core input shape is (192*256,672); silent transpose/truncation/padding is
not permitted. Missing/negative/nonfinite inputs are reported for inspection.

Use ``tools/download_data.py`` to fetch selected scene data/metadata, then
``tools/train.py`` for automatic preparation. The data directory may be
read-only when all required payloads are already downloaded. ``--cache-root``
selects where converted counts are stored. Original raw compression is
byte-lossless; float32 is the historical training input representation.

Optional original Livox scans are separate from the fused reference caches:
``raw/livox/scene_XXX.zip`` preserves original scans, columns, and bytes.
Published schema/pose/extrinsic records must identify units, axes, transforms,
front/rear role, and scan association evidence, without guessed correspondence.

Legacy per-frame .txt.gz and preconverted NPZ/ZIP profiles remain supported,
but must not be mixed with scene ZIP in the same staging directory. The rest
of this document describes the preconverted NPZ/ZIP profile specifically.

Downloadable packages
---------------------

::

  SPOR/
    metadata_and_calibration.zip  # all scenes; training splits/poses/calibration
    transients/scene_001.zip      # front counts, separately downloadable per scene
    transients/scene_002.zip
    ...
    annotations/scene_001.zip     # evaluation labels; not training inputs
    ...
    references/livox/scene_036/rear_world_voxel.npz
    ...
    checksums/

Extract metadata_and_calibration.zip once into SPOR/. Keep the transient ZIPs
in the shown directory: the training command unpacks missing selected-scene
histograms automatically. Alternatively extract all ZIPs manually into SPOR/.
Existing data files are never replaced by the preparation helper.

Extracted layout
----------------

::

  SPOR/
    metadata/{frames.csv,scenes.csv,dataset_version.json,missing_annotations.csv}
    splits/paper-v2-livox-20261208/{train.csv,test.csv}
    scenes/scene_001/
      transients/FRAME_ID.npz
      poses/{transforms_train.json,transforms_test.json}
      calibration/{intrinsics_numeric.npz,metadata.json,IRF.csv,offset.txt,...}
      annotations/FRAME_ID_recon_gt.npz
      annotations/FRAME_ID_semantic.npy
    references/livox/scene_036/{rear_world_voxel.npz,provenance.json}

The paths are relative to the single dataset root. Do not rename frame IDs or
enumerate splits again; the same manifests are shared by all three methods.
Front histograms are unshifted float32 SciPy CSR NPZ matrices of shape
(192*256,672), pixel-major, height-first. Load with scipy.sparse.load_npz,
then reshape to (192,256,672) if a dense array is needed. The preserved loader
applies calibration/normalization; do not preapply shifts or gamma correction.

Calibration provides the exact ray and effective shift arrays. IRF.csv and the
offset validity file are used by the frozen loaders. The runtime adapter
creates trusted legacy NPY files and paths automatically outside the dataset.
No reconstruction target, annotation interval, or Livox GT is required by
these training loaders. Annotation/GT data is downloaded separately for
evaluation only. Missing recon annotations remain explicitly missing.

Version paper-v2-livox-20261208 contains 1,280 front frames: 653 train and 627
test across 54 scenes. The older 1,285-frame conversion pool contains five
additional old scene053 front frames. Reference files are never train views.

Minimal training download for scene001:

* metadata_and_calibration.zip
* transients/scene_001.zip

For held-out intensity/geometry evaluation, also obtain that scene's annotation
archive and, for scenes036--054 revised geometry, its Livox reference directory.
Native SPL XYZ/raw TXT/raw Livox exports may be published as optional separate
acquisition archives; users do not need them to run these three training loaders.
