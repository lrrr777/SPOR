HISTORICAL REFERENCE SOURCES -- NOT PORTABLE COMMAND-LINE ENTRY POINTS

These are retained metric implementations used to trace historical table cells.
They contain historical paths and several distinct, incompatible protocols.
Do not run an arbitrary script here and assume it produces every main-table column.

Portable revised Livox metrics: tools/evaluate_livox.py
Saved-score numeric check: tools/reaggregate_saved_scores.py
Exact protocol map: reference/protocols.json and README.rst

In particular, the legacy annotation point-set evaluation uses a different target
support and no voxel downsampling. Revised Livox geometry uses all valid projected
targets and 0.05-m voxel downsampling. Neither protocol may silently substitute for
the other. Hist.PSNR, peak recall, intensity, and annotation Depth have their own
mask/normalization definitions.
