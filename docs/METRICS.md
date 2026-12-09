# Main-table evaluation

`tools/evaluate.py` reads exported predictions and the released measurements,
calibration, poses, annotations, and rear-Livox caches. It computes metrics
without reading the saved score tables. `reference/expected_table.json` and
`reference/evidence/` provide the paper table and its saved score records.

## Range and peaks

The calibrated radial range of raw bin `b` is
`b * 0.11242217175 + shift` metres. Predicted histograms use the calibrated
range axis. Semantic lookup converts predicted range back to raw-bin indices
with `round((range - shift) / 0.11242217175)`.

Peak extraction applies temporal Gaussian smoothing with sigma 3 bins,
identifies local maxima, retains peaks at least 5% of the largest smoothed
value, and takes the strongest two. An all-zero waveform has no valid peak.
Peak and geometric evaluation use each method's native exported waveform.

## Scenes 001--035

Annotation Depth L1 and Coverage select the nearest valid Top-2 prediction
whose raw-bin semantic label equals the annotated rear layer. Depth L1 is
radial absolute error on common valid target/prediction pixels. Coverage is
the number of common pixels divided by the number of valid annotated target
pixels. The subset summaries pool these pixel counts and error sums.
The annotation target range for these two subset-A columns is 0.1--30 m.

The annotation point-set and peak-recall columns follow their retained
main-table implementation. For each valid annotated target pixel, the Top-2
candidate nearest its calibrated target bin defines the prediction used for
point-set comparison. The point-set target contains candidate-valid pixels;
point sets remain in camera coordinates without voxel downsampling. Top-2
R@3/R@5 use all valid target pixels, including misses. Metrics are averaged
within scenes and then across scenes.

## Scenes 036--054

The geometric target is the rear-Livox world cloud projected into each test
camera using the full matrix inverse of its camera-to-world pose. Projection
uses calibrated unit-ray directions, the annotation occlusion mask, and the
rear semantic layer; a z-buffer retains the nearest eligible rear point.
No rear SPL XYZ is used for these geometric columns.

Depth L1 and Coverage use common valid target/prediction pixels. Prediction
selection uses the nearest valid semantic rear peak, without matching a peak
to target depth. CD-L1 and F@0.5 compare predicted points with the full valid
projected target set after independent 0.05 m voxel downsampling. No ICP is
applied. Top-2 R@3/R@5 compare candidate peak locations to projected Livox
radial target bins. Annotation Depth L1 remains an annotation-reference
diagnostic, separate from projected-GT Depth L1.

Scores are averaged over valid frames within a scene and then equally over
valid scenes. Empty predictions have zero Coverage and F-score; Depth and CD
are undefined. Missing reconstruction labels and empty projected target sets
are logged in the per-frame output. CD-L1 is half the sum of the two mean
Euclidean nearest-neighbor distances; F-score uses a 0.5 m threshold.

## Waveform PSNR

Histogram PSNR compares predicted waveforms with front-view SPL measurements
at valid annotated occlusion pixels. Measured waveforms receive the calibrated
temporal shift. Each waveform is separately normalized to unit temporal area.
Only pairs with nonzero waveform energy enter PSNR. Flying's retained waveform
PSNR convention applies `prediction**2.2` before unit-area normalization.
This transform is not applied to peak or geometry metrics.

## Intensity PSNR, SSIM, and LPIPS

The reference is the temporal peak of the shifted front measurement, divided
by the scene's training-set histogram maximum and clipped to [0,1]. Valid
pixels use `offset <= 10` and a measured peak of at least 100 counts. Prediction
peaks are clipped to [0,1] in the baseline output scale; target and prediction
are not independently rescaled by their test-set maxima. Angelo uses the full-precision peak images
stored alongside its histogram exports. Display gamma is 1/2.2. PSNR uses
valid pixels; SSIM and VGG LPIPS use the full canvas with invalid pixels zeroed.

Flying's main-table intensity protocol includes a per-scene power/scale
transform fitted on held-out test GT intensity images. The exponent grid is
`0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1, 1.15, 1.35, 1.6, 1.9, 2.3, 2.8, 3.4`.
For each exponent, a nonnegative least-squares scale is fitted with zero bias.
The exponent is selected by mean per-frame gamma-domain squared error.
`--flying-intensity fit` executes this protocol and records its parameters;
`saved` uses the 54 supplied test-GT-fitted parameter triples; `none` omits
the transform. The default is `fit`. Other methods do not use this transform.
Intensity scores are averaged within scenes and then across scenes.
