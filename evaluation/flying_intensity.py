"""Explicit application of saved test-GT-fitted paper-compat intensity transforms."""
import csv
from pathlib import Path

import numpy as np


def apply_saved_test_fitted_transform(image, scene, coefficient_csv=None):
    """Apply the frozen calibration stage, NOT an end-to-end intensity evaluator.

    Input must already have the historical predicted-intensity preprocessing.
    The coefficients were fitted to test GT. No GT is read or fitted here.
    """
    if not 1 <= int(scene) <= 54:
        raise ValueError('Scene must be in 1..54')
    path = Path(coefficient_csv) if coefficient_csv else Path(__file__).resolve().parents[1]/'reference/flying_test_fitted_intensity_calibration.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        matches = [r for r in csv.DictReader(f) if int(r['scene']) == int(scene)]
    if len(matches) != 1:
        raise ValueError('Expected one frozen fitted coefficient triple per scene')
    row = matches[0]
    if row['flying_calibration'] != 'scene_power_scale':
        raise ValueError('Unexpected fitting mode')
    exponent, scale, bias = (float(row[k]) for k in ('calibration_exponent','calibration_scale','calibration_bias'))
    return np.clip(scale * np.clip(image, 0.0, None)**exponent + bias, 0.0, 1.0).astype(np.float32)
