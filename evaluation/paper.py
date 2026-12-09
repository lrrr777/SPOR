"""Main-table annotation, waveform, and intensity operations."""
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .kernels import BIN, top2_bins, point_metrics

EXPONENTS = (.35, .45, .55, .65, .75, .85, 1., 1.15, 1.35, 1.6, 1.9, 2.3, 2.8, 3.4)


def shifted_rows(raw_rows, shifts_m, chunk_size=2048):
    raw_rows = np.asarray(raw_rows, dtype=np.float32)
    shifts_m = np.asarray(shifts_m, dtype=np.float32)
    n, bins = raw_rows.shape
    output = np.zeros_like(raw_rows, dtype=np.float32)
    axis = np.arange(bins, dtype=np.float32)[None, :]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        source = axis - shifts_m[start:end, None] / float(BIN)
        lower = np.floor(source).astype(np.int32)
        upper = lower + 1
        fraction = source - lower
        valid_lower = (lower >= 0) & (lower < bins)
        valid_upper = (upper >= 0) & (upper < bins)
        rows = np.arange(end - start)[:, None]
        lo = raw_rows[start:end][rows, np.clip(lower, 0, bins - 1)] * valid_lower
        hi = raw_rows[start:end][rows, np.clip(upper, 0, bins - 1)] * valid_upper
        output[start:end] = lo * (1.0 - fraction) + hi * fraction
    return output


def normalize_waveforms(hist):
    hist = np.maximum(np.nan_to_num(hist, nan=0., posinf=0., neginf=0.), 0.).astype(np.float32, copy=False)
    energy = hist.sum(axis=1)
    valid = energy > 1e-12
    normalized = np.zeros_like(hist, dtype=np.float32)
    normalized[valid] = hist[valid] / energy[valid, None]
    return normalized, valid


def histogram_psnr(gt, pred):
    gt_norm, gt_valid = normalize_waveforms(gt)
    pred_norm, pred_valid = normalize_waveforms(pred)
    valid = gt_valid & pred_valid
    if not np.any(valid):
        return float('nan'), 0.
    mse = float(np.mean((gt_norm[valid] - pred_norm[valid]) ** 2))
    return float(-10. * np.log10(mse + 1e-12)), float(valid.mean())


def annotation_support(annotation, shift):
    target_bin = np.asarray(annotation['occluded_bin'], np.float32) + shift / BIN
    mask = np.asarray(annotation['occluded_mask']) > 0
    mask &= np.isfinite(shift) & (np.abs(shift) < 10.) & np.isfinite(target_bin) & (target_bin >= 1) & (target_bin < 671)
    return target_bin, np.flatnonzero(mask.reshape(-1))


def annotation_depth(hist, flat, target, shift, semantic, layer):
    bins, valid = top2_bins(hist, .05, 3.)
    distance = bins.astype(np.float32) * BIN
    raw_bin = np.rint((distance - shift.reshape(-1)[flat, None])/BIN).astype(np.int32)
    in_range = (raw_bin >= 0) & (raw_bin < semantic.shape[1])
    labels = semantic[flat[:, None], np.clip(raw_bin, 0, semantic.shape[1]-1)]
    rear = valid & np.isfinite(distance) & (distance > 0) & in_range & (labels.astype(np.int32) == layer.reshape(-1)[flat, None] + 1)
    predicted = np.where(rear, distance, np.inf).min(axis=1)
    common = rear.any(axis=1) & np.isfinite(predicted) & (predicted > 0)
    errors = np.abs(predicted[common] - target.reshape(-1)[flat][common])
    return dict(annotation_valid_pixels=len(flat), annotation_common_pixels=int(common.sum()),
                annotation_abs_error_sum=float(np.sum(errors)),
                depth_l1_ann=float(errors.mean()) if len(errors) else None,
                annotation_coverage=float(common.sum()/len(flat)))


def annotation_points(hist, target_bin, rays):
    # Legacy scenes001--035 point-set/recall convention: closest of significant Top2.
    # Preserve the unsorted argpartition tie order used by the original selector.
    from scipy.ndimage import gaussian_filter1d
    smooth = gaussian_filter1d(np.maximum(np.nan_to_num(hist, nan=0., posinf=0., neginf=0.), 0.), sigma=3., axis=-1, mode='nearest')
    peaks = np.zeros_like(smooth, dtype=bool)
    peaks[:, 1:-1] = (smooth[:, 1:-1] >= smooth[:, :-2]) & (smooth[:, 1:-1] >= smooth[:, 2:])
    maximum = smooth.max(axis=1, keepdims=True)
    peaks &= (smooth >= maximum*.05) & (maximum > 0)
    scores = np.where(peaks, smooth, -np.inf)
    bins = np.argpartition(scores, kth=scores.shape[1]-2, axis=1)[:, -2:]
    valid = np.isfinite(np.take_along_axis(scores, bins, axis=1))
    delta = np.abs(bins.astype(np.float32) - target_bin[:, None])
    delta[~valid] = np.inf
    choice = np.argmin(delta, axis=1)
    row = np.arange(len(target_bin))
    distance = delta[row, choice]
    selected = bins[row, choice].astype(np.float32)
    candidate = np.isfinite(distance)
    p = rays[candidate] * (selected[candidate]*BIN)[:, None]
    g = (rays * (target_bin*BIN)[:, None])[candidate]
    metrics = point_metrics(p, g)
    return dict(top2_r3=float(np.mean(distance <= 3.)), top2_r5=float(np.mean(distance <= 5.)),
                cd_l1=metrics['chamfer_l1_m'], fscore05=metrics['fscore_0p5m'],
                point_target_pixels=int(candidate.sum()))


def predicted_peak(path, method, index, step=50000):
    path = Path(path)
    compact = path.parent/f'it{step}-val-view{index}_metrics.npz'
    if method == 'angelo' and compact.is_file():
        with np.load(compact, allow_pickle=False) as z:
            image = torch.from_numpy(np.asarray(z['intensity_metric_pred'], np.float32))
    else:
        tensor = torch.load(path, map_location='cpu', weights_only=True).float()
        if tensor.is_sparse:
            tensor = tensor.to_dense()
        if tensor.ndim == 4:
            tensor = tensor[..., 0]
        if tensor.ndim != 3:
            raise ValueError(f'Unexpected prediction shape {tensor.shape}')
        image = tensor.amax(dim=-1)
    if tuple(image.shape) != (192, 256):
        image = F.interpolate(image[None, None], size=(192, 256), mode='bilinear', align_corners=False)[0, 0]
    return np.maximum(image.numpy(), 0.)


def fit_power_scale(gt_images, pred_images, masks):
    best = None
    for exponent in EXPONENTS:
        xs, ys = [], []
        for gt, pred, mask in zip(gt_images, pred_images, masks):
            if mask.any():
                xs.append(np.clip(pred[mask], 0., None).astype(np.float64)**exponent)
                ys.append(np.clip(gt[mask], 0., 1.).astype(np.float64))
        if not xs:
            return 1., 1., 0.
        x, y = np.concatenate(xs), np.concatenate(ys)
        denom = float(np.dot(x, x))
        scale = max(float(np.dot(x, y)/denom) if denom > 1e-12 else 1., 0.)
        losses = []
        for gt, pred, mask in zip(gt_images, pred_images, masks):
            if mask.any():
                calibrated = np.clip(scale*(np.clip(pred, 0., None)**exponent), 0., 1.)
                diff = np.clip(gt[mask], 0., 1.)**(1./2.2) - calibrated[mask]**(1./2.2)
                losses.append(float(np.mean(diff*diff)))
        loss = float(np.mean(losses)) if losses else float('inf')
        if best is None or loss < best[0]:
            best = loss, float(exponent), scale, 0.
    return best[1:]


def apply_calibration(image, params):
    if params is None:
        return image
    exponent, scale, bias = params
    return np.clip(scale*(np.clip(image, 0., None)**exponent)+bias, 0., 1.).astype(np.float32)


def scene_scale(images, masks):
    return max([1e-8]+[float(np.nanmax(image[mask])) for image, mask in zip(images, masks) if mask.any()])


def image_scores(gt, pred, mask, lpips_model):
    from skimage.metrics import structural_similarity
    gamma = lambda a: np.where(mask, np.clip(a, 0., 1.)**(1./2.2), 0.).astype(np.float32)
    gt, pred = gamma(gt), gamma(pred)
    diff = gt[mask]-pred[mask]
    psnr = -10.*math.log10(float(np.mean(diff*diff))+1e-12) if diff.size else float('nan')
    as_lpips = lambda a: torch.from_numpy(np.repeat(a[None, None], 3, axis=1))*2.-1.
    with torch.no_grad():
        lp = float(lpips_model(as_lpips(gt), as_lpips(pred)).item())
    return dict(psnr=psnr, ssim=float(structural_similarity(gt, pred, data_range=1.)), lpips=lp)
