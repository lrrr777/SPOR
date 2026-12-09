import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import h5py
import os
import scipy
from skimage.metrics import structural_similarity as ssim
import lpips
from scipy.ndimage import correlate1d

def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _to_lpips_input(img_01):
    img_rgb = np.repeat(img_01[..., None], 3, axis=2).astype(np.float32)
    ten = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
    ten = ten * 2.0 - 1.0
    return ten

class WeightedLoss(nn.Module):
    @property
    def func(self):
        raise NotImplementedError

    def forward(self, inputs, targets, weight=None, reduction='mean'):
        assert reduction in ['none', 'sum', 'mean', 'valid_mean']
        loss = self.func(inputs, targets, reduction='none')
        if weight is not None:
            while weight.ndim < inputs.ndim:
                weight = weight[..., None]
            loss *= weight.float()
        if reduction == 'none':
            return loss
        elif reduction == 'sum':
            return loss.sum()
        elif reduction == 'mean':
            return loss.mean()
        elif reduction == 'valid_mean':
            return loss.sum() / weight.float().sum()

class MSELoss(WeightedLoss):
    @property
    def func(self):
        return F.mse_loss

class L1Loss(WeightedLoss):
    @property
    def func(self):
        return F.l1_loss

class PSNR(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, inputs, targets, valid_mask=None, reduction='mean'):
        gt = _to_numpy(targets).astype(np.float64)
        pred = _to_numpy(inputs).astype(np.float64)

        if valid_mask is not None:
            mask = _to_numpy(valid_mask).astype(bool)
            if gt.ndim == 3:
                if not np.any(mask):
                    return float("nan")
                gt_eval = gt[mask]
                pred_eval = pred[mask]
            else:
                if not np.any(mask):
                    return float("nan")
                gt_eval = gt[mask]
                pred_eval = pred[mask]
        else:
            gt_eval = gt.reshape(-1)
            pred_eval = pred.reshape(-1)

        if gt_eval.size == 0:
            return float("nan")

        mse = np.mean((gt_eval - pred_eval) ** 2)
        max_val = max(float(np.max(gt_eval)), float(np.max(pred_eval)), 1e-8)
        return float(20.0 * np.log10(max_val / np.sqrt(mse + 1e-12)))
        
class L1_depth(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, inputs, targets, valid_mask=None):
        error_gt_rnd = np.abs(np.asarray(inputs) - np.asarray(targets))
        if valid_mask is None:
            return float(error_gt_rnd.mean())
        m = np.asarray(valid_mask, dtype=bool)
        if not np.any(m):
            return float("nan")
        return float(error_gt_rnd[m].mean())
    
class MSE_depth(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, inputs, targets, valid_mask=None):
        error_gt_rnd = np.abs(np.asarray(inputs) - np.asarray(targets))**2
        if valid_mask is None:
            return float(error_gt_rnd.mean())
        m = np.asarray(valid_mask, dtype=bool)
        if not np.any(m):
            return float("nan")
        return float(error_gt_rnd[m].mean())

class SSIM(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, inputs, targets, valid_mask=None):
        gt_hist = _to_numpy(targets).astype(np.float32)
        pred_hist = _to_numpy(inputs).astype(np.float32)

        if gt_hist.ndim == 4 and gt_hist.shape[-1] == 3:
            gt_hist = gt_hist[..., 0]
            pred_hist = pred_hist[..., 0]

        gt_intensity = gt_hist.sum(axis=-1)
        pred_intensity = pred_hist.sum(axis=-1)

        if valid_mask is None:
            valid_mask = np.ones_like(gt_intensity, dtype=bool)
        else:
            valid_mask = _to_numpy(valid_mask).astype(bool)

        signal_mask = gt_intensity > 0
        metric_mask = valid_mask & signal_mask

        if np.any(metric_mask):
            scale_int = max(float(np.max(gt_intensity[metric_mask])), float(np.max(pred_intensity[metric_mask])), 1e-8)
        else:
            scale_int = max(float(np.max(gt_intensity)), float(np.max(pred_intensity)), 1e-8)

        gt_intensity_01 = np.clip(gt_intensity / scale_int, 0.0, 1.0)
        pred_intensity_01 = np.clip(pred_intensity / scale_int, 0.0, 1.0)

        gt_intensity_eval = gt_intensity_01.copy()
        pred_intensity_eval = pred_intensity_01.copy()
        gt_intensity_eval[~metric_mask] = 0.0
        pred_intensity_eval[~metric_mask] = 0.0

        val = ssim(gt_intensity_eval, pred_intensity_eval, data_range=1.0)
        return float(val)

class LPIPS(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn_vgg = lpips.LPIPS(net='vgg').eval().cuda()
        
    def forward(self, inputs, targets, valid_mask=None):
        gt_hist = _to_numpy(targets).astype(np.float32)
        pred_hist = _to_numpy(inputs).astype(np.float32)

        if gt_hist.ndim == 4 and gt_hist.shape[-1] == 3:
            gt_hist = gt_hist[..., 0]
            pred_hist = pred_hist[..., 0]

        gt_intensity = gt_hist.sum(axis=-1)
        pred_intensity = pred_hist.sum(axis=-1)

        if valid_mask is None:
            valid_mask = np.ones_like(gt_intensity, dtype=bool)
        else:
            valid_mask = _to_numpy(valid_mask).astype(bool)

        signal_mask = gt_intensity > 0
        metric_mask = valid_mask & signal_mask

        if np.any(metric_mask):
            scale_int = max(float(np.max(gt_intensity[metric_mask])), float(np.max(pred_intensity[metric_mask])), 1e-8)
        else:
            scale_int = max(float(np.max(gt_intensity)), float(np.max(pred_intensity)), 1e-8)

        gt_intensity_01 = np.clip(gt_intensity / scale_int, 0.0, 1.0)
        pred_intensity_01 = np.clip(pred_intensity / scale_int, 0.0, 1.0)

        gt_intensity_eval = gt_intensity_01.copy()
        pred_intensity_eval = pred_intensity_01.copy()
        gt_intensity_eval[~metric_mask] = 0.0
        pred_intensity_eval[~metric_mask] = 0.0

        gt_lpips = _to_lpips_input(gt_intensity_eval).cuda()
        pred_lpips = _to_lpips_input(pred_intensity_eval).cuda()

        with torch.no_grad():
            value = self.loss_fn_vgg(gt_lpips, pred_lpips)
        
        return float(value.detach().cpu().item())
    
class KL_DIV(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, inputs, targets, mask):
        rgb_norm = inputs / (inputs.sum(-2)[:, :, None, :] + 1e-10)
        pixels_norm = targets / (targets.sum(-2)[:, :, None, :] + 1e-10)
        kl_div = (pixels_norm * np.log(pixels_norm / (rgb_norm + 1e-19) + 1e-10)).sum((-1, -2))
        kl_div = kl_div[mask].mean()
        return kl_div

class TransientIOU(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, inputs, targets):
        intersection = np.minimum(inputs, targets)
        union = np.maximum(inputs, targets)
        iou = np.sum(intersection) / np.sum(union)
        return iou

def binary_cross_entropy(input, target):
    """
    F.binary_cross_entropy is not numerically stable in mixed-precision training.
    """
    return -(target * torch.log(input) + (1 - target) * torch.log(1 - input)).mean()

def get_gt_depth(frame, camtoworld, depth_folder):
    '''Loads the test_00i_depth_gt.npy file from positions[frame]. So if positions[frame] contains r_0, r_1, r_2, then get_gt_depth will load test_000_depth_gt.npy, test_001_depth_gt.npy, test_002_depth_gt.npy'''
    #In the two_views/test folder
    number = int(frame["file_path"].split("_")[-1]) #loads the corresponding test_00<number>_depth_gt.npy
    ax_flip = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]) #(4,4)
    try:
        fname = os.path.join(depth_folder, f"test_{number:03d}_depth_gt" + ".npy")
        pos3d = np.load(fname) #(512,512,3)
    except:
        fname = os.path.join(depth_folder, f"test_{number:03d}_depth_gt" + ".h5")
        pos3d = read_h5(fname)
    cam_pos = (ax_flip @ camtoworld)[:3, -1] #(3,)
    depth = np.sqrt(((pos3d - cam_pos[None, None, :]) ** 2).sum(-1)) #(512,512)
    return depth 

def get_depth_from_transient(transient, exposure_time, tfilter_sigma, mask=None):
    '''
    Get ground truth depth from transient by computing the correlation between the filter and the first channel of the transient  
    '''
    transient = transient[..., 0] #(n_rays,n_bins)
    f = lambda x: np.exp(-x**2/(2*tfilter_sigma**2)) - np.exp(-8)
    filter = np.arange(-4*tfilter_sigma+1, 4*tfilter_sigma, 1)
    filter = f(filter) #(8*tfilter_sigma,)
    bin_numbers, vals = log_matched_filter(transient, filter)
    depths = bins_to_depth_mitsuba(bin_numbers=bin_numbers, exposure_time=exposure_time)
    if mask is not None:
        depths[mask.reshape(-1,1)==0] = 0
    return depths

def bins_to_depth_mitsuba(bin_numbers, exposure_time):
    times = bin_numbers*exposure_time
    times= times/2
    return times 

def get_depth_from_transient_captured(transient, laser, mask=None):
    lm = correlate1d(transient[..., 0], laser, axis=-1)
    exr_depth = np.argmax(lm, axis=-1)
    exr_depth = (exr_depth*2*299792458*4e-12)/2 #speed of light plus two times travel distance

    if mask is not None:
        exr_depth[mask==0] = 0  
    return exr_depth    

def log_matched_filter(transient, filter):
    transient_shape = transient.shape
    transient = transient.reshape(-1, transient_shape[-1])
    corr = scipy.signal.correlate(transient, filter[:, None], mode="same")
    corr = torch.from_numpy(corr) 
    vals, argmax_bin = torch.max(corr, -1, keepdim=True)
    # argmax_bin = np.argmax(corr, axis=-1, keepdims=True)
    # values = corr[:, argmax_bin.squeeze()]
    if transient_shape[0] == transient_shape[1]:
        argmax_bin = argmax_bin.reshape(transient_shape[0], transient_shape[1])
        vals = vals.reshape(transient_shape[0], transient_shape[1])
    return argmax_bin.numpy(), vals.numpy()

def read_h5(path):
    with h5py.File(path, 'r') as f:
        frames = np.array(f['data'])
    return frames