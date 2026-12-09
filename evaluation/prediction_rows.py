"""Read frozen tensor exports on CPU; no gamma inversion or radiometric fitting."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def selected_histogram(path, flat):
    path = Path(path)
    try:
        tensor = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except (RuntimeError, ValueError):
        tensor = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.is_tensor(tensor):
        raise TypeError('Expected a tensor export, not an arbitrary checkpoint')
    tensor = tensor.detach().cpu()
    if tensor.ndim not in (3, 4):
        raise ValueError(f'Unexpected tensor shape {tuple(tensor.shape)}')
    if tuple(tensor.shape[:2]) == (192, 256):
        if tensor.ndim == 4:
            selected = tensor.reshape(-1, tensor.shape[-2], tensor.shape[-1])[flat].mean(dim=-1)
        else:
            selected = tensor.reshape(-1, tensor.shape[-1])[flat]
        hist = np.asarray(selected.numpy(), dtype=np.float32)
    else:
        # Historical compatibility: average RGB, then bilinear spatial resize.
        if tensor.ndim == 4:
            tensor = tensor.mean(dim=-1)
        hist = np.asarray(tensor.numpy(), dtype=np.float32)
        out = np.empty((192, 256, hist.shape[-1]), dtype=np.float32)
        for start in range(0, hist.shape[-1], 32):
            end = min(start + 32, hist.shape[-1])
            t = torch.from_numpy(hist[..., start:end]).permute(2, 0, 1)[None]
            out[..., start:end] = F.interpolate(t, size=(192, 256), mode='bilinear', align_corners=False)[0].permute(1, 2, 0).numpy()
        hist = out.reshape(-1, out.shape[-1])[flat]
    return np.maximum(np.nan_to_num(hist, nan=0, posinf=0, neginf=0), 0)
