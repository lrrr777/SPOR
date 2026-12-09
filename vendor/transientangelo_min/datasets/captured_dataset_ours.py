import json
import os
from typing import Sequence, Tuple

import numpy as np
import pytorch_lightning as pl
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset
from tqdm import tqdm

import transientangelo_min.datasets as datasets
from transientangelo_min.models.ray_utils import find_mean_focus_point_regnerf
from transientangelo_min.models.utils import torch_laser_kernel
from transientangelo_min.utils.misc import get_rank


C = 299792458.0


def _cfg_get(config, key, default=None):
    if hasattr(config, key):
        return getattr(config, key)
    if isinstance(config, dict):
        return config.get(key, default)
    return default


def _as_bool(v, default=False):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.lower() in ("1", "true", "yes", "y", "on")
    return bool(v)


def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _normalize_index(idx: torch.Tensor, size: int) -> torch.Tensor:
    if size <= 1:
        return torch.zeros_like(idx)
    return 2.0 * idx / float(size - 1) - 1.0


def _load_numpy_coo_npz(npz_path: str) -> np.ndarray:
    pack = np.load(npz_path, allow_pickle=False)
    try:
        if "format" not in pack:
            raise ValueError("missing 'format' key in npz")
        fmt = str(np.asarray(pack["format"]).item())
        if fmt != "coo_numpy":
            raise ValueError(f"unsupported npz format tag: {fmt}")

        shape = tuple(np.asarray(pack["shape"], dtype=np.int64).tolist())
        row = np.asarray(pack["row"], dtype=np.int64)
        col = np.asarray(pack["col"], dtype=np.int64)
        data = np.asarray(pack["data"])

        dense = np.zeros(shape, dtype=data.dtype)
        np.add.at(dense, (row, col), data)
        return dense
    finally:
        pack.close()


def _load_histogram_2d(path: str, dtype=np.float32) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        arr = np.loadtxt(path, dtype=dtype)
    elif ext == ".npz":
        try:
            from scipy import sparse  # type: ignore

            arr = sparse.load_npz(path).toarray()
        except Exception:
            arr = _load_numpy_coo_npz(path)
            if dtype is not None:
                arr = np.asarray(arr, dtype=dtype)
    else:
        raise ValueError(f"unsupported histogram extension for 2D loader: {ext}")

    arr = np.asarray(arr, dtype=dtype)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _reshape_histogram_to_hwt(arr: np.ndarray, hw: Tuple[int, int]) -> torch.Tensor:
    h, w = int(hw[0]), int(hw[1])
    if arr.ndim == 3:
        if arr.shape[0] == h and arr.shape[1] == w:
            out = arr
        elif arr.shape[0] == w and arr.shape[1] == h:
            out = arr.transpose(1, 0, 2)
        else:
            raise ValueError(f"3D histogram shape {arr.shape} incompatible with target ({h}, {w}, T)")
        return torch.from_numpy(np.asarray(out, dtype=np.float32))

    if arr.ndim != 2:
        raise ValueError(f"expected 2D/3D histogram array, got shape={arr.shape}")

    if arr.shape[0] == h * w:
        out = arr.reshape(h, w, arr.shape[1])
    elif arr.shape[1] == h * w:
        out = arr.T.reshape(h, w, arr.shape[0])
    else:
        raise ValueError(
            f"2D histogram shape {arr.shape} does not match H*W={h*w}; "
            "expected [H*W, bins] or [bins, H*W]."
        )
    return torch.from_numpy(np.asarray(out, dtype=np.float32))


def _load_valid_mask_from_offset(
    offset_path: str,
    source_hw: Tuple[int, int],
    target_hw: Tuple[int, int],
    invalid_gt: float = 10.0,
) -> torch.Tensor:
    ext = os.path.splitext(offset_path)[1].lower()
    if ext == ".npy":
        arr = np.load(offset_path).astype(np.float32)
    else:
        arr = np.loadtxt(offset_path, dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32).squeeze()

    src_h, src_w = int(source_hw[0]), int(source_hw[1])
    if arr.ndim == 1:
        if arr.size != src_h * src_w:
            raise ValueError(
                f"offset map length {arr.size} does not match source H*W={src_h*src_w}"
            )
        arr = arr.reshape(src_h, src_w)
    elif arr.ndim == 2:
        if arr.shape == (src_h, src_w):
            pass
        elif arr.shape == (src_w, src_h):
            arr = arr.T
        elif arr.size == src_h * src_w:
            arr = arr.reshape(src_h, src_w)
        else:
            raise ValueError(
                f"offset map shape {arr.shape} incompatible with source shape ({src_h}, {src_w})"
            )
    else:
        raise ValueError(f"offset map must be 1D/2D, got shape={arr.shape}")

    valid = (arr <= float(invalid_gt)).astype(np.float32)
    valid_t = torch.from_numpy(valid)[None, None, ...]

    dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
    if (src_h, src_w) != (dst_h, dst_w):
        valid_t = F.interpolate(
            valid_t,
            size=(dst_h, dst_w),
            mode="nearest",
        )
    return valid_t.squeeze(0).squeeze(0) > 0.5


def _load_measurement_histogram(path: str, hw: Tuple[int, int]) -> torch.Tensor:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".npz"):
        arr = _load_histogram_2d(path, dtype=np.float32)
        hist = _reshape_histogram_to_hwt(arr, hw)
    elif ext == ".pt":
        raw = torch.load(path, map_location="cpu")
        if not isinstance(raw, torch.Tensor):
            raise ValueError(f".pt file must contain a tensor: {path}")
        hist = raw.to_dense() if raw.is_sparse else raw
        hist = hist.to(torch.float32).cpu()
        if hist.ndim == 2:
            hist = _reshape_histogram_to_hwt(hist.numpy(), hw)
        elif hist.ndim == 3:
            pass
        else:
            raise ValueError(f"unsupported tensor shape in {path}: {tuple(hist.shape)}")
    elif ext in (".h5", ".hdf5"):
        try:
            import h5py  # type: ignore
        except Exception as ex:
            raise ImportError(f"h5/hdf5 requires h5py: {path}") from ex
        with h5py.File(path, "r") as f:
            if "data" in f:
                arr = np.asarray(f["data"])
            else:
                dataset_keys = [k for k in f.keys() if hasattr(f[k], "shape")]
                if not dataset_keys:
                    raise ValueError(f"h5 file has no dataset entries: {path}")
                arr = np.asarray(f[dataset_keys[0]])
        hist = _reshape_histogram_to_hwt(arr, hw)
    else:
        raise ValueError(f"unsupported measurement extension: {ext}")

    if hist.ndim == 4 and hist.shape[-1] == 1:
        hist = hist[..., 0]
    if hist.ndim == 4 and hist.shape[-1] == 3:
        hist = hist[..., 0]
    if hist.ndim != 3:
        raise ValueError(f"expected histogram shape [H,W,T], got {tuple(hist.shape)} from {path}")
    return hist


def _parse_shift_for_grid(shift, hw: Tuple[int, int]):
    h, w = int(hw[0]), int(hw[1])
    arr = np.asarray(shift, dtype=np.float32)
    if arr.ndim == 0:
        return float(arr.item()), None

    arr = arr.squeeze()
    if arr.ndim == 0 or arr.size == 1:
        return float(arr.reshape(-1)[0]), None

    if arr.ndim == 1 and arr.size == h * w:
        return 0.0, torch.from_numpy(arr.reshape(h, w))

    if arr.ndim == 2:
        shift_map = torch.from_numpy(arr.astype(np.float32))
        if tuple(shift_map.shape) != (h, w):
            shift_map = F.interpolate(
                shift_map[None, None, ...],
                size=(h, w),
                mode="bilinear",
                align_corners=True,
            ).squeeze(0).squeeze(0)
        return 0.0, shift_map

    return float(arr.reshape(-1)[0]), None


def _build_shift_grid(
    hw: Tuple[int, int],
    n_bins: int,
    shift,
    bin_width_s: float,
    device: str = "cpu",
) -> torch.Tensor:
    h, w = int(hw[0]), int(hw[1])
    exposure_time = C * float(bin_width_s)
    shift_scalar, shift_map = _parse_shift_for_grid(shift, hw)

    z = torch.arange(n_bins, device=device, dtype=torch.float32)[:, None, None]
    z = z * exposure_time / 2.0
    if shift_map is not None:
        z = z - shift_map.to(device)[None, ...]
    else:
        z = z - float(shift_scalar)
    z = z * 2.0 / exposure_time
    z = _normalize_index(z, n_bins)

    x = _normalize_index(torch.arange(w, device=device, dtype=torch.float32), w)
    y = _normalize_index(torch.arange(h, device=device, dtype=torch.float32), h)

    x = x[None, None, :].expand(n_bins, h, w)
    y = y[None, :, None].expand(n_bins, h, w)
    z = z.expand(n_bins, h, w)

    grid = torch.stack((x, y, z), dim=-1)[None, ...]
    return grid


def _apply_shift(hist: torch.Tensor, shift, bin_width_s: float) -> torch.Tensor:
    h, w, t = hist.shape
    grid = _build_shift_grid((h, w), t, shift, bin_width_s, device=hist.device)
    hist_dhw = hist.permute(2, 0, 1)[None, None, ...]
    shifted = F.grid_sample(hist_dhw, grid, align_corners=True)
    return shifted.squeeze(0).squeeze(0).permute(1, 2, 0)


def _resize_hist_spatial(hist: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    h, w, _ = hist.shape
    if (h, w) == (target_h, target_w):
        return hist
    hist_chw = hist.permute(2, 0, 1)[None, ...]
    resized = F.interpolate(hist_chw, size=(target_h, target_w), mode="area")
    return resized.squeeze(0).permute(1, 2, 0)


def _snr_valid_mask_from_histogram(
    hist: torch.Tensor,
    threshold: float,
    target_hw: Tuple[int, int],
) -> torch.Tensor:
    """Build the per-pixel SPL SNR mask before spatial histogram resizing.

    The annotation threshold is defined on the raw temporal waveform as peak
    divided by its full-window mean.  Empty waveforms are always invalid.
    """
    signal_peak = torch.amax(hist, dim=-1)
    temporal_mean = torch.mean(hist, dim=-1)
    snr = torch.where(
        temporal_mean > 0,
        signal_peak / temporal_mean.clamp_min(1e-8),
        torch.zeros_like(signal_peak),
    )
    valid = (snr > float(threshold))[None, None, ...].to(torch.float32)
    if tuple(hist.shape[:2]) != tuple(target_hw):
        valid = F.interpolate(valid, size=target_hw, mode="nearest")
    return valid.squeeze(0).squeeze(0) > 0.5


def _parse_data_exts(raw) -> Tuple[str, ...]:
    if raw is None:
        return (".npz", ".txt", ".pt", ".h5", ".hdf5")
    if isinstance(raw, str):
        return tuple(e.strip() for e in raw.split(",") if e.strip())
    return tuple(str(e).strip() for e in raw if str(e).strip())


def _resolve_measurement_path(
    data_dir: str,
    split: str,
    frame_file_path: str,
    measurement_root: str = None,
    data_exts: Sequence[str] = (".npz", ".txt", ".pt", ".h5", ".hdf5"),
) -> str:
    raw = str(frame_file_path)
    if os.path.isabs(raw) and os.path.isfile(raw):
        return raw

    rel = raw.replace("\\", "/").lstrip("./")
    base = os.path.basename(rel)
    stem, ext = os.path.splitext(base)
    rel_stem = os.path.splitext(rel)[0]

    roots = []
    if measurement_root:
        roots.extend([measurement_root, os.path.join(measurement_root, split)])
    roots.extend([data_dir, os.path.join(data_dir, split)])

    seen_roots = set()
    unique_roots = []
    for r in roots:
        rr = os.path.normpath(r)
        if rr not in seen_roots:
            unique_roots.append(rr)
            seen_roots.add(rr)

    if ext:
        for root in unique_roots:
            for rel_name in (rel, base):
                cand = os.path.normpath(os.path.join(root, rel_name))
                if os.path.isfile(cand):
                    return cand

    for root in unique_roots:
        for data_ext in data_exts:
            for rel_name in (rel_stem + data_ext, stem + data_ext):
                cand = os.path.normpath(os.path.join(root, rel_name))
                if os.path.isfile(cand):
                    return cand

    raise FileNotFoundError(
        f"Cannot resolve measurement file for frame '{frame_file_path}'. "
        f"Searched roots={unique_roots}, exts={tuple(data_exts)}."
    )


def _load_irf_series(path: str, column: str = "irf") -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        try:
            import pandas as pd  # type: ignore

            df = pd.read_csv(path, sep=",")
            if column in df.columns:
                arr = df[column].to_numpy(dtype=np.float64)
            else:
                numeric_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
                if not numeric_cols:
                    raise ValueError(f"No numeric columns found in IRF CSV: {path}")
                arr = df[numeric_cols[0]].to_numpy(dtype=np.float64)
            return arr.squeeze()
        except Exception:
            try:
                arr = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
                if arr.dtype.names and column in arr.dtype.names:
                    return np.asarray(arr[column], dtype=np.float64).squeeze()
            except Exception:
                pass
            raw = np.loadtxt(path, delimiter=",", dtype=np.float64)
            if raw.ndim == 1:
                return raw.squeeze()
            return raw[:, 0].squeeze()
    if ext == ".npy":
        return np.load(path).astype(np.float64).squeeze()
    if ext == ".mat":
        mat = sio.loadmat(path)
        if "out" in mat:
            return _to_numpy(mat["out"]).astype(np.float64).squeeze()
        for value in mat.values():
            if isinstance(value, np.ndarray) and value.ndim >= 1 and value.size > 1:
                return _to_numpy(value).astype(np.float64).squeeze()
        raise ValueError(f"Cannot find valid IRF series in mat file: {path}")
    if ext == ".pt":
        return _to_numpy(torch.load(path, map_location="cpu")).astype(np.float64).squeeze()
    raise ValueError(f"Unsupported IRF extension: {ext}")


def _build_laser_from_config(config) -> torch.Tensor:
    irf_path = _cfg_get(config, "irf_path", None)
    if not irf_path:
        irf_path = _cfg_get(config, "pulse_path", None)
    if not irf_path:
        raise ValueError("IRF path is empty. Set dataset.irf_path or dataset.pulse_path.")

    irf_column = str(_cfg_get(config, "irf_column", "irf"))
    irf_half_window = int(_cfg_get(config, "irf_half_window", 50))
    no_irf_reverse = _as_bool(_cfg_get(config, "no_irf_reverse", False))

    irf = _load_irf_series(irf_path, irf_column)
    if irf.ndim != 1:
        irf = irf.reshape(-1)
    if irf.size == 0:
        raise ValueError(f"Loaded empty IRF from: {irf_path}")

    peak_idx = int(np.argmax(irf))
    if irf_half_window > 0:
        lo = max(0, peak_idx - irf_half_window)
        hi = min(len(irf), peak_idx + irf_half_window + 1)
        irf = irf[lo:hi]

    irf = irf / (irf.sum() + 1e-8)
    if not no_irf_reverse:
        irf = irf[::-1].copy()
    return torch.tensor(irf, dtype=torch.float32)


def _resolve_transforms_path(root_dir: str, split: str, config) -> str:
    transforms_dir = _cfg_get(config, "transforms_dir", None)
    dirs = [transforms_dir] if transforms_dir else []
    dirs.append(root_dir)

    candidates = []
    for d in dirs:
        candidates.append(os.path.join(d, f"transforms_{split}.json"))

    if split in ("train", "val"):
        for d in dirs:
            candidates.append(os.path.join(d, "transforms_train.json"))

    num_views = _cfg_get(config, "num_views", None)
    if num_views:
        candidates.append(os.path.join(root_dir, "final_cams", f"{num_views}_views", f"transforms_{split}.json"))
        candidates.append(os.path.join(root_dir, "final_cams", f"{num_views}_views", "transforms_train.json"))
    candidates.append(os.path.join(root_dir, "final_cams", "test_jsons", f"transforms_{split}.json"))

    seen = set()
    for cand in candidates:
        norm = os.path.normpath(cand)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.isfile(norm):
            return norm
    raise FileNotFoundError(f"Cannot find transforms json for split='{split}'. Tried: {candidates}")


class LearnRaysCustom(torch.nn.Module):
    def __init__(self, rays, device="cuda:0", img_shape=(256, 256)):
        super().__init__()
        self.device = device
        self.height = int(img_shape[0])
        self.width = int(img_shape[1])

        rays = np.asarray(rays, dtype=np.float32)
        if rays.ndim != 3 or rays.shape[-1] != 3:
            raise ValueError(f"rays must be [H,W,3], got shape={rays.shape}")

        rays_t = torch.from_numpy(rays).to(self.device)
        if tuple(rays_t.shape[:2]) != (self.height, self.width):
            rays_t = F.interpolate(
                rays_t.permute(2, 0, 1)[None, ...],
                size=(self.height, self.width),
                mode="bilinear",
                align_corners=True,
            ).squeeze(0).permute(1, 2, 0)

        rays_t = rays_t / torch.linalg.norm(rays_t, dim=-1, keepdims=True).clamp_min(1e-8)
        self.rays = rays_t

    def forward(self, x0, y0):
        rays = self.rays
        x0 = x0.to(rays.device).float()
        y0 = y0.to(rays.device).float()

        x1 = torch.floor(x0)
        y1 = torch.floor(y0)
        x2 = x1 + 1
        y2 = y1 + 1

        x1 = torch.clip(x1, 0, self.width - 1)
        y1 = torch.clip(y1, 0, self.height - 1)
        x2 = torch.clip(x2, 0, self.width - 1)
        y2 = torch.clip(y2, 0, self.height - 1)

        wx2 = ((x0 - x1) / (x2 - x1 + 1e-8))[:, None]
        wx1 = 1.0 - wx2
        wy2 = ((y0 - y1) / (y2 - y1 + 1e-8))[:, None]
        wy1 = 1.0 - wy2

        x1 = x1.long()
        y1 = y1.long()
        x2 = x2.long()
        y2 = y2.long()

        out = (
            wx1 * wy1 * rays[y1, x1]
            + wx1 * wy2 * rays[y2, x1]
            + wx2 * wy1 * rays[y1, x2]
            + wx2 * wy2 * rays[y2, x2]
        )
        out = out / torch.linalg.norm(out, dim=-1, keepdims=True).clamp_min(1e-8)
        return out.float()


class CapturedDatasetOursBase:
    def setup(self, config, split):
        self.config = config
        self.split = split
        self.rank = get_rank()
        self.device = f"cuda:{self.rank}" if torch.cuda.is_available() else "cpu"
        self.OPENGL_CAMERA = True
        self.apply_mask = False
        self.has_mask = False
        self.rep = 1
        self.rep_number = 30
        self.sample_as_per_distribution = _as_bool(_cfg_get(config, "sample_as_per_distribution", False))
        self.rfilter_sigma = float(_cfg_get(config, "rfilter_sigma", 0.1))

        self.scene = str(_cfg_get(config, "scene", "custom"))
        self.n_views = str(_cfg_get(config, "num_views", "custom"))
        self.near = float(_cfg_get(config, "near_plane", 0.0))
        self.far = float(_cfg_get(config, "far_plane", 6.0))
        self.depth_path = os.path.join(_cfg_get(config, "root_dir", "."), "depth")

        self.n_bins = int(_cfg_get(config, "n_bins", 1500))
        bin_width_cfg = _cfg_get(config, "bin_width_s", None)
        if bin_width_cfg is None:
            bin_width_cfg = _cfg_get(config, "bin_width_s_loader", None)
        exposure_cfg = _cfg_get(config, "exposure_time", None)
        if bin_width_cfg is not None:
            self.bin_width_s = float(bin_width_cfg)
        elif exposure_cfg is not None:
            self.bin_width_s = float(exposure_cfg) / C
        else:
            self.bin_width_s = 4e-12

        if exposure_cfg is not None:
            self.exposure_time = float(exposure_cfg)
        else:
            self.exposure_time = C * self.bin_width_s
        self.transient_scale = 1.0
        self.div_vals = {self.scene: 1.0}

        params = np.load(self.config.intrinsics, allow_pickle=True)[()]
        self.shift = _to_numpy(params["shift"])
        self.rays = _to_numpy(params["rays"])

        laser = _build_laser_from_config(config).to(torch.float32).to(self.device)
        self.laser = laser
        self.laser_kernel = torch_laser_kernel(self.laser, device=self.device)

        transforms_path = _resolve_transforms_path(self.config.root_dir, split, config)
        with open(transforms_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.meta = meta

        if "w" in meta and "h" in meta:
            W, H = int(meta["w"]), int(meta["h"])
        else:
            H, W = int(self.rays.shape[0]), int(self.rays.shape[1])

        img_wh = _cfg_get(config, "img_wh", None)
        img_downscale = _cfg_get(config, "img_downscale", None)
        if img_wh is not None:
            w, h = int(img_wh[0]), int(img_wh[1])
        elif img_downscale is not None:
            w, h = W // int(img_downscale), H // int(img_downscale)
        else:
            w, h = W, H
        self.w, self.h = w, h
        self.img_wh = (self.w, self.h)

        source_img_shape = _cfg_get(config, "source_img_shape", None)
        if source_img_shape is None:
            source_hw = (int(self.rays.shape[0]), int(self.rays.shape[1]))
        else:
            source_hw = (int(source_img_shape[0]), int(source_img_shape[1]))

        invalid_mask_path = _cfg_get(config, "invalid_mask_path", None)
        if invalid_mask_path is not None:
            invalid_mask_path = str(invalid_mask_path).strip()
            if invalid_mask_path.lower() in ("", "none", "null"):
                invalid_mask_path = None
        invalid_mask_invalid_gt = float(_cfg_get(config, "invalid_mask_invalid_gt", 10.0))
        if invalid_mask_path:
            self.valid_mask = _load_valid_mask_from_offset(
                invalid_mask_path,
                source_hw=source_hw,
                target_hw=(self.h, self.w),
                invalid_gt=invalid_mask_invalid_gt,
            ).to(torch.bool)
            self.has_mask = not bool(torch.all(self.valid_mask))
        else:
            self.valid_mask = torch.ones((self.h, self.w), dtype=torch.bool)
            self.has_mask = False

        measurement_root = _cfg_get(config, "measurement_root", None)
        measurement_root = str(measurement_root).strip() if measurement_root else None
        data_exts = _parse_data_exts(_cfg_get(config, "data_exts", None))
        apply_shift = _as_bool(_cfg_get(config, "apply_shift", True), True)
        strict_n_bins = _as_bool(_cfg_get(config, "strict_n_bins", True), True)
        snr_threshold_raw = _cfg_get(config, "snr_threshold", None)
        if snr_threshold_raw is None or str(snr_threshold_raw).strip().lower() in ("", "none", "null"):
            snr_threshold = None
        else:
            snr_threshold = float(snr_threshold_raw)

        images = []
        c2ws = []
        fg_masks = []
        valid_masks = []
        for frame in tqdm(meta["frames"], desc=f"Processing {self.split} frames"):
            file_key = frame.get("file_path", frame.get("filepath"))
            if file_key is None:
                raise KeyError("Each frame must contain 'file_path' or 'filepath'.")

            meas_path = _resolve_measurement_path(
                data_dir=self.config.root_dir,
                split=split,
                frame_file_path=file_key,
                measurement_root=measurement_root,
                data_exts=data_exts,
            )
            hist = _load_measurement_histogram(meas_path, source_hw).to(torch.float32).cpu()
            hist = torch.clip(hist, min=0.0)

            frame_valid_mask = self.valid_mask
            if snr_threshold is not None:
                snr_valid_mask = _snr_valid_mask_from_histogram(
                    hist,
                    threshold=snr_threshold,
                    target_hw=(self.h, self.w),
                )
                frame_valid_mask = frame_valid_mask & snr_valid_mask

            if apply_shift:
                hist = _apply_shift(hist, shift=self.shift, bin_width_s=self.bin_width_s)

            if hist.shape[-1] != self.n_bins:
                if strict_n_bins:
                    raise ValueError(
                        f"Histogram bins mismatch for '{meas_path}': got {hist.shape[-1]}, expected {self.n_bins}."
                    )
                if hist.shape[-1] > self.n_bins:
                    hist = hist[..., : self.n_bins]
                else:
                    pad = self.n_bins - int(hist.shape[-1])
                    hist = F.pad(hist, (0, pad), mode="constant", value=0.0)

            hist = _resize_hist_spatial(hist, (self.h, self.w))
            images.append(hist[..., None].repeat(1, 1, 1, 3))
            c2ws.append(np.asarray(frame["transform_matrix"], dtype=np.float32))
            valid_masks.append(frame_valid_mask)
            fg_masks.append(frame_valid_mask.to(torch.float32))

        self.all_images = torch.stack(images, dim=0).to(torch.float32)
        self.all_c2w = torch.from_numpy(np.stack(c2ws, axis=0)).to(torch.float32)
        self.all_valid_masks = torch.stack(valid_masks, dim=0).to(torch.bool)
        self.all_fg_masks = torch.stack(fg_masks, dim=0).to(torch.float32)

        if snr_threshold is not None:
            per_frame_valid = self.all_valid_masks.float().mean(dim=(1, 2))
            print(
                f"SNR mask peak/mean > {snr_threshold:g}: "
                f"valid mean={per_frame_valid.mean().item() * 100:.2f}% "
                f"min={per_frame_valid.min().item() * 100:.2f}% "
                f"max={per_frame_valid.max().item() * 100:.2f}%"
            )

        max_value = self.all_images.max().clamp_min(1e-8)
        self.all_images = self.all_images / max_value
        self.focal = max_value

        self.K = LearnRaysCustom(self.rays, device=self.device, img_shape=(self.h, self.w)).to(self.device)
        known_rotation_matrices = self.all_c2w[:, :3, :3]
        optical_axes = known_rotation_matrices[..., 2]
        known_camera_locations = self.all_c2w[:, :3, -1]
        self.mean_focus_point = find_mean_focus_point_regnerf(known_camera_locations, optical_axes)


class CapturedDatasetOurs(Dataset, CapturedDatasetOursBase):
    def __init__(self, config, split):
        self.setup(config, split)

    def __len__(self):
        return len(self.all_c2w)

    def __getitem__(self, index):
        return {"index": index}


class CapturedIterableDatasetOurs(IterableDataset, CapturedDatasetOursBase):
    def __init__(self, config, split):
        self.setup(config, split)

    def __iter__(self):
        while True:
            yield {}


@datasets.register("captured_dataset_ours")
class CapturedDataOursModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def setup(self, stage=None):
        if stage in [None, "fit"]:
            self.train_dataset = CapturedIterableDatasetOurs(self.config, self.config.train_split)
        if stage in [None, "fit", "validate"]:
            self.val_dataset = CapturedDatasetOurs(self.config, self.config.val_split)
        if stage in [None, "test"]:
            self.test_dataset = CapturedDatasetOurs(self.config, self.config.test_split)
        if stage in [None, "predict"]:
            self.predict_dataset = CapturedDatasetOurs(self.config, self.config.train_split)

    def prepare_data(self):
        pass

    def general_loader(self, dataset, batch_size):
        sampler = None
        num_workers = int(_cfg_get(self.config, "num_workers", 0))
        pin_memory = _as_bool(_cfg_get(self.config, "pin_memory", True), True)
        persistent_workers = num_workers > 0
        return DataLoader(
            dataset,
            num_workers=num_workers,
            batch_size=batch_size,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            sampler=sampler,
        )

    def train_dataloader(self):
        return self.general_loader(self.train_dataset, batch_size=1)

    def val_dataloader(self):
        return self.general_loader(self.val_dataset, batch_size=1)

    def test_dataloader(self):
        return self.general_loader(self.test_dataset, batch_size=1)

    def predict_dataloader(self):
        return self.general_loader(self.predict_dataset, batch_size=1)
