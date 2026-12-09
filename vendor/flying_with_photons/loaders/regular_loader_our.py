"""
Copyright (c) 2022 Ruilong Li, UC Berkeley.
Modified for captured SPAD data with Pinhole Model & Hardware Offsets.
"""
import json
import os
import re
import numpy as np
import torch
import torch.nn.functional as F
import h5py
import scipy.sparse as sp
from .utils import Rays
import tqdm
import sys 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import compute_transient_valid_mask_torch

def read_h5(path):
    with h5py.File(path, 'r') as f:
        frames = np.array(f['data'])
    return frames


def _load_numpy_coo_npz(path):
    pack = np.load(path, allow_pickle=False)
    try:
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


def read_npz(path, height, width):
    try:
        dense_frames = sp.load_npz(path).toarray()
    except Exception:
        dense_frames = _load_numpy_coo_npz(path)
    if dense_frames.ndim == 3:
        if dense_frames.shape[:2] != (height, width):
            raise ValueError(
                f"Measurement shape mismatch for {path}: got {dense_frames.shape[:2]}, "
                f"expected {(height, width)}"
            )
        return dense_frames.astype(np.float32)
    if dense_frames.ndim != 2:
        raise ValueError(f"Unsupported sparse measurement shape {dense_frames.shape} in {path}")
    if dense_frames.shape[0] == height * width:
        return dense_frames.reshape(height, width, dense_frames.shape[1]).astype(np.float32)
    if dense_frames.shape[1] == height * width:
        return dense_frames.T.reshape(height, width, dense_frames.shape[0]).astype(np.float32)
    raise ValueError(
        f"Measurement pixel count mismatch for {path}: got {dense_frames.shape}, "
        f"expected [H*W, bins] or [bins, H*W] with H*W={height * width}"
    )


def resolve_measurement_path(measurement_root, frame_path):
    frame_rel = frame_path or ""
    frame_name = os.path.basename(frame_rel)
    frame_stem, frame_ext = os.path.splitext(frame_name)

    candidates = []
    if frame_rel:
        candidates.append(os.path.join(measurement_root, frame_rel))
    if frame_name:
        candidates.append(os.path.join(measurement_root, frame_name))
    if frame_stem:
        candidates.append(os.path.join(measurement_root, f"{frame_stem}.h5"))
        candidates.append(os.path.join(measurement_root, f"{frame_stem}.npz"))
        match = re.search(r"(\d+)$", frame_stem)
        if match:
            frame_idx = int(match.group(1))
            candidates.append(os.path.join(measurement_root, f"transient{frame_idx:03d}.h5"))
            candidates.append(os.path.join(measurement_root, f"transient{frame_idx:03d}.npz"))
    if frame_ext.lower() in {".h5", ".npz"}:
        candidates.insert(0, os.path.join(measurement_root, frame_name))

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        f"Cannot find measurement file for frame '{frame_path}' under '{measurement_root}'. "
        f"Tried: {candidates[:6]}"
    )


def read_measurement(path, args):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".h5":
        return read_h5(path)[..., :args.n_bins, :3]
    if ext == ".npz":
        rgba = read_npz(path, args.img_height, args.img_width)[..., :args.n_bins]
        return rgba[..., None]
    raise ValueError(f"Unsupported measurement file type: {path}")


def select_test_frames(root_fp, frames):
    train_json = os.path.join(root_fp, "transforms_train.json")
    if not os.path.exists(train_json):
        return frames

    with open(train_json, "r") as fp:
        train_meta = json.load(fp)

    num_train_frames = len(train_meta.get("frames", []))
    if num_train_frames <= 0 or num_train_frames >= len(frames):
        return frames

    selected_indices = np.linspace(0, len(frames) - 1, num=num_train_frames, dtype=int)
    return [frames[idx] for idx in selected_indices.tolist()]

def _load_offset_map(path, h, w):
    """读取外部的逐像素深度偏移图"""
    if path.lower().endswith('.npy'):
        arr = np.load(path).astype(np.float32)
    else:
        arr = np.loadtxt(path, dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.size == h * w:
        arr = arr.reshape(h, w)
    return torch.from_numpy(arr)

def _load_renderings(root_fp: str, split: str, args):
    """Load images from disk with Area Downsampling and Pinhole K Matrix."""
    with open(os.path.join(root_fp, f"transforms_{split}.json"), "r") as fp:
        meta = json.load(fp)

    frames = meta["frames"]
    if split == "test" and getattr(args, "match_test_to_train_views", True):
        frames = select_test_frames(root_fp, frames)

    images = []
    camtoworlds = []

    for i in tqdm.tqdm(range(len(frames))):
        frame = frames[i]
        fname = resolve_measurement_path(args.measurement_root, frame.get("file_path", ""))
        rgba = read_measurement(fname, args)
        camtoworlds.append(frame["transform_matrix"])
        images.append(rgba)
    
    images = np.stack(images, axis=0)
    
    if args.version == "captured":
        images = images.mean(-1)[..., None]
        
    # 空间下采样的优化：使用面积插值 (Area Interpolation)
    if split == "test" and images.shape[1] != args.img_shape_test:
        N, H, W, T, C = images.shape
        images_pt = torch.from_numpy(images).permute(0, 3, 4, 1, 2).reshape(N * T * C, 1, H, W)
        images_pt = F.interpolate(images_pt, size=(args.img_height_test, args.img_width_test), mode='area')
        images = images_pt.reshape(N, T, C, args.img_height_test, args.img_width_test).permute(0, 3, 4, 1, 2).numpy()
        
    images = np.clip(images / args.dataset_scale, 0, 1) ** (1 / args.gamma)
    images = images.astype(np.float32)
    camtoworlds = np.stack(camtoworlds, axis=0)

    # 保留原 Fwp 的完美针孔相机假设，利用 camera_angle_x 计算内参矩阵 K
    h, w = images.shape[1:3]
    # fov = float(meta["camera_angle_x"])
    # focal = 0.5 * w / np.tan(0.5 * fov)
    # K = torch.tensor([
    #     [focal, 0, w / 2.0],
    #     [0, focal, h / 2.0],
    #     [0, 0, 1],
    # ], dtype=torch.float32)
    K = torch.tensor([
        [args.fx, 0, args.cx],
        [0, args.fy, args.cy],
        [0, 0, 1],
    ], dtype=torch.float32)
    
    # 对内参 K 矩阵也进行对应的降采样缩放
    if split == "test":
        scale_x = args.img_width_test / w
        scale_y = args.img_height_test / h
        K[0, :] *= scale_x  # 缩放 fx 和 cx
        K[1, :] *= scale_y  # 缩放 fy 和 cy
        K[2, 2] = 1.0       # 保持齐次坐标为1

    return images, camtoworlds, K


class SubjectLoader(torch.utils.data.Dataset):
    SPLITS = ["train", "val", "trainval", "test"]
    OPENGL_CAMERA = False

    def __init__(self, root_fp: str, split: str, subject_id=None, color_bkgd_aug: str="black", num_rays: int=None, near: float=None, far: float=None, batch_over_images: bool=True, args=None):
        super().__init__()
        self.WIDTH = args.img_width_test if split == "test" else args.img_width
        self.HEIGHT = args.img_height_test if split == "test" else args.img_height
        self.args = args
        self.split = split
        self.num_rays = num_rays
        self.training = (num_rays is not None) and (split in ["train", "trainval"])
        self.color_bkgd_aug = color_bkgd_aug
        self.batch_over_images = batch_over_images

        # 加载图像、位姿与针孔内参 K
        images, camtoworlds, K = _load_renderings(root_fp, split, args)
        self.images = torch.from_numpy(images).to(torch.float32)
        self.camtoworlds = torch.from_numpy(camtoworlds).to(torch.float32).to(args.device)
        self.K = K.to(args.device)
        self.aabb = torch.tensor(args.aabb, dtype=torch.float32, device=args.device).view(1, 6)
        
       # ---------------------------------------------------------
        # 1 & 2. 从 intrinsics.npy 读取已合并的 Shift 硬件偏移
        # ---------------------------------------------------------
        # 尝试获取 args.intrinsics_path，若未在 ini 中定义，则使用默认路径
        intrinsics_path = getattr(args, 'intrinsics_path', 
            '/work/runrong/project_all/FlyingWithPhotons/ini_generate/intrinsics.npy')
        
        if os.path.exists(intrinsics_path):
            intrinsics = np.load(intrinsics_path, allow_pickle=True).item()
            shift_raw = intrinsics["shift"]
            
            if isinstance(shift_raw, torch.Tensor):
                shift_tensor = shift_raw.to(torch.float32).to(args.device)
            else:
                shift_tensor = torch.from_numpy(np.array(shift_raw, dtype=np.float32)).to(args.device)
            
            shift_tensor = shift_tensor.squeeze()
            
            # intrinsics 中的 shift 对应训练时的原始分辨率
            orig_h = getattr(args, 'img_height', args.img_shape)
            orig_w = getattr(args, 'img_width', args.img_shape)
            
            # 如果当前 Loader 是 test split 且分辨率被缩小，需要对 shift_tensor 进行下采样/插值
            if shift_tensor.shape != (self.HEIGHT, self.WIDTH):
                shift_tensor = shift_tensor.view(1, 1, orig_h, orig_w)
                shift_tensor = F.interpolate(shift_tensor, size=(self.HEIGHT, self.WIDTH), mode='bilinear', align_corners=True)
                shift_tensor = shift_tensor.view(self.HEIGHT, self.WIDTH)
            
            # shift 为物理距离(负数)，需除以 exposure_time 转换为 bins，再取反用于正向补偿 (与 eval_ours.py 一致)
            self.hardware_bin_shift = (-shift_tensor / args.exposure_time).to(torch.float32)
            self.valid_mask = torch.ones((self.HEIGHT, self.WIDTH), dtype=torch.bool, device=args.device)
        else:
            print(f"!!! Warning: {intrinsics_path} 不存在，已将硬件补偿回退为 0 !!!")
            self.hardware_bin_shift = torch.zeros((self.HEIGHT, self.WIDTH), dtype=torch.float32, device=args.device)
            self.valid_mask = torch.ones((self.HEIGHT, self.WIDTH), dtype=torch.bool, device=args.device)

        self.output_valid_mask = self.valid_mask.clone()

    def __len__(self):
        return len(self.images)

    @torch.no_grad()
    def __getitem__(self, index):
        data = self.fetch_data(index)
        return self.preprocess(data)

    def preprocess(self, data):
        rgba, rays, valid_mask = data["rgba"], data["rays"], data["valid_mask"]
        color_bkgd = torch.zeros(3, device=self.args.device) if self.training and self.color_bkgd_aug == "black" else torch.ones(3, device=self.args.device)
        
        return {
            "pixels": rgba.to(self.args.device),
            "rays": rays,
            "color_bkgd": color_bkgd,
            "valid_mask": valid_mask,
            **{k: v for k, v in data.items() if k not in ["rgba", "rays", "valid_mask"]},
        }
    
    def update_num_rays(self, num_rays):
        self.num_rays = num_rays

    def fetch_data(self, index):
        num_rays = self.num_rays

        if self.training:
            image_id = torch.randint(0, len(self.images), size=(num_rays,), device=self.camtoworlds.device) if self.batch_over_images else [index] * num_rays
            x = torch.randint(0, self.WIDTH, size=(num_rays,), device=self.camtoworlds.device)
            y = torch.randint(0, self.HEIGHT, size=(num_rays,), device=self.camtoworlds.device)
        else:
            image_id = [index]
            x, y = torch.meshgrid(torch.arange(self.WIDTH, device=self.camtoworlds.device), torch.arange(self.HEIGHT, device=self.camtoworlds.device), indexing="xy")
            x, y = x.flatten(), y.flatten()

        idx_y_cpu, idx_x_cpu = y.cpu(), x.cpu()
        idx_img_cpu = image_id.cpu() if isinstance(image_id, torch.Tensor) else image_id
        
        # 获取当前光线的直方图、基础有效掩码和纯硬件偏移
        rgba_raw = self.images[idx_img_cpu, idx_y_cpu, idx_x_cpu].to(self.args.device)
        base_valid_mask = self.output_valid_mask[y, x]
        bin_shift = self.hardware_bin_shift[y, x]
        
        c2w = self.camtoworlds[image_id]
        
        # 恢复原 Fwp 使用 Pinhole K 矩阵生成射线方向的逻辑
        camera_dirs = F.pad(
            torch.stack(
                [
                    (x - self.K[0, 2] + 0.5) / self.K[0, 0] ,
                    (y - self.K[1, 2] + 0.5) / self.K[1, 1] * (-1.0 if self.OPENGL_CAMERA else 1.0),
                ],
                dim=-1,
            ),
            (0, 1),
            value=1.0  
        )

        directions = (camera_dirs[:, None, :] * c2w[:, :3, :3]).sum(dim=-1)
        origins = torch.broadcast_to(c2w[:, :3, -1], directions.shape)
        viewdirs = directions / torch.linalg.norm(directions, dim=-1, keepdims=True)

        n_bins = rgba_raw.shape[1]

        # ---------------------------------------------------------
        # 3. 仅应用硬件相关的 Shift (AABB 的半程交点 Shift 已移除)
        # ---------------------------------------------------------
        rgba_input = rgba_raw.permute(0, 2, 1).unsqueeze(2).contiguous()
        t_grid = torch.linspace(-1, 1, n_bins, device=self.args.device)
        norm_shift = bin_shift / (n_bins / 2.0)
        
        # 应用网格偏移 (+ norm_shift)
        grid_x = t_grid.view(1, 1, n_bins) + norm_shift.view(-1, 1, 1) 
        grid_y = torch.zeros_like(grid_x)
        grid = torch.stack([grid_x, grid_y], dim=-1).contiguous()

        # 关闭 cudnn 避免 grid_sample 非确定性错误
        import torch.backends.cudnn as cudnn
        original_cudnn_state = cudnn.enabled
        cudnn.enabled = False
        try:
            rgba_aligned = F.grid_sample(rgba_input, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        finally:
            cudnn.enabled = original_cudnn_state
            
        rgba = rgba_aligned.squeeze(2).permute(0, 2, 1)
        valid_mask, meas_peak_mask, signal_mask = compute_transient_valid_mask_torch(
            rgba,
            self.args,
            base_mask=base_valid_mask,
            undo_gamma=True,
        )
        # if torch.rand(1).item() < 0.01: # 抽样打印
        #     print("DEBUG Train Loader - rgba max:", rgba.max().item())

        # 整理输出形状
        if self.training:
            origins = origins.view(num_rays, 3)
            viewdirs = viewdirs.view(num_rays, 3)
            rgba = rgba.view(num_rays, n_bins, -1)
        else:
            origins = origins.view(self.HEIGHT, self.WIDTH, 3)
            viewdirs = viewdirs.view(self.HEIGHT, self.WIDTH, 3)
            rgba = rgba.view(self.HEIGHT, self.WIDTH, n_bins, -1)
            valid_mask = valid_mask.view(self.HEIGHT, self.WIDTH)
            meas_peak_mask = meas_peak_mask.view(self.HEIGHT, self.WIDTH)
            signal_mask = signal_mask.view(self.HEIGHT, self.WIDTH)

        return {
            "rgba": rgba,
            "rays": Rays(origins=origins, viewdirs=viewdirs),
            "valid_mask": valid_mask,
            "meas_peak_mask": meas_peak_mask,
            "signal_mask": signal_mask,
        }
