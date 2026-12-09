"""
Copyright (c) 2022 Ruilong Li, UC Berkeley.
"""
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
import h5py
from .utils import Rays
import tqdm
import sys 
#引入射线求交函数
from nerfacc.grid import ray_aabb_intersect
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def read_h5(path):
    with h5py.File(path, 'r') as f:
        frames = np.array(f['data'])
    return frames

def _load_renderings(root_fp: str, subject_id: str, split: str, args):
    """Load images from disk."""

    with open(
        os.path.join(root_fp, "transforms_{}.json".format(split)), "r"
    ) as fp:
        meta = json.load(fp)
    images = []
    camtoworlds = []

    for i in tqdm.tqdm(range(len(meta["frames"]))):

        frame = meta["frames"][i]
        #fname = os.path.join(root_fp, frame["file_path"][:-2]+"h5")
        #这里的读取地址需要进行修改
        number = int(frame["file_path"].split("_")[-1])
        data_fp = "/work/runrong/dataset/chef/raw_h5/"
        #data_fp = "/work/runrong/dataset/paper1_data/mosquitonet_box/without_occlusion/h5/"
        fname = os.path.join(data_fp, f"transient{number:03d}.h5")
        rgba = read_h5(fname)[...,args.t_min:args.t_max, :3]
        camtoworlds.append(frame["transform_matrix"])
        images.append(rgba)

    
    images = np.stack(images, axis=0)
    
    if args.version == "captured":
        images = images.mean(-1)[..., None]
        
    if split == "test":
        quotient = images.shape[1]//args.img_shape_test
        times_downsample = int(np.log2(quotient))
    
        for i in range(times_downsample):
            images = (images[:, 1::2, ::2] + images[:, ::2, ::2] + images[:, 1::2, 1::2] + images[:, ::2, 1::2])/4
        
    images = np.clip(images/args.dataset_scale, 0, 1)**(1/args.gamma)

    images = images.astype(np.float32)

    camtoworlds = np.stack(camtoworlds, axis=0)

    if args.version == "simulated":
        h, w = images.shape[1:3]
        camera_angle_x = float(meta["camera"])
        focal = 0.5 * w / np.tan(0.5 * camera_angle_x)
        K = torch.tensor(
            [
                [focal, 0, w / 2.0],
                [0, focal, h / 2.0],
                [0, 0, 1],
            ],
            dtype=torch.float32)
    else:
        # K = torch.tensor(np.array(meta["camera"])).to(torch.float32)
        # if split == "test":
        #     K /= 2**times_downsample
    #因为transientNeRF中的captured数据库只有camera_angle_x，这里假设是针孔模型以降低计算
        h, w = images.shape[1:3]
        fov = float(meta["camera_angle_x"])
        focal = 0.5 * w / np.tan(0.5 * fov)
        K = torch.tensor(
            [
                [focal, 0, w / 2.0],
                [0, focal, h / 2.0],
                [0, 0, 1],
            ],
            dtype=torch.float32)
        if split == "test":
            K /= 2**times_downsample
        

    return images, camtoworlds, K


class SubjectLoader(torch.utils.data.Dataset):
    """Single subject data loader for training and evaluation."""

    SPLITS = ["train", "val", "trainval", "test"]
    OPENGL_CAMERA = True

    def __init__(
        self,
        root_fp: str,
        split: str,
        subject_id = None,
        color_bkgd_aug: str = "white",
        num_rays: int = None,
        near: float = None,
        far: float = None,
        batch_over_images: bool = True,
        args = None, 
    ):
        super().__init__()
        if split == "test":
            self.WIDTH = args.img_shape_test
            self.HEIGHT = args.img_shape_test
        else:
            self.WIDTH = args.img_shape
            self.HEIGHT = args.img_shape

        self.args = args
        self.split = split
        self.num_rays = num_rays
        self.training = (num_rays is not None) and (
            split in ["train", "trainval"]
        )
        self.color_bkgd_aug = color_bkgd_aug
        self.batch_over_images = batch_over_images
        #从这里往下开始修改，以减少对显存的消耗
        images, camtoworlds, K = _load_renderings(
            root_fp, subject_id, split, args
        )
        self.images = torch.from_numpy(images).to(torch.float32)
        self.camtoworlds = torch.from_numpy(camtoworlds).to(torch.float32).to(args.device)
        self.K = K.to(args.device)
        self.aabb = torch.tensor(args.aabb, dtype=torch.float32, device=args.device).view(1, 6)
        assert self.images.shape[1:3] == (self.HEIGHT, self.WIDTH)

    def __len__(self):
        return len(self.images)

    @torch.no_grad()
    def __getitem__(self, index):
        data = self.fetch_data(index)
        data = self.preprocess(data)
        return data
    
    @torch.no_grad()
    def __iter__(self):
        while True:
            data = self.fetch_data(0)
            data = self.preprocess(data)
            yield data



    def preprocess(self, data):
        """Process the fetched / cached data with randomness."""
        rgba, rays = data["rgba"], data["rays"]
        pixels = rgba

        if self.training:
            if self.color_bkgd_aug == "random":
                color_bkgd = torch.rand(3, device=self.images.device)
            elif self.color_bkgd_aug == "white":
                color_bkgd = torch.ones(3, device=self.images.device)
            elif self.color_bkgd_aug == "black":
                color_bkgd = torch.zeros(3, device=self.images.device)
        else:
            # just use white during inference
            color_bkgd = torch.ones(3, device=self.images.device)

        pixels = pixels.to(self.args.device)
        return {
            "pixels": pixels,  # [n_rays, 3] or [h, w, 3]
            "rays": rays,  # [n_rays,] or [h, w]
            "color_bkgd": color_bkgd,  # [3,]
            **{k: v for k, v in data.items() if k not in ["rgba", "rays"]},
        }

    def update_num_rays(self, num_rays):
        self.num_rays = num_rays

    def fetch_data(self, index):
        """Fetch the data (it maybe cached for multiple batches)."""
        num_rays = self.num_rays

        if self.training:
            if self.batch_over_images:
                image_id = torch.randint(
                    0,
                    len(self.images),
                    size=(num_rays,),
                    device=self.camtoworlds.device,
                )
            else:
                image_id = [index] * num_rays
            x = torch.randint(
                0, self.WIDTH, size=(num_rays,), device=self.camtoworlds.device
            )
            y = torch.randint(
                0, self.HEIGHT, size=(num_rays,), device=self.camtoworlds.device
            )
        else:
            image_id = [index]
            x, y = torch.meshgrid(
                torch.arange(self.WIDTH, device=self.camtoworlds.device),
                torch.arange(self.HEIGHT, device=self.camtoworlds.device),
                indexing="xy",
            )
            x = x.flatten()
            y = y.flatten()

        # generate rays
        # 从CPU中提取对应的像素数据并搬移到GPU
        idx_y_cpu = y.cpu()
        idx_x_cpu = x.cpu()
        if isinstance(image_id, torch.Tensor):
            idx_img_cpu = image_id.cpu()
        else:
            idx_img_cpu = image_id
        #rgba_raw = self.images[idx_img_cpu, idx_y_cpu, idx_x_cpu].to(self.args.device)  # (num_rays, 4)
        #rgba_raw = rgba_raw.reshape(-1, self.args.t_max, rgba_raw.shape[-1])
        rgba = self.images[idx_img_cpu, idx_y_cpu, idx_x_cpu].to(self.args.device)  # (num_rays, 4)
        # num_rays_current = rgba_raw.shape[0]
        # n_bins = rgba_raw.shape[1]
        # channels = rgba_raw.shape[2]

        c2w = self.camtoworlds[image_id]  # (num_rays, 3, 4)
        camera_dirs = F.pad(
            torch.stack(
                [
                    (x - self.K[0, 2] + 0.5) / self.K[0, 0],
                    (y - self.K[1, 2] + 0.5)
                    / self.K[1, 1]
                    * (-1.0 if self.OPENGL_CAMERA else 1.0),
                ],
                dim=-1,
            ),
            (0, 1),
            #value=(-1.0 if self.OPENGL_CAMERA else 1.0),
            #强制翻转Z轴符号
            value=1.0
        )  # [num_rays, 3]

        # [n_cams, height, width, 3]
        directions = (camera_dirs[:, None, :] * c2w[:, :3, :3]).sum(dim=-1)
        origins = torch.broadcast_to(c2w[:, :3, -1], directions.shape)
        viewdirs = directions / torch.linalg.norm(
            directions, dim=-1, keepdims=True
        )
        # t_mins, _, hits = ray_aabb_intersect(origins.reshape(-1, 3), viewdirs.reshape(-1, 3), self.aabb)
        # bin_shift = (2.0 * t_mins) / self.args.exposure_time
        # t_indices = torch.linspace(0, n_bins - 1, n_bins, device=self.args.device)
        # sample_indices = t_indices[None, :] + bin_shift[:, None]
        # rgba_input = rgba_raw.permute(0, 2, 1).unsqueeze(2).contiguous()
        # t_grid = torch.linspace(-1, 1, n_bins, device=self.args.device)
        # norm_shift = bin_shift / (n_bins / 2.0) 
        # grid_x = t_grid.view(1, 1, n_bins) + norm_shift.view(-1, 1, 1)
        # grid_y = torch.zeros_like(grid_x)
        # grid = torch.stack([grid_x, grid_y], dim=-1).contiguous()
        # import torch.backends.cudnn as cudnn
        # original_cudnn_state = cudnn.enabled
        # cudnn.enabled = False
        # try:
        #     rgba_aligned = F.grid_sample(
        #         rgba_input, 
        #         grid, 
        #         mode='bilinear', 
        #         padding_mode='zeros', 
        #         align_corners=True
        #     )
        # finally:
        #     cudnn.enabled = original_cudnn_state
        # rgba = rgba_aligned.squeeze(2).permute(0, 2, 1)
        # rgba = rgba[:, self.args.t_min:self.args.t_max, :]

        if self.training:
            origins = torch.reshape(origins, (num_rays, 3))
            viewdirs = torch.reshape(viewdirs, (num_rays, 3))
            if self.args.version == "simulated":
                rgba = torch.reshape(rgba, (num_rays, self.args.n_bins, 3))
            else:
                rgba = torch.reshape(rgba, (num_rays, self.args.n_bins, 1))
        else:
            origins = torch.reshape(origins, (self.HEIGHT, self.WIDTH, 3))
            viewdirs = torch.reshape(viewdirs, (self.HEIGHT, self.WIDTH, 3))
            if self.args.version == "simulated":
                rgba = torch.reshape(rgba, (self.HEIGHT, self.WIDTH, self.args.n_bins, 3))
            else:
                rgba = torch.reshape(rgba, (self.HEIGHT, self.WIDTH, self.args.n_bins, 1))

        rays = Rays(origins=origins, viewdirs=viewdirs)

        return {
            "rgba": rgba,  # [h, w, 4] or [num_rays, 4]
            "rays": rays,  # [h, w, 3] or [num_rays, 3]
        }
