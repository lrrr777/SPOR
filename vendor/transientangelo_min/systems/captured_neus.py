import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import correlate1d
import os
import math
import time
import matplotlib.pyplot as plt
import pytorch_lightning as pl
from pytorch_lightning.utilities.rank_zero import rank_zero_info, rank_zero_debug
from pytorch_lightning.loggers import TensorBoardLogger
import imageio
import imgviz
import csv
import json
import re
import transientangelo_min.models as models
from transientangelo_min.models.ray_utils import get_rays, spatial_filter, generate_unseen_poses
import transientangelo_min.systems as systems
from transientangelo_min.systems.base import BaseSystem
from transientangelo_min.systems.criterions import PSNR, MSELoss, L1_depth, MSE_depth, get_gt_depth, get_depth_from_transient, binary_cross_entropy, SSIM, LPIPS, KL_DIV, TransientIOU
from skimage.metrics import structural_similarity 


def calculate_chamfer_distance(*args, **kwargs):
    # Mesh evaluation is optional and its CUDA extension is not needed for training.
    from transientangelo_min.models.mesh_utils import calculate_chamfer_distance as impl
    return impl(*args, **kwargs)


@systems.register('captured-neus-system')
class CapturedNeuSSystem(BaseSystem):
    """
    Two ways to print to console:
    1. self.print: correctly handle progress bar
    2. rank_zero_info: use the logging module
    """
    def prepare(self):
        self.criterions = {
            'l1_depth': L1_depth(),
            'MSE_depth': MSE_depth(),
            'psnr': PSNR(),
            'MSE': MSELoss(),
            'SSIM': SSIM(), 
            'LPIPS': LPIPS(),
            'Transient_IOU': TransientIOU()
            # 'kl_div': KL_DIV()
        }
        self.train_num_samples = self.config.model.train_num_rays * self.config.model.num_samples_per_ray
        self.train_num_rays = self.config.model.train_num_rays
        self.register_buffer("train_rep", torch.tensor(1, dtype=torch.long))

    def _get_meas_peak_threshold_norm(self):
        meas_peak_min = float(getattr(self.config.dataset, "meas_peak_min", 0.0))
        if meas_peak_min <= 0:
            return None
        scale = getattr(self.dataset, "focal", 1.0)
        if torch.is_tensor(scale):
            scale = float(scale.detach().cpu().reshape(-1)[0].item())
        else:
            scale = float(scale)
        scale = max(scale, 1e-8)
        return meas_peak_min / scale

    def _compute_transientnerf_metrics(self, gt_transient, pred_transient, metric_mask):
        """Compute metrics with the same definitions used by transientnerf/eval.py."""
        gt_hist = np.asarray(gt_transient[..., 0], dtype=np.float32)
        pred_hist = np.asarray(pred_transient[..., 0], dtype=np.float32)
        metric_mask = np.asarray(metric_mask, dtype=bool)
        scale_int = float(self.config.system.get("eval_scale_int", 1.0))
        if scale_int <= 0:
            raise ValueError(f"system.eval_scale_int must be > 0, got {scale_int}")

        depth_scale = float(self.model.exposure_time) / 2.0
        gt_depth = np.argmax(gt_hist, axis=-1).astype(np.float32) * depth_scale
        pred_depth = np.argmax(pred_hist, axis=-1).astype(np.float32) * depth_scale
        depth_mask = metric_mask & np.isfinite(gt_depth) & np.isfinite(pred_depth)
        depth_l1 = (
            float(np.mean(np.abs(gt_depth[depth_mask] - pred_depth[depth_mask])))
            if np.any(depth_mask)
            else float("nan")
        )

        # transientnerf/eval.py currently defines the rendered intensity as the
        # temporal peak, rather than the integral over all histogram bins.
        gt_intensity_01 = np.clip(gt_hist.max(axis=-1) / scale_int, 0.0, 1.0)
        pred_intensity_01 = np.clip(pred_hist.max(axis=-1) / scale_int, 0.0, 1.0)
        gt_intensity_eval = gt_intensity_01 ** (1.0 / 2.2)
        pred_intensity_eval = pred_intensity_01 ** (1.0 / 2.2)
        gt_intensity_eval[~metric_mask] = 0.0
        pred_intensity_eval[~metric_mask] = 0.0

        intensity_ssim = float(
            structural_similarity(gt_intensity_eval, pred_intensity_eval, data_range=1.0)
        )

        def lpips_input(image_01):
            image_rgb = np.repeat(image_01[..., None], 3, axis=-1).astype(np.float32)
            tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(self.device) * 2.0 - 1.0

        # Lightning validation inherits mixed precision from the renderer. LPIPS
        # itself is evaluated in float32, matching transientnerf/eval.py.
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            intensity_lpips = float(
                self.criterions["LPIPS"].loss_fn_vgg(
                    lpips_input(gt_intensity_eval).float(), lpips_input(pred_intensity_eval).float()
                ).detach().cpu().item()
            )

        gt_hist_01 = np.clip(gt_hist / scale_int, 0.0, 1.0)
        pred_hist_01 = np.clip(pred_hist / scale_int, 0.0, 1.0)
        waveform_psnr = float(
            self.criterions["psnr"](pred_hist_01, gt_hist_01, valid_mask=metric_mask)
        )
        return {
            "intensity_ssim": intensity_ssim,
            "intensity_lpips": intensity_lpips,
            "depth_l1": depth_l1,
            "waveform_psnr": waveform_psnr,
        }

    def _evaluation_step(self):
        configured_step = self.config.system.get("eval_step", None)
        if configured_step is not None:
            return int(configured_step)
        resume_path = self.config.cmd_args.get("resume", None)
        if resume_path:
            match = re.search(r"step=(\d+)", os.path.basename(str(resume_path)))
            if match:
                return int(match.group(1))
        return int(self.global_step)

    def _use_regnerf(self, stage: str) -> bool:
        if not bool(self.config.model.get("use_reg_nerf", False)):
            return False
        if stage != "train":
            return bool(self.config.model.get("use_regnerf_viz", True))
        start_step = int(self.config.model.get("regnerf_start_step", 0))
        interval = max(1, int(self.config.model.get("regnerf_interval", 1)))
        if int(self.global_step) < start_step:
            return False
        return ((int(self.global_step) - start_step) % interval) == 0

    @torch.no_grad()
    def _save_train_full_view_visualization(self, camera_index=None):
        if hasattr(self, "trainer") and self.trainer is not None and (not self.trainer.is_global_zero):
            return
        if not bool(self.config.system.get("save_train_full_view_vis", True)):
            return
        if not hasattr(self.dataset, "all_images") or len(self.dataset.all_images) == 0:
            return

        if torch.is_tensor(camera_index):
            camera_index = int(camera_index.reshape(-1)[0].item())
        elif camera_index is None:
            camera_index = int(self.config.system.get("train_full_view_vis_view_index", 0))
        else:
            camera_index = int(camera_index)
        camera_index = max(0, min(camera_index, len(self.dataset.all_images) - 1))

        W, H = self.dataset.img_wh
        x, y = torch.meshgrid(
            torch.arange(self.dataset.w, device=self.dataset.all_c2w.device),
            torch.arange(self.dataset.h, device=self.dataset.all_c2w.device),
            indexing="xy",
        )
        x = x.flatten().to(self.rank)
        y = y.flatten().to(self.rank)
        c2w = self.dataset.all_c2w[torch.as_tensor([camera_index], dtype=torch.long)]
        camera_dirs = self.dataset.K(x, y)
        rays_d = (camera_dirs[:, None, :] * c2w[:, :3, :3].to(self.rank)).sum(dim=-1)
        rays_o = torch.broadcast_to(c2w[:, :3, -1], rays_d.shape).to(self.rank)
        rays = torch.cat([rays_o, F.normalize(rays_d, p=2, dim=-1)], dim=-1).float()

        rays_dict = {
            "training_rays": {
                "rays": rays,
                "rotation_matrix": c2w[:, :3, :3],
                "index": torch.as_tensor([camera_index], dtype=torch.long),
            },
            "stage": "test",
            "use_regnerf": False,
        }

        was_training = self.model.training
        self.model.eval()
        try:
            out = self.model(rays_dict, self.dataset.laser_kernel)
        finally:
            if was_training:
                self.model.train()

        pred_rgb = out["rgb"].reshape(H, W, self.dataset.n_bins, 3).detach().cpu().numpy().astype(np.float32)
        gt_rgb = self.dataset.all_images[camera_index].detach().cpu().numpy().astype(np.float32)

        pred_depth = np.argmax(pred_rgb[..., 0], axis=-1).astype(np.float32) * float(self.model.exposure_time) / 2.0
        gt_depth = np.argmax(gt_rgb[..., 0], axis=-1).astype(np.float32) * float(self.model.exposure_time) / 2.0
        pred_intensity = pred_rgb[..., 0].sum(axis=-1).astype(np.float32)
        gt_intensity = gt_rgb[..., 0].sum(axis=-1).astype(np.float32)

        mask = gt_rgb[..., 0].sum(axis=-1) > 0
        if hasattr(self.dataset, "all_valid_masks"):
            mask = mask & self.dataset.all_valid_masks[camera_index].detach().cpu().numpy().astype(bool)
        elif hasattr(self.dataset, "valid_mask") and self.dataset.valid_mask is not None:
            mask = mask & self.dataset.valid_mask.detach().cpu().numpy().astype(bool)
        peak_thre_norm = self._get_meas_peak_threshold_norm()
        if peak_thre_norm is not None:
            meas_peak_mask = np.max(gt_rgb[..., 0], axis=-1) >= float(peak_thre_norm)
            mask = mask & meas_peak_mask

        depth_for_viz = gt_depth[mask] if np.any(mask) else gt_depth[np.isfinite(gt_depth)]
        if depth_for_viz.size > 0:
            vmin = float(np.percentile(depth_for_viz, 1.0))
            vmax = float(np.percentile(depth_for_viz, 99.0))
            if vmax <= vmin:
                vmax = vmin + 1e-6
        else:
            vmin, vmax = 0.0, 1.0

        if np.any(mask):
            intensity_scale = max(
                float(np.max(gt_intensity[mask])),
                float(np.max(pred_intensity[mask])),
                1e-8,
            )
        else:
            intensity_scale = max(float(np.max(gt_intensity)), float(np.max(pred_intensity)), 1e-8)
        gt_intensity_vis = np.clip(gt_intensity / intensity_scale, 0.0, 1.0) ** (1.0 / 2.2)
        pred_intensity_vis = np.clip(pred_intensity / intensity_scale, 0.0, 1.0) ** (1.0 / 2.2)
        save_prefix = f"it{self.global_step}-train-vis/{camera_index}"
        plt.imsave(self.get_save_path(f"{save_prefix}_depth_gt.png"), gt_depth, cmap="inferno", vmin=vmin, vmax=vmax)
        plt.imsave(self.get_save_path(f"{save_prefix}_depth_pred.png"), pred_depth, cmap="inferno", vmin=vmin, vmax=vmax)
        imageio.imwrite(self.get_save_path(f"{save_prefix}_intensity_gt.png"), (gt_intensity_vis * 255.0).astype(np.uint8))
        imageio.imwrite(self.get_save_path(f"{save_prefix}_intensity_pred.png"), (pred_intensity_vis * 255.0).astype(np.uint8))
        np.save(self.get_save_path(f"{save_prefix}_depth_gt.npy"), gt_depth)
        np.save(self.get_save_path(f"{save_prefix}_depth_pred.npy"), pred_depth)
        np.save(self.get_save_path(f"{save_prefix}_intensity_gt.npy"), gt_intensity)
        np.save(self.get_save_path(f"{save_prefix}_intensity_pred.npy"), pred_intensity)

    
    def forward(self, batch):
        return self.model(batch["rays_dict"], batch["laser_kernel"])
    
    def preprocess_data(self, batch, stage):
        #This populates the batch to feed into forward
        if hasattr(self.dataset, "n_bins"):
            self.model.n_bins = int(self.dataset.n_bins)
        if hasattr(self.dataset, "exposure_time"):
            self.model.exposure_time = float(self.dataset.exposure_time)
        if hasattr(self.dataset, "near"):
            self.model.near_plane = float(self.dataset.near)
        if hasattr(self.dataset, "far"):
            self.model.far_plane = float(self.dataset.far)

        rays_dict = {}
        if 'index' in batch: # validation / testing
            index = batch['index']
        else:
            if self.config.model.batch_image_sampling:
                index = torch.randint(0, len(self.dataset.all_images), size=(self.train_num_rays,), device=self.dataset.all_images.device)
            else:
                index = torch.randint(0, len(self.dataset.all_images), size=(1,), device=self.dataset.all_images.device)
        index = index.cpu()
        regnerf_active = self._use_regnerf(stage)
        if stage in ['train']:
            
            train_x = torch.randint(
                0, self.dataset.w, size=(self.train_num_rays,), device=self.dataset.all_images.device
            )
            train_y = torch.randint(
                0, self.dataset.h, size=(self.train_num_rays,), device=self.dataset.all_images.device
            )
            train_x = train_x.repeat(self.train_rep) #(n_rays*rep)
            train_y = train_y.repeat(self.train_rep) #(n_rays*rep)
            index = index.repeat(self.train_rep)
            rgb = self.dataset.all_images[index, train_y, train_x].view(-1, self.dataset.all_images.shape[-1]).float().to(self.rank) #(n_rays*rep, 1200, 3)
            if hasattr(self.dataset, "all_valid_masks"):
                data_valid_mask = self.dataset.all_valid_masks[index.long(), train_y.long(), train_x.long()]
            elif hasattr(self.dataset, "valid_mask") and self.dataset.valid_mask is not None:
                data_valid_mask = self.dataset.valid_mask[train_y.long(), train_x.long()]
            else:
                data_valid_mask = torch.ones_like(train_x, dtype=torch.bool)
            
                
            train_x = train_x.to(self.rank)
            train_y = train_y.to(self.rank)
            train_sx, train_sy, weights = spatial_filter(train_x, train_y, sigma=self.dataset.rfilter_sigma, rep = self.train_rep, prob_dithering=self.dataset.sample_as_per_distribution)
            s_x = torch.clip(train_x + torch.from_numpy(train_sx).to(self.rank), 0, self.dataset.w - 1) #Small perturbations to the pixel locations
            s_y = torch.clip(train_y + torch.from_numpy(train_sy).to(self.rank), 0, self.dataset.h - 1)
            weights = torch.Tensor(weights).to(self.rank)
            
            if regnerf_active:
                #NOTE: the regnerf patch rays are always concatenated at the end
                patch_size = self.config.model.train_patch_size 
                n_sparse_rays = self.config.model.sparse_rays_size
                img_wh = self.dataset.w, self.dataset.h
                regnerf_x, regnerf_y, unseen_rotation_matrix, unseen_translation_vector = generate_unseen_poses(patch_size, img_wh, self.dataset.all_c2w, n_sparse_rays=n_sparse_rays, 
                                                                                                bounding_form =self.config.model.bounding_form, mean_focus_point = self.dataset.mean_focus_point,
                                                                                                sample_boundary = self.config.model.sample_boundary, write_poses = self.config.model.write_poses, captured=True)
                regnerf_x, regnerf_y = regnerf_x.to(self.rank), regnerf_y.to(self.rank)
                unseen_rotation_matrix = torch.from_numpy(unseen_rotation_matrix).to(self.rank)
                #Calculate the rays for the unseen patch using the new rotation matrix and translation vector
                s_x, s_y = torch.cat([s_x, regnerf_x], dim=0), torch.cat([s_y, regnerf_y], dim=0)
            
            
        elif stage in ["validation"]:
            #Selecting all tuples (x,y) of the image
            train_x, train_y = torch.meshgrid(
                torch.arange(self.dataset.w, device=self.dataset.all_c2w.device),
                torch.arange(self.dataset.h, device=self.dataset.all_c2w.device),
                indexing="xy",
            ) #(self.dataset.w, self.dataset.h)
            train_x = train_x.flatten()
            train_y = train_y.flatten()
            train_x = train_x.to(self.rank)
            train_y = train_y.to(self.rank)
            s_x = train_x
            s_y = train_y
            
            if regnerf_active:
                #NOTE: use this for visualization
                patch_size = int(self.config.model.get("regnerf_val_patch_size", 32))
                n_sparse_rays = self.config.model.sparse_rays_size
                img_wh = self.dataset.w, self.dataset.h
                regnerf_x, regnerf_y, unseen_rotation_matrix, unseen_translation_vector = generate_unseen_poses(patch_size, img_wh, self.dataset.all_c2w, n_sparse_rays=n_sparse_rays, 
                                                                                                bounding_form =self.config.model.bounding_form, mean_focus_point = self.dataset.mean_focus_point,
                                                                                                sample_boundary = self.config.model.sample_boundary, captured=True)
                regnerf_x, regnerf_y = regnerf_x.to(self.rank), regnerf_y.to(self.rank)
                unseen_rotation_matrix = torch.from_numpy(unseen_rotation_matrix).to(self.rank)
                #Calculate the rays for the unseen patch using the new rotation matrix and translation vector
                s_x, s_y = torch.cat([s_x, regnerf_x], dim=0), torch.cat([s_y, regnerf_y], dim=0)
            
            
        elif stage in ["test"]:
            train_x, train_y = torch.meshgrid(
                torch.arange(self.dataset.w, device=self.dataset.all_c2w.device),
                torch.arange(self.dataset.h, device=self.dataset.all_c2w.device),
                indexing="xy",
            ) #(self.dataset.w, self.dataset.h)
            train_x = train_x.flatten()
            train_y = train_y.flatten()
            rgb = self.dataset.all_images[index, train_y, train_x]
            if hasattr(self.dataset, "all_valid_masks"):
                data_valid_mask = self.dataset.all_valid_masks[index.long(), train_y.long(), train_x.long()]
            elif hasattr(self.dataset, "valid_mask") and self.dataset.valid_mask is not None:
                data_valid_mask = self.dataset.valid_mask[train_y.long(), train_x.long()]
            else:
                data_valid_mask = torch.ones_like(train_x, dtype=torch.bool)
            
            self.train_rep = torch.tensor(1, dtype=torch.long)
            train_x = train_x.to(self.rank)
            train_y = train_y.to(self.rank)
            s_x, s_y, weights = spatial_filter(train_x, train_y, sigma=self.dataset.rfilter_sigma, rep = self.dataset.rep, prob_dithering=self.dataset.sample_as_per_distribution)
            s_x = (torch.clip(train_x + torch.from_numpy(s_x).to(self.rank), 0, self.dataset.w - 1).to(torch.float32))
            s_y = (torch.clip(train_y + torch.from_numpy(s_y).to(self.rank), 0, self.dataset.h - 1).to(torch.float32))
            weights = torch.Tensor(weights).to(self.rank)
    
    
        
        c2w = self.dataset.all_c2w[index] # (n_rays, 4, 4), repeats the same c2w matrix for all rays belonging to the same image
        camera_dirs = self.dataset.K(s_x, s_y) 
        if stage in ["train", "validation"]:
            if regnerf_active:
                patch_size = self.config.model.train_patch_size if stage == "train" else int(self.config.model.get("regnerf_val_patch_size", 32))
                regnerf_rays_d = (camera_dirs[-patch_size**2:, None, :] * unseen_rotation_matrix.to(self.rank)).sum(dim=-1) #upper left corner of the c2w
                unseen_rays_o = torch.broadcast_to(unseen_translation_vector, regnerf_rays_d.shape).to(self.rank).float()
                unseen_rays = torch.cat([unseen_rays_o, F.normalize(regnerf_rays_d, p=2, dim=-1)], dim=-1).float() #(self.patch_size**2 + sparse_rays, 6)
                rays_dict.update({"regnerf_patch": {'rays': unseen_rays, 'rotation_matrix': unseen_rotation_matrix}})
                if self.trainer.global_step == 1:
                    self.print("Regnerf patch rays has been added!")
        
        rays_d = (camera_dirs[:train_x.shape[0], None, :] * c2w[:, :3, :3].to(self.rank)).sum(dim=-1) 
        #NOTE: in captured, we use pixel coordinates and interpolate the camera directions based on the known camera directions stored in rays
        rays_o = torch.broadcast_to(c2w[:,:3, -1], rays_d.shape).to(self.rank)
        rays = torch.cat([rays_o, F.normalize(rays_d, p=2, dim=-1)], dim=-1).float()
        rays_dict.update({"training_rays": {"rays": rays, 'rotation_matrix': c2w[:, :3, :3], 'index': index}})
        if self.trainer.global_step == 1:
            self.print("Training rays has been added!")
        
        rays_dict.update({"stage": stage})
        rays_dict.update({"use_regnerf": regnerf_active})
        
        if self.config.model.background_color == 'white':
            self.model.background_color = torch.ones((3,), dtype=torch.float32, device=self.rank)
        elif self.config.model.background_color == 'random':
            self.model.background_color = torch.rand((3,), dtype=torch.float32, device=self.rank)
        elif self.config.model.background_color == "black":
            self.model.background_color = torch.zeros(3, dtype = torch.float32, device=self.rank)
        else:
            raise NotImplementedError
        
        # if self.dataset.apply_mask:
        #     rgb = rgb * fg_mask[...,None] + self.model.background_color * (1 - fg_mask[...,None])        
        
        if stage in ["train"]:
            batch.update({
                'rays_dict': rays_dict,
                'rgb': rgb.view(-1, self.dataset.n_bins*3),
                'weights': weights,
                'valid_mask': data_valid_mask.view(-1).to(torch.bool),
                'laser_kernel': self.dataset.laser_kernel
            })
            
        elif stage in ["validation"]:
            batch.update({
                'rays_dict': rays_dict,
                'laser_kernel': self.dataset.laser_kernel
            })
        
        elif stage in ["test"]:
            batch.update({
                'rays_dict': rays_dict,
                'rgb': rgb.view(-1, self.dataset.n_bins*3),
                'weights': weights,
                'valid_mask': data_valid_mask.view(-1).to(torch.bool),
                'laser_kernel': self.dataset.laser_kernel
            })
    
    def training_step(self, batch, batch_idx):
        t0 = time.perf_counter() if getattr(self, "_debug_step_timing", False) else None
        out = self(batch)
        if t0 is not None:
            self.print(f"[DBG] step={self.global_step} forward+loss_prep dt={time.perf_counter()-t0:.3f}s")
        
        training_rays = batch["rays_dict"]["training_rays"]["rays"]
        loss = 0.
        if "num_samples_regnerf" in out:
            if out["num_samples_regnerf"] > 0:       
                transient_patch = out["transient_patch"]
                depth_variance_patch = out["depth_variance_patch"]

                # Keep depth-related regularization consistent with eval depth definition when requested.
                if bool(self.config.system.get("depth_from_transient_peak_for_losses", True)):
                    depth_patch = (
                        torch.argmax(transient_patch[..., 0], dim=-1).to(transient_patch.dtype)
                        * (float(self.model.exposure_time) / 2.0)
                    ).reshape(self.config.model.train_patch_size, self.config.model.train_patch_size)
                else:
                    depth_patch = out["depth_patch"].reshape(self.config.model.train_patch_size, self.config.model.train_patch_size)
                
                ##NOTE: Depth smoothness regularizer
                v00 = depth_patch[:-1, :-1]
                v01 = depth_patch[:-1, 1:]
                v10 = depth_patch[1:, :-1]
                smoothness_loss = torch.mean(((v00 - v01) ** 2) + ((v00 - v10) ** 2))

                # Only apply depth variance loss to rays that actually see geometry
                # (opacity above threshold). Rays that miss the scene have near-zero
                # opacity; applying depth variance on them creates destructive gradients.
                opacity_patch = out["opacity_patch"]  # (patch_size, patch_size)
                regnerf_opacity_threshold = float(self.config.system.get("regnerf_opacity_threshold", 0.1))
                visible_mask = opacity_patch.detach() > regnerf_opacity_threshold
                if visible_mask.any():
                    # Normalize depth variance by scene scale to prevent gradient
                    # explosion in large-scale scenes.  Raw depth_variance scales as
                    # distance^2, so dividing by scene_extent^2 makes the loss
                    # magnitude scene-independent.
                    scene_extent = (self.model.scene_aabb[3:] - self.model.scene_aabb[:3]).max().item()
                    scene_scale_sq = max(scene_extent ** 2, 1.0)
                    raw_var = depth_variance_patch[visible_mask]
                    normalized_var = raw_var / scene_scale_sq
                    # Clamp to prevent outlier rays from dominating the gradient.
                    max_var = float(self.config.system.get("regnerf_max_depth_variance", 1.0))
                    clamped_var = torch.clamp(normalized_var, max=max_var)
                    loss += clamped_var.mean() * self.C(self.config.system.loss.lambda_regnerf_depth_variance)
                    loss += smoothness_loss / scene_scale_sq * self.C(self.config.system.loss.lambda_depth_smoothness)
                self.log('train/regnerf_visible_ratio', visible_mask.float().mean())
                self.log('train/regnerf_depth_var_raw', depth_variance_patch.detach().mean())
                if visible_mask.any():
                    self.log('train/regnerf_depth_var_norm', clamped_var.detach().mean())

        
        #doen't do anything if self.dataset.rep=1
        gt_pixs = torch.reshape(batch["rgb"][:int(training_rays.shape[0]/self.dataset.rep)], (-1, self.dataset.n_bins, 3)) #Shape (n_rays,1200, 3)
        data_valid_mask = batch.get("valid_mask", None)
        if data_valid_mask is not None:
            data_valid_mask = data_valid_mask.to(device=gt_pixs.device, dtype=torch.bool).reshape(-1)
            if data_valid_mask.numel() < gt_pixs.shape[0]:
                raise ValueError(
                    f"valid_mask has too few elements: {data_valid_mask.numel()} < base rays {gt_pixs.shape[0]}"
                )
            data_valid_mask = data_valid_mask[: gt_pixs.shape[0]]
        else:
            data_valid_mask = torch.ones(gt_pixs.shape[0], dtype=torch.bool, device=gt_pixs.device)
        
        alive_ray_mask = out["rays_valid"].squeeze(-1) #(n_rays, 1)
        alive_ray_mask = alive_ray_mask.reshape(self.dataset.rep, -1)
        alive_ray_mask = alive_ray_mask.sum(0).bool() #shape of (num_rays,), #binary mask

        peak_thre_norm = self._get_meas_peak_threshold_norm()
        if peak_thre_norm is not None:
            meas_peak = torch.amax(gt_pixs[..., 0], dim=-1)
            meas_valid_mask = meas_peak >= float(peak_thre_norm)
        else:
            meas_valid_mask = torch.ones(gt_pixs.shape[0], dtype=torch.bool, device=gt_pixs.device)
        supervised_mask = alive_ray_mask & meas_valid_mask & data_valid_mask
        
        predicted_rgb = torch.reshape(out["rgb"], (-1, self.dataset.n_bins, 3))*batch["weights"][:, None, None] #(16, 1200, 3)
        carve_mask = gt_pixs.sum(-1).repeat(self.dataset.rep, 1) < 1e-7
        valid_mask_flat = data_valid_mask.repeat(self.dataset.rep)[:, None]
        carve_mask = carve_mask & valid_mask_flat.expand(-1, self.dataset.n_bins)
        if carve_mask.any():
            comp_weights = out["comp_weights"][carve_mask].mean()
        else:
            comp_weights = torch.tensor(0.0, device=gt_pixs.device)
        
        
        #the code below only makes a difference if self.rep > 1
        rgb = torch.zeros((int(predicted_rgb.shape[0]/self.dataset.rep), self.dataset.n_bins, 3)).to(self.rank)
        index = torch.arange(int(predicted_rgb.shape[0]/self.dataset.rep)).repeat(self.dataset.rep)[:, None, None].expand(-1, self.dataset.n_bins, 3).to(self.rank) #(?,1200,3)
        rgb.scatter_add_(0, index.type(torch.int64), predicted_rgb)
        
        # gt_pixs = torch.log(gt_pixs + 1) #(num_ray,n_bins,RGB)
        # predicted_rgb = torch.log(rgb + 1) # (num_rays, n_bins, RGB)
        gt_pixs = gt_pixs
        predicted_rgb = rgb
        
        vis_every = max(1, int(self.config.system.get("train_full_view_vis_every_n_steps", 1000)))
        vis_start = max(0, int(self.config.system.get("train_full_view_vis_start_step", 0)))
        if self.global_step >= vis_start and self.global_step % vis_every == 0:
            plot_mask = supervised_mask if supervised_mask.any() else (alive_ray_mask & data_valid_mask)
            if plot_mask.any():
                plot_depth = (
                    torch.argmax(predicted_rgb[plot_mask][..., 0], dim=-1).to(predicted_rgb.dtype)
                    * (float(self.model.exposure_time) / 2.0)
                )
                self.save_plot(f"it{self.global_step}-transient_plot", torch.mean(predicted_rgb[plot_mask], dim=(0,2)), torch.mean(gt_pixs[plot_mask], dim=(0,2)))
                self.save_depth_plot(
                    f"it{self.global_step}-transient_depth_plot",
                    predicted_rgb[plot_mask],
                    gt_pixs[plot_mask],
                    plot_depth,
                    self.model.exposure_time,
                )
                self.save_sdf_plot(
                    f"it{self.global_step}-sdf_depth_plot",
                    out["sdf_samples"],
                    self.model.exposure_time,
                    out["distances_from_origin"],
                    plot_depth,
                    out["ray_indices"],
                    plot_mask,
                )
            vis_index = int(self.config.system.get("train_full_view_vis_view_index", 0))
            if bool(self.config.system.get("train_full_view_vis_use_sampled_index", False)) and "rays_dict" in batch and "training_rays" in batch["rays_dict"]:
                idx_tensor = batch["rays_dict"]["training_rays"].get("index", None)
                if idx_tensor is not None:
                    vis_index = idx_tensor
            try:
                self._save_train_full_view_visualization(vis_index)
            except Exception as ex:
                self.print(f"[WARN] train full-view visualization failed at step {self.global_step}: {ex}")

        #integrated transient loss
        #Normalize + Gamma correct
        if supervised_mask.any():
            integrated_gt = gt_pixs[supervised_mask].sum(-2)
            integrated_pred = predicted_rgb[supervised_mask].sum(-2)
            loss_integrated = F.l1_loss(integrated_pred, integrated_gt, reduction="mean")
        else:
            loss_integrated = torch.tensor(0.0, device=gt_pixs.device)
        loss += loss_integrated * self.C(self.config.system.loss.lambda_integrated_l1)
        
        #photometric loss
        if supervised_mask.any():
            loss_rgb_l1 = F.l1_loss(predicted_rgb[supervised_mask], gt_pixs[supervised_mask])
        else:
            loss_rgb_l1 = torch.tensor(0.0, device=gt_pixs.device)
        self.log('train/loss_rgb', loss_rgb_l1)
        self.log('train/supervised_ratio', supervised_mask.float().mean())
        loss += loss_rgb_l1 * self.C(self.config.system.loss.lambda_rgb_l1)

        
        #space carving loss proposed in https://arxiv.org/pdf/2307.09555.pdf
        space_carving_loss = comp_weights
        self.log('train/space_carving_loss', space_carving_loss)
        loss += space_carving_loss * self.C(self.config.system.loss.lambda_space_carving) 
        
        loss_eikonal = ((torch.linalg.norm(out['sdf_grad_samples'], ord=2, dim=-1) - 1.)**2).mean()
        self.log('train/loss_eikonal', loss_eikonal, prog_bar=True)
        loss += loss_eikonal * self.C(self.config.system.loss.lambda_eikonal)
        
        loss_sparsity = torch.exp(-self.config.system.loss.sparsity_scale * out['sdf_samples'].abs()).mean()
        self.log('train/loss_sparsity', loss_sparsity)
        loss += loss_sparsity * self.C(self.config.system.loss.lambda_sparsity)
        
        self.log('train/inv_s', out['inv_s'], prog_bar=True) 
        
        if 'num_samples' in out:
            self.log('train/num_samples', out['num_samples'].float().mean(), prog_bar=True)
        self.log('train/num_rays', float(self.train_num_rays), prog_bar=True)

        ret = {
            'loss': loss
        }
        if t0 is not None:
            self.print(f"[DBG] step={self.global_step} training_step total dt={time.perf_counter()-t0:.3f}s")
        return ret
    
    """
    # aggregate outputs from different devices (DP)
    def training_step_end(self, out):
        pass
    """
    
    """
    # aggregate outputs from different iterations
    def training_epoch_end(self, out):
        pass
    """
    
    def validation_step(self, batch, batch_idx):
        out = self(batch)
        eval_step = self._evaluation_step()
        
        W, H = self.dataset.img_wh
        predicted_image = out["rgb"].reshape(H, W, self.model.n_bins, 3)  #(H, W, n_bins, 3)
        predicted_image = predicted_image.sum(-2)   #(512,512,3)
        predicted_image = predicted_image.mean(-1) #(512,512)
        predicted_image = torch.stack([predicted_image, predicted_image, predicted_image], -1) #(512,512,3)
        predicted_image = (predicted_image/predicted_image.max())**(1/2.2) #(512,512,3)
        
        point_x_patch, point_y_patch = np.meshgrid(np.arange(W//2, W//2 + 3),np.arange(H//2, H//2 + 3),indexing="xy")
        point_x_patch, point_y_patch = point_x_patch.flatten(), point_y_patch.flatten()
        self.save_plot_grid(f"it{eval_step}-{batch['index'][0].item()}-regnerf_patch_transient", point_x_patch, point_y_patch, out["rgb"].view(H, W, self.model.n_bins, 3), eval_step)
        
        #Sample 9 points, 3 from the top, 3 from the middle and 3 from the bottom
        point_x = np.array([W//4,W//2,3*W//4,W//4,W//2,3*W//4,W//4,W//2,3*W//4])
        point_y = np.array([H//4,H//4,H//4,H//2,H//2,H//2,3*H//4,3*H//4,3*H//4])    
        self.save_plot_grid(f"it{eval_step}-{batch['index'][0].item()}-regnerf_transient.png", point_x, point_y, out["rgb"].view(H, W, self.model.n_bins, 3), eval_step)

        depth_image = (out["depth"]*torch.squeeze(out["opacity"])).view(H,W)
        
        self.save_image_grid(f"it{eval_step}-{batch['index'][0].item()}.png", [
            {'type': 'rgb', 'img': predicted_image.view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
            {'type': 'grayscale', 'img': depth_image, 'kwargs': {}}
        ])

        # Save held-out predictions in the same representation used by the
        # fixed training-view diagnostics, so checkpoints can be compared
        # quantitatively rather than only through an auto-normalized montage.
        pred_transient = out["rgb"].reshape(H, W, self.model.n_bins, 3).detach().cpu().numpy().astype(np.float32)
        view_index = int(batch["index"][0].item())
        gt_transient = self.dataset.all_images[view_index].reshape(H, W, self.model.n_bins, 3).detach().cpu().numpy().astype(np.float32)
        depth_scale = float(self.model.exposure_time) / 2.0
        pred_depth = np.argmax(pred_transient[..., 0], axis=-1).astype(np.float32) * depth_scale
        gt_depth = np.argmax(gt_transient[..., 0], axis=-1).astype(np.float32) * depth_scale
        pred_intensity = pred_transient[..., 0].sum(axis=-1).astype(np.float32)
        gt_intensity = gt_transient[..., 0].sum(axis=-1).astype(np.float32)

        # Optional evaluation-only export for the shared layered-occlusion
        # protocol.  Keep this disabled by default so normal training and
        # validation outputs remain unchanged.  A single detector channel is
        # sufficient because the captured RGB channels are replicas; float16
        # keeps a 192x256x672 histogram to roughly 63 MiB per held-out view.
        if bool(self.config.system.get("export_occlusion_histograms", False)):
            export_index = int(batch_idx)
            torch.save(
                torch.from_numpy(pred_transient[..., 0]).to(torch.float16),
                self.get_save_path(f"test_{export_index}_conv.pt"),
            )
            torch.save(
                depth_image.detach().cpu().to(torch.float32),
                self.get_save_path(f"test_{export_index}_depth.pt"),
            )

        mask = gt_intensity > 0
        valid_mask = batch.get("valid_mask", None)
        if valid_mask is not None:
            mask &= valid_mask.reshape(H, W).detach().cpu().numpy().astype(bool)
        peak_thre_norm = self._get_meas_peak_threshold_norm()
        if peak_thre_norm is not None:
            mask &= np.max(gt_transient[..., 0], axis=-1) >= float(peak_thre_norm)

        metrics = self._compute_transientnerf_metrics(gt_transient, pred_transient, mask)
        frame = self.dataset.meta["frames"][view_index]
        frame_file_path = str(frame.get("file_path", frame.get("filepath", "")))
        metric_row = {
            "index": view_index,
            "frame_id": view_index,
            "frame_file_path": frame_file_path,
            "frame_name": os.path.basename(frame_file_path),
            "metric_mask_ratio": float(np.mean(mask)),
            **metrics,
        }
        self._validation_metric_rows.append(metric_row)
        self.print(
            f"view={view_index} SSIM={metrics['intensity_ssim']:.6f} "
            f"LPIPS={metrics['intensity_lpips']:.6f} "
            f"DepthL1={metrics['depth_l1']:.6f} "
            f"WavePSNR={metrics['waveform_psnr']:.4f}"
        )

        depth_values = gt_depth[mask] if np.any(mask) else gt_depth.reshape(-1)
        vmin, vmax = np.percentile(depth_values, [1.0, 99.0])
        if vmax <= vmin:
            vmax = vmin + 1e-6
        intensity_scale = max(
            float(np.max(gt_intensity[mask])) if np.any(mask) else float(np.max(gt_intensity)),
            float(np.max(pred_intensity[mask])) if np.any(mask) else float(np.max(pred_intensity)),
            1e-8,
        )
        gt_intensity_vis = np.clip(gt_intensity / intensity_scale, 0.0, 1.0) ** (1.0 / 2.2)
        pred_intensity_vis = np.clip(pred_intensity / intensity_scale, 0.0, 1.0) ** (1.0 / 2.2)
        gt_intensity_metric_vis = np.clip(gt_transient[..., 0].max(axis=-1), 0.0, 1.0) ** (1.0 / 2.2)
        pred_intensity_metric_vis = np.clip(pred_transient[..., 0].max(axis=-1), 0.0, 1.0) ** (1.0 / 2.2)
        gt_intensity_metric_vis[~mask] = 0.0
        pred_intensity_metric_vis[~mask] = 0.0

        prefix = f"it{eval_step}-val-view{view_index}"
        plt.imsave(self.get_save_path(f"{prefix}_depth_gt.png"), gt_depth, cmap="inferno", vmin=vmin, vmax=vmax)
        plt.imsave(self.get_save_path(f"{prefix}_depth_pred.png"), pred_depth, cmap="inferno", vmin=vmin, vmax=vmax)
        imageio.imwrite(self.get_save_path(f"{prefix}_intensity_gt.png"), (gt_intensity_vis * 255.0).astype(np.uint8))
        imageio.imwrite(self.get_save_path(f"{prefix}_intensity_pred.png"), (pred_intensity_vis * 255.0).astype(np.uint8))
        imageio.imwrite(self.get_save_path(f"{prefix}_intensity_metric_gt.png"), (gt_intensity_metric_vis * 255.0).astype(np.uint8))
        imageio.imwrite(self.get_save_path(f"{prefix}_intensity_metric_pred.png"), (pred_intensity_metric_vis * 255.0).astype(np.uint8))
        np.savez(
            self.get_save_path(f"{prefix}_metrics.npz"),
            depth_gt=gt_depth,
            depth_pred=pred_depth,
            intensity_gt=gt_intensity,
            intensity_pred=pred_intensity,
            intensity_metric_gt=gt_transient[..., 0].max(axis=-1),
            intensity_metric_pred=pred_transient[..., 0].max(axis=-1),
            mask=mask,
            depth_mae=np.float32(metrics["depth_l1"]),
            intensity_mae=np.float32(np.mean(np.abs(pred_intensity[mask] - gt_intensity[mask])) if np.any(mask) else np.nan),
            intensity_ssim=np.float32(metrics["intensity_ssim"]),
            intensity_lpips=np.float32(metrics["intensity_lpips"]),
            waveform_psnr=np.float32(metrics["waveform_psnr"]),
        )
        
        # psnr = self.criterions['psnr'](out['comp_rgb'].to(batch['rgb']), batch['rgb'])
        return metric_row
    
    """
    # aggregate outputs from different devices when using DP
    def validation_step_end(self, out):
        pass
    """
    def on_validation_epoch_start(self):
        self._validation_metric_rows = []

    def on_validation_epoch_end(self):
        if not self.trainer.is_global_zero or not self._validation_metric_rows:
            return

        rows_by_index = {int(row["index"]): row for row in self._validation_metric_rows}
        rows = [rows_by_index[index] for index in sorted(rows_by_index)]

        def nanmean(key):
            values = np.asarray([row[key] for row in rows], dtype=np.float64)
            return float(np.nanmean(values))

        eval_step = self._evaluation_step()
        summary = {
            "scene": str(self.config.dataset.scene),
            "num_views": int(self.config.dataset.num_views),
            "step": eval_step,
            "num_images": len(rows),
            "eval_intensity_mode": "temporal_peak",
            "eval_meas_peak_min": float(self.config.dataset.meas_peak_min),
            "avg_metric_mask_ratio": nanmean("metric_mask_ratio"),
            "avg_intensity_ssim": nanmean("intensity_ssim"),
            "avg_intensity_lpips": nanmean("intensity_lpips"),
            "avg_depth_l1": nanmean("depth_l1"),
            "avg_waveform_psnr": nanmean("waveform_psnr"),
        }
        prefix = f"{self.config.dataset.scene}_{self.config.dataset.num_views}_{eval_step}_val"
        csv_path = self.get_save_path(f"{prefix}_metrics_per_image.csv")
        json_rows_path = self.get_save_path(f"{prefix}_metrics_per_image.json")
        json_summary_path = self.get_save_path(f"{prefix}_metrics_summary.json")
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(json_rows_path, "w", encoding="utf-8") as file:
            json.dump(rows, file, indent=2)
        with open(json_summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)

        self.log("val/intensity_ssim", summary["avg_intensity_ssim"], rank_zero_only=True)
        self.log("val/intensity_lpips", summary["avg_intensity_lpips"], rank_zero_only=True)
        self.log("val/depth_l1", summary["avg_depth_l1"], rank_zero_only=True)
        self.log("val/waveform_psnr", summary["avg_waveform_psnr"], rank_zero_only=True)
        rank_zero_info(f"TransientNeRF-compatible validation metrics:\n{json.dumps(summary, indent=2)}")
        # if self.trainer.is_global_zerosel:
        #     out_set = {}
        #     for step_out in out:
        #         # DP
        #         if step_out['index'].ndim == 1:
        #             out_set[step_out['index'].item()] = {'psnr': step_out['psnr']}
        #         # DDP
        #         else:
        #             for oi, index in enumerate(step_out['index']):
        #                 out_set[index[0].item()] = {'psnr': step_out['psnr'][oi]}
        #     psnr = torch.mean(torch.stack([o['psnr'] for o in out_set.values()]))
        #     self.log('val/psnr', psnr, prog_bar=True, rank_zero_only=True)         

    def test_step(self, batch, batch_idx):  
        #This computes metrics for each image individually, the next method aggregates all
        W, H = self.dataset.img_wh
        meta_data = self.dataset.meta
        rgb = np.zeros((H, W, self.dataset.n_bins, 3))
        depth = np.zeros((H, W))
        opacity = np.zeros((H,W))
        depth_viz = np.zeros((H, W))
        weights_sum = 0
        
        rep_number=30
        for j in range(rep_number):
            self.print(f"At rep {j}")
            gt_pixs = batch["rgb"].view(H, W, self.dataset.n_bins,3).detach().cpu().numpy()
            sample_weights = batch["weights"]
            out = self(batch)
            depth += (torch.squeeze(out["depth"]*sample_weights.detach().cpu()).reshape(H, W)).detach().cpu().numpy()
            depth_viz += (out["depth"]*sample_weights.detach().cpu()*torch.squeeze((out["opacity"]>0))).reshape(H, W).detach().cpu().numpy()
            opacity += (torch.squeeze(out["opacity"]) *sample_weights.detach().cpu().numpy()).reshape(H,W).detach().cpu().numpy()
            rgb += (out["rgb"] * sample_weights[:,None][:,None].detach().cpu().numpy()).reshape(H, W, self.dataset.n_bins, 3).detach().cpu().numpy()
            weights_sum += sample_weights.detach().cpu().numpy()
            del out
        
        rgb = rgb / weights_sum.reshape(H, W, 1,1) #(H,W,1500,3)
            
        depth = depth / weights_sum.reshape(H, W)
        opacity = opacity/weights_sum.reshape(H,W)
        depth_viz = depth_viz / weights_sum.reshape(H, W)
        depth_image = depth * opacity
        gt_pixs = gt_pixs.reshape(H, W, self.dataset.n_bins, 3)
        eval_n_bins = min(672, self.dataset.n_bins)
        eval_gt_pixs = gt_pixs[..., :eval_n_bins, :]
        eval_rgb = rgb[..., :eval_n_bins, :]
        gt_depth = np.argmax(eval_gt_pixs[..., 0], axis=-1).astype(np.float32) * float(self.model.exposure_time) / 2.0
        pred_depth = np.argmax(eval_rgb[..., 0], axis=-1).astype(np.float32) * float(self.model.exposure_time) / 2.0

        signal_mask = eval_gt_pixs[..., 0].sum(-1) > 0
        mask = signal_mask.copy()
        peak_thre_norm = self._get_meas_peak_threshold_norm()
        if peak_thre_norm is not None:
            meas_peak = np.max(eval_gt_pixs[..., 0], axis=-1)
            meas_peak_mask = meas_peak >= float(peak_thre_norm)
        else:
            meas_peak_mask = np.ones_like(mask, dtype=bool)
        mask = mask & meas_peak_mask
        valid_mask = batch.get("valid_mask", None)
        if valid_mask is not None:
            valid_mask_np = valid_mask.view(H, W).detach().cpu().numpy().astype(bool)
            mask = mask & valid_mask_np
        elif hasattr(self.dataset, "valid_mask") and self.dataset.valid_mask is not None:
            mask = mask & self.dataset.valid_mask.detach().cpu().numpy().astype(bool)
        
        
        #1. Calculate the L1 and MSE error b/w rendered depth vs gt depths (gt depths can be extracted using the get_gt_depth function)
        l1_depth = self.criterions["l1_depth"](gt_depth, pred_depth, mask)
        # MSE_depth = self.criterions["MSE_depth"](exr_depth, depth, mask)
        
        # #2. Calculate the L1 and MSE error b/w lg_depth from predicted transient and gt depth
        # lg_depth = correlate1d(rgb[..., 0], self.dataset.laser.cpu().numpy(), axis=-1)
        # lg_depth = (lg_depth*self.model.exposure_time)/2
        # l1_depth_gt_lm_ours = self.criterions["l1_depth"](exr_depth, lg_depth, mask)
        # MSE_depth_gt_lm_ours = self.criterions["MSE_depth"](exr_depth, lg_depth, mask)
        
        if self.config.dataset.photon_level!=0:
            scene = self.dataset.scene.split("_")[0]
            low_photon_dir = f"./low_photon_transients/captured/{scene}/{self.config.dataset.photon_level}"
            train_max_path = f"{low_photon_dir}/{self.dataset.n_views}_views_max.npy"
            low_photon_scale_factor_path = f"{low_photon_dir}/scale_factor_{scene}_{self.config.dataset.photon_level}.npy"
            train_max = np.load(train_max_path)
            low_photon_scale = np.load(low_photon_scale_factor_path)
            rgb = (rgb*train_max/low_photon_scale)/self.dataset.focal.item()
            eval_rgb = rgb[..., :eval_n_bins, :]
        
        #3. First get the transient images, sum across all transients (dim=-2) and gamma correct (gt and predicted)
        scaling = self.dataset.focal
        rgb_image = torch.from_numpy(eval_rgb.sum(axis=-2)) * self.dataset.transient_scale/self.dataset.div_vals[self.config.dataset.scene]
        rgb_image = torch.clip(rgb_image, 0, 1) ** (1 / 2.2)
        # data_image = torch.from_numpy(gt_pixs.sum(axis=-2))
        # data_image = ((scaling * data_image/self.dataset.div_vals[self.config.dataset.scene]) ** (1 / 2.2)).to(torch.float64)
        # 真实值（修改这里）：不要乘回 scaling，或者乘了之后也加上同样的 clip
        data_image = torch.from_numpy(eval_gt_pixs.sum(axis=-2))
        # 可以选择和预测值保持完全一样的处理逻辑：
        data_image = data_image * self.dataset.transient_scale/self.dataset.div_vals[self.config.dataset.scene]
        data_image = torch.clip(data_image, 0, 1) ** (1 / 2.2)
        data_image = data_image.to(torch.float64)
    
        # #4. MSE between transient images vs predicted images
        # mse = self.criterions["MSE"](ground_truth_image.cpu(), rgb_image)
        
        #4. Transient IOU
        transient_mask = mask[..., None, None].astype(eval_rgb.dtype)
        iou = self.criterions["Transient_IOU"](eval_rgb * transient_mask, eval_gt_pixs * transient_mask)
        
        #5. PSNR between transient images vs predicted images
        image_mask = torch.from_numpy(mask.astype(np.float32))[..., None]
        psnr = self.criterions["psnr"]((data_image * image_mask).cpu(), rgb_image * image_mask)
        
        #7. SSIM between transient images vs predicted images
        ssim = torch.tensor(
            self.criterions["SSIM"](
                (data_image * image_mask).detach().cpu().numpy(),
                (rgb_image * image_mask).detach().cpu().numpy(),
            ),
            dtype=torch.float64,
        )
        
        #8. LPIPS between transient images vs predicted images
        lpips = torch.tensor(
            self.criterions["LPIPS"](
                (data_image * image_mask).detach().cpu().numpy(),
                (rgb_image * image_mask).detach().cpu().numpy(),
            ),
            dtype=torch.float64,
        )
        #9. KL divergence between transient images normalized vs predicted images normalized
        
        depth_for_viz = gt_depth[mask] if np.any(mask) else gt_depth[np.isfinite(gt_depth)]
        if depth_for_viz.size > 0:
            vmin = float(np.percentile(depth_for_viz, 1.0))
            vmax = float(np.percentile(depth_for_viz, 99.0))
            if vmax <= vmin:
                vmax = vmin + 1e-6
        else:
            vmin, vmax = 0.0, 1.0

        gt_intensity = eval_gt_pixs[..., 0].sum(axis=-1).astype(np.float32)
        pred_intensity = eval_rgb[..., 0].sum(axis=-1).astype(np.float32)
        if np.any(mask):
            intensity_scale = max(
                float(np.max(gt_intensity[mask])),
                float(np.max(pred_intensity[mask])),
                1e-8,
            )
        else:
            intensity_scale = max(float(np.max(gt_intensity)), float(np.max(pred_intensity)), 1e-8)
        gt_intensity_vis = np.clip(gt_intensity / intensity_scale, 0.0, 1.0) ** (1.0 / 2.2)
        pred_intensity_vis = np.clip(pred_intensity / intensity_scale, 0.0, 1.0) ** (1.0 / 2.2)

        plt.imsave(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_depth.png"), gt_depth, cmap='inferno', vmin=vmin, vmax=vmax)
        plt.imsave(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_depth_viz.png"), pred_depth, cmap='inferno', vmin=vmin, vmax=vmax)
        plt.imsave(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_depth_image.png"), depth_image, cmap='inferno', vmin=vmin, vmax=vmax)
        imageio.imwrite(
            self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_intensity_gt.png"),
            (gt_intensity_vis * 255.0).astype(np.uint8),
        )
        imageio.imwrite(
            self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_intensity_pred.png"),
            (pred_intensity_vis * 255.0).astype(np.uint8),
        )
        np.save(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_depth_array"), pred_depth)
        np.save(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_transient_array"), rgb)
        np.save(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_gt_transient_array"), gt_pixs)
        np.save(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_intensity_gt.npy"), gt_intensity)
        np.save(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_intensity_pred.npy"), pred_intensity)
        np.save(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_valid_mask.npy"), mask.astype(np.uint8))
        np.save(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_meas_peak_mask.npy"), meas_peak_mask.astype(np.uint8))
        imageio.imwrite(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_predicted_RGB.png"), (rgb_image.numpy()*255.0).astype(np.uint8))
        imageio.imwrite(self.get_save_path(f"it{self.global_step}-test/{batch['index'][0].item()}_gt_RGB.png"), (data_image.numpy()*255.0).astype(np.uint8))
        
        self.save_image_plot_grid(f"it{self.global_step}-test/{batch['index'][0].item()}.png", [
            {'type': 'rgb', 'img': rgb_image, 'kwargs': {"title": "Predicted Integrated Transient"}},
            {'type': 'rgb', 'img': data_image, 'kwargs': {"title": "Ground Truth Integrated Transient"}},
            {'type': 'depth', 'img': pred_depth, 'kwargs': {"title": "Predicted Depth", "cmap": "inferno", "vmin":vmin, "vmax":vmax},},
            {'type': 'depth', 'img': gt_depth, 'kwargs': {"title": "Ground Truth Depth", "cmap": "inferno", "vmin":vmin, "vmax":vmax},},
        ])
        
        
        W, H = self.dataset.img_wh
        
        result = {
            'l1_depth': l1_depth,
            # 'MSE_depth': MSE_depth,
            # 'l1_depth_gt_lm_ours':l1_depth_gt_lm_ours,
            # 'MSE_depth_gt_lm_ours': MSE_depth_gt_lm_ours,
            'psnr': psnr,
            # 'mse': mse,
            'ssim': ssim,
            'lpips': lpips,
            'iou': iou,
            'index': batch['index']
        }
        self._test_step_outputs.append(result)
        return result
    
    def on_test_epoch_start(self):
        self._test_step_outputs = []

    def on_test_epoch_end(self):
        out = self._test_step_outputs
        out = self.all_gather(out)
        if self.trainer.is_global_zero:
            rank_zero_info("Exporting Mesh...")
            try:
                mesh_path = self.export()
            except:
                rank_zero_info("Mesh cannot be exported")
            out_set = {}
            for step_out in out:
                # DP
                if step_out['index'].ndim == 1:
                    index = step_out['index'].item()
                    if index not in out_set:
                        out_set[index] = {}
                    out_set[index]['l1_depth'] = step_out['l1_depth']
                    out_set[index]['psnr'] = step_out['psnr']
                    out_set[index]['ssim'] = step_out['ssim']
                    out_set[index]['lpips'] = step_out['lpips']
                    out_set[index]['iou'] = step_out['iou']
                # DDP
                else:
                    for oi, index_tensor in enumerate(step_out['index']):
                        index = index_tensor[0].item()
                        if index not in out_set:
                            out_set[index] = {}
                        out_set[index]['l1_depth'] = step_out['l1_depth'][oi]
                        # out_set[index]['MSE_depth'] = step_out['MSE_depth'][oi]
                        # out_set[index]['l1_depth_gt_lm_ours'] = step_out['l1_depth_gt_lm_ours'][oi]
                        # out_set[index]['MSE_depth_gt_lm_ours'] = step_out['MSE_depth_gt_lm_ours'][oi]
                        out_set[index]['psnr'] = step_out['psnr'][oi]
                        # out_set[index]['mse'] = step_out['mse'][oi]
                        out_set[index]['ssim'] = step_out['ssim'][oi]
                        out_set[index]['lpips'] = step_out['lpips'][oi]
                        out_set[index]['iou'] = step_out['iou'][oi]
            
            rank_zero_info("Aggregating Metrics...")
            l1_depth = torch.mean(torch.stack([o['l1_depth'] for o in out_set.values()]))
            # MSE_depth = torch.mean(torch.stack([o['MSE_depth'] for o in out_set.values()]))
            # l1_depth_gt_lm_ours = torch.mean(torch.stack([o['l1_depth_gt_lm_ours'] for o in out_set.values()]))
            # MSE_depth_gt_lm_ours = torch.mean(torch.stack([o['MSE_depth_gt_lm_ours'] for o in out_set.values()]))
            psnr = torch.mean(torch.stack([o['psnr'] for o in out_set.values()]))
            # mse = torch.mean(torch.stack([o['mse'] for o in out_set.values()]))
            ssim = torch.mean(torch.stack([o['ssim'] for o in out_set.values()]))
            lpips = torch.mean(torch.stack([o['lpips'] for o in out_set.values()]))
            iou = torch.mean(torch.stack([o['iou'] for o in out_set.values()]))
            
            # self.log('test/chamfer_distance', chamfer_distance, prog_bar=True, rank_zero_only=True, sync_dist=True)
            self.log('test/l1_depth', l1_depth, prog_bar=True, rank_zero_only=True, sync_dist=True)    
            # self.log('test/MSE_depth', MSE_depth, prog_bar=True, rank_zero_only=True,sync_dist=True)        
            # self.log('test/l1_depth_gt_lm_ours', l1_depth_gt_lm_ours, prog_bar=True, rank_zero_only=True,sync_dist=True)        
            # self.log('test/MSE_depth_gt_lm_ours', MSE_depth_gt_lm_ours, prog_bar=True, rank_zero_only=True,sync_dist=True)        
            # self.log('test/mse', mse, prog_bar=True, rank_zero_only=True,sync_dist=True)        
            self.log('test/psnr', psnr, prog_bar=True, rank_zero_only=True,sync_dist=True)
            self.log('test/ssim', ssim, prog_bar=True, rank_zero_only=True,sync_dist=True)
            self.log('test/lpips', lpips, prog_bar=True, rank_zero_only=True,sync_dist=True)   
            self.log('test/iou', iou, prog_bar=True, rank_zero_only=True, sync_dist=True)     

            metrics_dict = {"L1 Depth": l1_depth.item(), "PSNR": psnr.item(), "SSIM": ssim.item(), "LPIPS": lpips.item(), "IOU": iou.item()}
            self.save_metrics(f"it{self.global_step}-test.txt", metrics_dict)
            
            self.save_img_sequence(
                f"it{self.global_step}-test",
                f"it{self.global_step}-test",
                '(\d+)\.png',
                save_format='mp4',
                fps=10
            )
        self._test_step_outputs.clear()

    def export(self):
        mesh = self.model.export(self.config.export)
        mesh_path = self.save_mesh(
            f"it{self.global_step}-{self.config.model.geometry.isosurface.method}{self.config.model.geometry.isosurface.resolution}-{self.dataset.n_views}_{self.dataset.scene}.obj",
            **mesh
        )
        return mesh_path    
