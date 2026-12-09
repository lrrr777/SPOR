import inspect
import importlib
import warnings
from enum import Enum

import torch

_NerfAccOccupancyGrid = None
_OccGridEstimator = None
_OCC_IMPL = None

try:
    from nerfacc import OccupancyGrid as _NerfAccOccupancyGrid

    _OCC_IMPL = "occupancy_grid"
except ImportError:
    try:
        from nerfacc.grid import OccupancyGrid as _NerfAccOccupancyGrid

        _OCC_IMPL = "occupancy_grid"
    except ImportError:
        try:
            from nerfacc.estimators.occ_grid import OccGridEstimator as _OccGridEstimator

            _OCC_IMPL = "occ_grid_estimator"
        except ImportError as ex:
            raise ImportError(
                "Cannot import nerfacc OccupancyGrid/OccGridEstimator. "
                "Please install a compatible nerfacc version (e.g. 0.3.3)."
            ) from ex

try:
    from nerfacc import ContractionType as _NerfAccContractionType

    ContractionType = _NerfAccContractionType
except ImportError:
    # nerfacc>=0.5 removed this enum from public API.
    class ContractionType(Enum):
        AABB = "AABB"
        UN_BOUNDED_SPHERE = "UN_BOUNDED_SPHERE"


if _OCC_IMPL == "occupancy_grid":
    _OCC_SIG = inspect.signature(_NerfAccOccupancyGrid.__init__)
    _OCC_PARAMS = _OCC_SIG.parameters
    _OCC_HAS_CONTRACTION = "contraction_type" in _OCC_PARAMS
    _OCC_HAS_ROI_AABB = "roi_aabb" in _OCC_PARAMS
    _OCC_HAS_AABB = "aabb" in _OCC_PARAMS
else:
    _OCC_HAS_CONTRACTION = False
    _OCC_HAS_ROI_AABB = False
    _OCC_HAS_AABB = False
_WARNED_CONTRACTION_DROP = False
_WARNED_ESTIMATOR_FALLBACK = False


try:
    from nerfacc.intersection import ray_aabb_intersect as _nerfacc_ray_aabb_intersect
except ImportError:
    try:
        from nerfacc.grid import ray_aabb_intersect as _nerfacc_ray_aabb_intersect
    except ImportError:
        _nerfacc_ray_aabb_intersect = None


def _import_api(candidates, api_name: str):
    for mod_name, attr_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, attr_name):
            return getattr(mod, attr_name)
    raise ImportError(
        f"Cannot find nerfacc API '{api_name}'. "
        "Please install a compatible nerfacc version (recommended: 0.3.3), "
        "or extend models/nerfacc_compat.py for your installed version."
    )


try:
    _raw_ray_marching = _import_api(
        [
            ("nerfacc", "ray_marching"),
            ("nerfacc.ray_marching", "ray_marching"),
            ("nerfacc.grid", "ray_marching"),
        ],
        "ray_marching",
    )
except ImportError:
    # nerfacc>=0.5 moved ray marching onto OccGridEstimator.sampling().
    _raw_ray_marching = None

_raw_render_weight_from_density = _import_api(
    [
        ("nerfacc", "render_weight_from_density"),
        ("nerfacc.volrend", "render_weight_from_density"),
    ],
    "render_weight_from_density",
)

_raw_render_weight_from_alpha = _import_api(
    [
        ("nerfacc", "render_weight_from_alpha"),
        ("nerfacc.volrend", "render_weight_from_alpha"),
    ],
    "render_weight_from_alpha",
)

_raw_accumulate_along_rays = _import_api(
    [
        ("nerfacc", "accumulate_along_rays"),
        ("nerfacc.volrend", "accumulate_along_rays"),
    ],
    "accumulate_along_rays",
)


def ray_marching(rays_o, rays_d, t_min=None, t_max=None, scene_aabb=None,
                 grid=None, sigma_fn=None, alpha_fn=None, early_stop_eps=1e-4,
                 alpha_thre=0.0, near_plane=None, far_plane=None,
                 render_step_size=1e-3, stratified=False, cone_angle=0.0):
    """Expose the legacy nerfacc 0.3 ray-marching contract on newer releases."""
    if _raw_ray_marching is not None:
        return _raw_ray_marching(
            rays_o, rays_d, t_min=t_min, t_max=t_max, scene_aabb=scene_aabb,
            grid=grid, sigma_fn=sigma_fn, alpha_fn=alpha_fn,
            early_stop_eps=early_stop_eps, alpha_thre=alpha_thre,
            near_plane=near_plane, far_plane=far_plane,
            render_step_size=render_step_size, stratified=stratified,
            cone_angle=cone_angle,
        )
    if grid is None or not hasattr(grid, "sampling"):
        raise RuntimeError("nerfacc>=0.5 ray marching requires an OccGridEstimator")
    ray_indices, t_starts, t_ends = grid.sampling(
        rays_o, rays_d, sigma_fn=sigma_fn, alpha_fn=alpha_fn,
        near_plane=0.0 if near_plane is None else near_plane,
        far_plane=1e10 if far_plane is None else far_plane,
        t_min=t_min, t_max=t_max, render_step_size=render_step_size,
        early_stop_eps=early_stop_eps, alpha_thre=alpha_thre,
        stratified=stratified, cone_angle=cone_angle,
    )
    # nerfacc 0.3 returned interval tensors as (N, 1), while 0.5 returns
    # them as (N,).  Angelo's geometry and transient binning use the legacy
    # column-vector contract throughout.
    return ray_indices, t_starts.reshape(-1, 1), t_ends.reshape(-1, 1)


def render_weight_from_density(t_starts, t_ends, sigmas, *args, **kwargs):
    legacy_column = sigmas.ndim > 1 and sigmas.shape[-1] == 1
    if _OCC_IMPL == "occ_grid_estimator":
        t_starts = t_starts.reshape(-1)
        t_ends = t_ends.reshape(-1)
        sigmas = sigmas.reshape(-1)
    result = _raw_render_weight_from_density(t_starts, t_ends, sigmas, *args, **kwargs)
    weights = result[0] if isinstance(result, tuple) else result
    if legacy_column and weights.ndim == 1:
        weights = weights[:, None]
    return weights


def render_weight_from_alpha(alphas, *args, **kwargs):
    legacy_column = alphas.ndim > 1 and alphas.shape[-1] == 1
    if _OCC_IMPL == "occ_grid_estimator":
        alphas = alphas.reshape(-1)
    result = _raw_render_weight_from_alpha(alphas, *args, **kwargs)
    weights = result[0] if isinstance(result, tuple) else result
    if legacy_column and weights.ndim == 1:
        weights = weights[:, None]
    return weights


def accumulate_along_rays(weights, ray_indices, values=None, n_rays=None):
    if _OCC_IMPL == "occ_grid_estimator":
        weights = weights.reshape(-1)
        if values is not None and values.shape[0] == weights.shape[0]:
            values = values.reshape(weights.shape[0], -1)
        return _raw_accumulate_along_rays(
            weights, values=values, ray_indices=ray_indices, n_rays=n_rays
        )
    return _raw_accumulate_along_rays(weights, ray_indices, values, n_rays)


def make_occupancy_grid(roi_aabb, resolution, contraction_type=None):
    global _WARNED_CONTRACTION_DROP, _WARNED_ESTIMATOR_FALLBACK

    if _OCC_IMPL == "occ_grid_estimator":
        # nerfacc newer API fallback.
        kwargs = {
            "roi_aabb": roi_aabb,
            "resolution": resolution,
        }
        try:
            estimator = _OccGridEstimator(levels=1, **kwargs)
        except TypeError:
            estimator = _OccGridEstimator(**kwargs)

        if contraction_type not in (None, ContractionType.AABB) and not _WARNED_ESTIMATOR_FALLBACK:
            warnings.warn(
                "Using OccGridEstimator fallback (no contraction_type support). "
                "Results may differ from legacy OccupancyGrid behavior.",
                RuntimeWarning,
            )
            _WARNED_ESTIMATOR_FALLBACK = True

        class _EstimatorAdapter(torch.nn.Module):
            def __init__(self, est):
                super().__init__()
                self._est = est

            def every_n_step(self, step, occ_eval_fn, occ_thre=0.01, ema_decay=0.95):
                # OccGridEstimator evaluates every warm-up cell in one call
                # (128^3 points for Angelo).  A single very large tiny-cuda-nn
                # forward can stall on the Blackwell compatibility stack.  The
                # legacy computation is point-wise, so evaluating the identical
                # points in bounded chunks preserves the occupancy update while
                # avoiding that driver/runtime failure mode.
                def chunked_occ_eval_fn(x):
                    chunk_size = 262144
                    if x.shape[0] <= chunk_size:
                        return occ_eval_fn(x)
                    return torch.cat(
                        [occ_eval_fn(xi) for xi in x.split(chunk_size, dim=0)],
                        dim=0,
                    )

                try:
                    self._est.update_every_n_steps(
                        step=step,
                        occ_eval_fn=chunked_occ_eval_fn,
                        occ_thre=occ_thre,
                        ema_decay=ema_decay,
                    )
                except TypeError:
                    self._est.update_every_n_steps(
                        step=step,
                        occ_eval_fn=chunked_occ_eval_fn,
                        occ_thre=occ_thre,
                    )

            def sampling(self, *args, **kwargs):
                return self._est.sampling(*args, **kwargs)

            def __getattr__(self, name):
                # Let nn.Module resolve registered parameters, buffers and the
                # wrapped estimator from ``_modules`` first. Accessing
                # ``self._est`` directly here recursively invokes this method.
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    estimator = super().__getattr__("_est")
                    return getattr(estimator, name)

        return _EstimatorAdapter(estimator)

    kwargs = {}
    if _OCC_HAS_ROI_AABB:
        kwargs["roi_aabb"] = roi_aabb
    elif _OCC_HAS_AABB:
        kwargs["aabb"] = roi_aabb
    else:
        # Extremely old/new API fallback: use positional for bbox-like arg.
        return _NerfAccOccupancyGrid(roi_aabb, resolution)

    kwargs["resolution"] = resolution

    if _OCC_HAS_CONTRACTION:
        if contraction_type is not None:
            kwargs["contraction_type"] = contraction_type
    else:
        if contraction_type not in (None, ContractionType.AABB) and not _WARNED_CONTRACTION_DROP:
            warnings.warn(
                "Installed nerfacc does not support OccupancyGrid.contraction_type; "
                "falling back to default grid behavior.",
                RuntimeWarning,
            )
            _WARNED_CONTRACTION_DROP = True

    return _NerfAccOccupancyGrid(**kwargs)


def ray_aabb_intersect(rays_o, rays_d, aabb):
    if _nerfacc_ray_aabb_intersect is not None:
        return _nerfacc_ray_aabb_intersect(rays_o, rays_d, aabb)

    # Fallback intersection if nerfacc API path changed.
    aabb = aabb.to(rays_o.device, dtype=rays_o.dtype)
    aabb_min = aabb[:3]
    aabb_max = aabb[3:]
    inv_d = 1.0 / torch.where(torch.abs(rays_d) < 1e-12, torch.full_like(rays_d, 1e-12), rays_d)

    t0 = (aabb_min - rays_o) * inv_d
    t1 = (aabb_max - rays_o) * inv_d

    t_near = torch.minimum(t0, t1).amax(dim=-1, keepdim=True)
    t_far = torch.maximum(t0, t1).amin(dim=-1, keepdim=True)

    miss = t_far < t_near
    t_near = torch.where(miss, torch.full_like(t_near, float("inf")), t_near)
    t_far = torch.where(miss, torch.zeros_like(t_far), t_far)
    return t_near, t_far


def get_ray_marching_grid(grid_obj):
    # Newer nerfacc performs marching through OccGridEstimator.sampling().
    if _OCC_IMPL == "occ_grid_estimator":
        return grid_obj
    return grid_obj
