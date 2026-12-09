"""CPU regression tests for paper operations and train/export adapters."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from spor.profiles import smoke_config
from evaluation import paper
from evaluation.kernels import BIN, point_metrics
from train import render
from export import checkpoint_files, export_config
from evaluate import aggregate


def historical(filename, names, globals_dict=None):
    path = ROOT/'evaluation/reference_implementations'/filename
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(np=np, PHYSICAL_BIN_UNIT_M=BIN)
    if globals_dict:
        namespace.update(globals_dict)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<historical math>', 'exec'), namespace)
    return namespace


class PaperTools(unittest.TestCase):
    def test_smoke_does_not_modify_paper_configs(self):
        for method in ['nerf', 'flying', 'angelo']:
            path = ROOT/'configs'/method/('scene_001.yaml' if method == 'angelo' else 'scene_001.ini')
            before = path.read_bytes()
            text, _ = render(method, 'scene_001', '/data/SPOR', '/tmp/runtime', '/tmp/out')
            rendered = smoke_config(text, method, 20, 16)
            self.assertEqual(path.read_bytes(), before)
            if method == 'angelo':
                obj = yaml.safe_load(rendered)
                self.assertEqual(obj['trainer']['max_steps'], 20)
                self.assertEqual(obj['model']['scene_aabb'], yaml.safe_load(text)['model']['scene_aabb'])
                self.assertEqual(obj['dataset']['n_bins'], 672)
            else:
                self.assertIn('max_steps = 21' if method == 'nerf' else 'max_steps = 20', rendered)
                self.assertIn('aabb = ', rendered)

    def test_checkpoint_pair_required(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'radiance_field_50000.pth').touch()
            with self.assertRaises(FileNotFoundError):
                checkpoint_files('nerf', root, 50000)
            (root/'occupancy_grid_50000.pth').touch()
            self.assertEqual(len(checkpoint_files('flying', root, 50000)), 2)

    def test_intensity_CPU_loader_import_and_shift(self):
        import torch
        from vendor.transientnerf.loaders.loader_captured_ours import _apply_shift
        hist = torch.arange(2*4*8, dtype=torch.float32).reshape(2, 4, 8)
        shifted = _apply_shift(hist, np.zeros((2, 4), np.float32), 7.5e-10)
        torch.testing.assert_close(hist, shifted, atol=1e-5, rtol=1e-6)

    def test_export_keeps_training_numbers_and_uses_all_test_views(self):
        text, _ = render('angelo', 'scene_001', '/data', '/runtime', '/out')
        rendered = export_config('angelo', text, Path('/pred'), Path('/scratch'))
        a, b = yaml.safe_load(text), yaml.safe_load(rendered)
        self.assertEqual(a['model'], b['model'])
        self.assertEqual(b['trainer']['max_steps'], a['trainer']['max_steps'])
        self.assertEqual(b['trainer']['limit_val_batches'], 1.0)
        self.assertIs(type(b['trainer']['limit_val_batches']), float)
        self.assertTrue(b['system']['export_occlusion_histograms'])

    def test_shift_and_waveform_equal_historical_math(self):
        old = historical('complete_annotated_table_metrics.py', ['shifted_rows', 'normalize_waveforms', 'histogram_psnr'])
        rng = np.random.default_rng(42)
        raw = rng.poisson(.4, (8, 672)).astype(np.float32)
        shifts = np.linspace(-2., .7, 8).astype(np.float32)
        a = old['shifted_rows'](raw, shifts, BIN)
        b = paper.shifted_rows(raw, shifts)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(old['histogram_psnr'](raw, a), paper.histogram_psnr(raw, b))

    def test_point_selector_matches_historical(self):
        from scipy.ndimage import gaussian_filter1d
        old = historical('evaluate_annotation_derived_pointcloud.py', ['select_top2'], {'gaussian_filter1d': gaussian_filter1d})
        rng = np.random.default_rng(16)
        hist = rng.random((32, 672), dtype=np.float32)
        hist[0] = 0
        target = rng.uniform(10, 200, 32).astype(np.float32)
        rays = rng.random((32, 3), dtype=np.float32)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        selected, distance = old['select_top2'](hist, target, .05, 3.)
        common = np.isfinite(selected)
        expected = point_metrics(rays[common]*(selected[common]*BIN)[:, None],
                                 (rays*(target*BIN)[:, None])[common])
        got = paper.annotation_points(hist, target, rays)
        self.assertEqual(expected['chamfer_l1_m'], got['cd_l1'])
        self.assertEqual(expected['fscore_0p5m'], got['fscore05'])
        self.assertEqual(float(np.mean(distance <= 3.)), got['top2_r3'])

    def test_annotation_group_depth_matches_original_rear_selector(self):
        from evaluation.kernels import top2_bins
        old = historical('evaluate_annotation_geometry_strict.py', ['select_strict_rear_depth'],
                         {'top2_bins': top2_bins})
        rng = np.random.default_rng(3)
        hist = rng.random((2, 4, 672), dtype=np.float32)
        mask = np.ones((2, 4), bool)
        semantic = np.ones((8, 672), np.int8)
        layer = np.zeros((2, 4), np.int16)
        shift = rng.uniform(-2, 0, (2, 4)).astype(np.float32)
        depth, common = old['select_strict_rear_depth'](hist, np.arange(8), semantic, layer, shift, .05, 3.)
        target = np.full((2, 4), 8., np.float32)
        got = paper.annotation_depth(hist.reshape(-1, 672), np.arange(8), target, shift, semantic, layer)
        self.assertEqual(got['annotation_common_pixels'], int(common.sum()))
        self.assertEqual(got['annotation_abs_error_sum'], float(np.abs(depth[common]-target.reshape(-1)[common]).sum()))

    def test_intensity_fitting_matches_historical(self):
        old = historical('evaluate_intensity_split_groups.py', ['_fit_calibration_one', 'apply_calibration'],
                         {'CALIBRATION_EXPONENTS': paper.EXPONENTS})
        rng = np.random.default_rng(4)
        gt = [rng.random((12, 16), dtype=np.float32) for _ in range(3)]
        pred = [rng.random((12, 16), dtype=np.float32) for _ in range(3)]
        masks = [rng.random((12, 16)) > .3 for _ in range(3)]
        params = old['_fit_calibration_one'](gt, pred, masks, 'power_scale')
        self.assertEqual(params, paper.fit_power_scale(gt, pred, masks))
        np.testing.assert_array_equal(old['apply_calibration'](pred[0], params), paper.apply_calibration(pred[0], params))

    def test_pooled_annotation_and_scene_macro_are_separate(self):
        rows = [dict(scene='scene_001', method='nerf', depth_l1_ann=1., coverage=.5,
                     annotation_valid_pixels=10, annotation_common_pixels=5, annotation_abs_error_sum=5.),
                dict(scene='scene_002', method='nerf', depth_l1_ann=2., coverage=.1,
                     annotation_valid_pixels=100, annotation_common_pixels=10, annotation_abs_error_sum=20.),
                dict(scene='scene_036', method='nerf', depth_l1_ann=7., depth_l1_proj_gt=.3, coverage=.2)]
        _, ag = aggregate(rows, [1, 2, 36], ['nerf'])
        self.assertEqual(ag[0]['depth_l1_ann'], 25./15.)
        self.assertEqual(ag[0]['coverage'], 15./110.)
        self.assertEqual(ag[1]['depth_l1_ann'], 7.)
        self.assertEqual(ag[1]['depth_l1_proj_gt'], .3)


if __name__ == '__main__':
    unittest.main()
