"""Canonical fingerprints for the released paper split and calibration."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .data import Dataset


def array_digest(values):
    a = np.asarray(values, dtype='<f8')
    return hashlib.sha256(json.dumps(a.shape).encode()+a.tobytes(order='C')).hexdigest()


def scene_contract(dataset, scene):
    intr, _ = dataset.calibration(scene)
    root = dataset.root/'scenes'/scene/'calibration'
    return dict(train=[r['frame_id'] for r in dataset.split(scene, 'train')],
                test=[r['frame_id'] for r in dataset.split(scene, 'test')],
                train_poses=array_digest([r['transform_matrix'] for r in dataset.poses(scene, 'train')]),
                test_poses=array_digest([r['transform_matrix'] for r in dataset.poses(scene, 'test')]),
                calibration={k: array_digest(v) for k, v in sorted(intr.items())},
                irf_sha256=hashlib.sha256((root/'IRF.csv').read_bytes()).hexdigest(),
                offset_sha256=hashlib.sha256((root/'offset.txt').read_bytes()).hexdigest())


def validate(dataset, scenes, contract_path):
    contract = json.loads(Path(contract_path).read_text())
    results = []
    for n in scenes:
        scene = f'scene_{n:03d}'
        actual = scene_contract(dataset, scene)
        expected = contract['scenes'][scene]
        different = [k for k in expected if actual.get(k) != expected[k]]
        if different:
            raise ValueError(f'{scene}: paper split/calibration mismatch: {different}')
        for split in ('train', 'test'):
            rows = dataset.split(scene, split)
            if [int(r['split_index_0based']) for r in rows] != list(range(len(rows))):
                raise ValueError(f'{scene}: noncontiguous split indices')
            if any(tuple(int(r[k]) for k in ('height', 'width', 'n_bins')) != (192, 256, 672) for r in rows):
                raise ValueError(f'{scene}: histogram dimensions changed')
            if [r['frame_id'] for r in dataset.poses(scene, split)] != actual[split]:
                raise ValueError(f'{scene}: pose order differs from frame manifest')
        results.append(dict(scene=scene, status='PASS', train=len(actual['train']), test=len(actual['test'])))
    return dict(status='PASS', scenes=results)
