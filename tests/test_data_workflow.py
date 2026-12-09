"""CPU-only tests: downloaded archives -> runtime -> mocked training command."""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spor.data import Dataset,ensure_scene_payload,prepare_scene


class DataWorkflow(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='spor-data-workflow-')
        self.base=Path(self.temp.name)
        self.root=self.base/'SPOR'
        self.scene='scene_001'
        calibration=self.root/'scenes'/self.scene/'calibration'
        poses=calibration.parent/'poses'
        calibration.mkdir(parents=True);poses.mkdir()
        np.savez(calibration/'intrinsics_numeric.npz',rays=np.ones((2,2,3),np.float32),shift=np.zeros((2,2),np.float32))
        (calibration/'metadata.json').write_text(json.dumps({'legacy_filename':'intrinsics_opencv_offsetminus_global2.npy'}))
        (calibration/'IRF.csv').write_text('irf_norm\n1\n')
        (calibration/'offset.txt').write_text('0 0\n0 0\n')
        (self.root/'metadata').mkdir()
        self.rows=[]
        self.expected={}
        for split in ['train','test']:
            entries=[]
            for i in range(6):
                frame=f'{split}_{i:03d}'
                rel=f'scenes/{self.scene}/transients/{frame}.npz'
                entries.append({'frame_id':frame,'transform_matrix':np.eye(4).tolist(),'file_path':rel})
                self.rows.append({'scene_id':self.scene,'frame_id':frame,'split':split,'split_index_0based':i,
                    'histogram_path':rel,'histogram_archive':f'transients/{self.scene}.zip',
                    'annotation_prefix':f'scenes/{self.scene}/annotations/{frame}',
                    'annotation_status':'missing_reconstruction_annotation','height':2,'width':2,'n_bins':672})
                matrix=sparse.csr_matrix(np.full((4,672),i+1,np.float32))
                buffer=io.BytesIO();sparse.save_npz(buffer,matrix)
                self.expected[rel]=buffer.getvalue()
            (poses/f'transforms_{split}.json').write_text(json.dumps({'frames':entries}))
        with (self.root/'metadata/frames.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
        (self.root/'transients').mkdir()
        with zipfile.ZipFile(self.root/'transients/scene_001.zip','w') as z:
            for rel,data in self.expected.items():z.writestr(rel,data)

    def tearDown(self):
        self.temp.cleanup()

    def test_archive_to_runtime_without_annotations(self):
        dataset=Dataset(self.root)
        runtime=prepare_scene(dataset,self.scene,self.base/'runtime')
        for rel,data in self.expected.items():
            self.assertEqual(dataset.path(rel).read_bytes(),data)
            self.assertTrue(sparse.isspmatrix_csr(sparse.load_npz(dataset.path(rel))))
        for split in ['train','test']:
            poses=json.loads((runtime/'poses'/f'transforms_{split}.json').read_text())['frames']
            self.assertEqual(len(poses),6)
            self.assertTrue(all(Path(r['file_path']).is_file() for r in poses))
        self.assertEqual(ensure_scene_payload(dataset,self.scene)['payloads_extracted'],0)

    def test_checksum_failure_leaves_no_payload(self):
        checks=self.root/'checksums';checks.mkdir()
        member=self.rows[0]['histogram_path']
        (checks/'payload_all.json').write_text(json.dumps({'members':[{'destination':member,'sha256':'0'*64}]}))
        with self.assertRaisesRegex(ValueError,'SHA256'):
            ensure_scene_payload(Dataset(self.root),self.scene)
        self.assertFalse((self.root/member).exists())
        self.assertFalse(list(self.root.rglob('*.part')))

    def test_path_traversal_and_symlink_rejected(self):
        dataset=Dataset(self.root)
        with self.assertRaises(ValueError):dataset.path('../outside.npz')
        member=self.rows[0]['histogram_path']
        with zipfile.ZipFile(self.root/'transients/scene_001.zip','w') as z:
            info=zipfile.ZipInfo(member);info.create_system=3
            info.external_attr=(stat.S_IFLNK|0o777)<<16
            z.writestr(info,'../../outside')
        with self.assertRaisesRegex(ValueError,'regular file'):
            ensure_scene_payload(dataset,self.scene)

    def test_training_prepares_data_for_all_three_commands_no_GPU(self):
        spec=importlib.util.spec_from_file_location('spor_train_test',ROOT/'tools/train.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for method in ['nerf','angelo','flying']:
            args=['train.py','--method',method,'--scene','1','--data-root',str(self.root),
                  '--output-root',str(self.base/'output'), '--execute']
            calls=[]
            def fake_run(command,**kwargs):
                calls.append((command,kwargs))
                return SimpleNamespace(returncode=0,stdout='(8, 6)\n',stderr='')
            with patch.object(sys,'argv',args),patch.object(module.subprocess,'run',side_effect=fake_run),contextlib.redirect_stdout(io.StringIO()):
                module.main()
            self.assertEqual(len(calls),2)  # mocked GPU probe and mocked trainer; no real subprocess
            self.assertEqual(calls[-1][1]['env']['TCNN_CUDA_ARCHITECTURES'],'86')
            suffix='.yaml' if method=='angelo' else '.ini'
            cfg=self.base/'output/resolved_configs'/method/('scene_001'+suffix)
            self.assertTrue(cfg.is_file())
            self.assertNotIn('__DATA_ROOT__',cfg.read_text())


if __name__=='__main__':unittest.main()
