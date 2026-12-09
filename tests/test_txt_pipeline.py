"""Lossless compressed TXT publication and automatic training cache tests."""
import contextlib
import csv
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import stat

import numpy as np
from scipy import sparse

import test_data_workflow as fixtures
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spor.data import Dataset,prepare_scene,ensure_scene_payload
from spor.histograms import compress_txt,convert_txt,read_counts


class TxtPipeline(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.DataWorkflow(methodName='runTest')
        self.fixture.setUp()
        self.base=self.fixture.base

    def tearDown(self):self.fixture.tearDown()

    def test_gzip_preserves_BOM_CRLF_and_float32_values(self):
        source=self.base/'counts.txt'
        raw=b'\xef\xbb\xbf0 1 2\r\n3 4 5\r\n'
        source.write_bytes(raw)
        dest=self.base/'counts.txt.gz'
        result=compress_txt(source,dest)
        self.assertEqual(gzip.decompress(dest.read_bytes()),raw)
        self.assertEqual(result['source_txt_sha256'],hashlib.sha256(raw).hexdigest())
        out=self.base/'cache/frame.npz'
        first=convert_txt(dest,out,1,2,3,result['payload_sha256'])
        self.assertFalse(first['cache_hit'])
        np.testing.assert_array_equal(sparse.load_npz(out).toarray(),np.array([[0,1,2],[3,4,5]],np.float32))
        self.assertTrue(convert_txt(dest,out,1,2,3,result['payload_sha256'])['cache_hit'])
        self.assertEqual(source.read_bytes(),raw)

    def test_shape_and_negative_counts_fail_without_repair(self):
        source=self.base/'bad.txt';source.write_text('0 1\n2 3\n')
        with self.assertRaisesRegex(ValueError,'shape'):convert_txt(source,self.base/'bad.npz',1,2,3)
        self.assertFalse((self.base/'bad.npz').exists())
        source.write_text('0 -1\n2 3\n')
        with self.assertRaisesRegex(ValueError,'negative'):read_counts(source,1,2,2)

    def test_cache_tampering_rejected(self):
        source=self.base/'good.txt';source.write_text('0 1\n2 3\n')
        dest=self.base/'cache.npz';convert_txt(source,dest,1,2,2)
        with dest.open('ab') as f:f.write(b'tampering')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):convert_txt(source,dest,1,2,2)

    def test_legacy_gzip_publisher_and_three_training_entries(self):
        self._publisher_case('frame-gzip')

    def test_scene_zip_publisher_and_three_training_entries(self):
        stage=self._publisher_case('scene-zip')
        archive=stage/'transients/scene_001.zip'
        with archive.open('ab') as f:f.write(b'container-tampering')
        with self.assertRaisesRegex(ValueError,'Scene ZIP SHA256 mismatch'):
            ensure_scene_payload(Dataset(stage),'scene_001')

    def _publisher_case(self,layout):
        source_dir=self.base/'original';source_dir.mkdir()
        index=[]
        for row in self.fixture.rows:
            values=sparse.load_npz(io.BytesIO(self.fixture.expected[row['histogram_path']])).toarray()
            source=source_dir/(row['frame_id']+'.txt')
            np.savetxt(source,values,fmt='%.9g')
            index.append({'scene_id':row['scene_id'],'frame_id':row['frame_id'],'source_txt':str(source)})
        path=self.base/'LOCAL_INPUT_INDEX.csv'
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(index[0]));w.writeheader();w.writerows(index)
        (self.fixture.root/'metadata/dataset_version.json').write_text(json.dumps({'version':'test-fixture'}))
        stage=self.base/'hf_stage'
        command=[sys.executable,str(ROOT/'tools/package_txt_dataset.py'),'--metadata-root',str(self.fixture.root),
                 '--input-index',str(path),'--output-root',str(stage),'--scenes','1','--verify-numeric','--format',layout]
        subprocess.run(command,check=True,capture_output=True,text=True)
        self.assertFalse(stage.exists())
        subprocess.run(command+['--execute'],check=True,capture_output=True,text=True)
        status=json.loads((stage/'metadata/STAGING_STATUS.json').read_text())
        self.assertTrue(status['all_canonical_front_payloads_ready'])
        data=Dataset(stage)
        self.assertTrue(all(r['histogram_path'].endswith('.txt' if layout=='scene-zip' else '.txt.gz') for r in data.frames))
        runtime=prepare_scene(data,'scene_001',self.base/'runtime',self.base/'shared_cache')
        train=json.loads((runtime/'poses/transforms_train.json').read_text())['frames']
        self.assertEqual(len(train),6)
        self.assertTrue(all(Path(r['file_path']).suffix=='.npz' for r in train))
        self.assertFalse(list(stage.glob('scenes/*/transients/*.npz')))
        if layout=='scene-zip':
            self.assertEqual(len(list((stage/'transients').glob('*.zip'))),1)
            self.assertFalse(list(stage.glob('scenes/*/transients/*.txt')))
            self.assertFalse(list(stage.rglob('*.txt.gz')))
            for row in data.frames:
                cached=self.base/'shared_cache'/row['scene_id']/(row['frame_id']+'.npz')
                original=sparse.load_npz(io.BytesIO(self.fixture.expected[row['histogram_path'][:-4]+'.npz'])).toarray()
                np.testing.assert_array_equal(sparse.load_npz(cached).toarray(),original)
        spec=importlib.util.spec_from_file_location('raw_train_test',ROOT/'tools/train.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for method in ['nerf','angelo','flying']:
            args=['train.py','--method',method,'--scene','1','--data-root',str(stage),'--output-root',str(self.base/'runs'),
                  '--cache-root',str(self.base/'shared_cache'),'--execute']
            def fake_run(*args,**kwargs):return SimpleNamespace(returncode=0,stdout='(8, 6)\n',stderr='')
            with patch.object(sys,'argv',args),patch.object(module.subprocess,'run',side_effect=fake_run),contextlib.redirect_stdout(io.StringIO()):
                module.main()
        # Reusing the same staging directory verifies bytes; it never changes TXT.
        subprocess.run(command+['--execute'],check=True,capture_output=True,text=True)
        return stage

    def test_zip_stream_BOM_hash_and_no_extracted_TXT(self):
        archive=self.base/'scene_001.zip';member='scenes/scene_001/transients/frame.txt'
        raw=b'\xef\xbb\xbf0 1 2\r\n3 4 5\r\n'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(member,raw)
        dest=self.base/'zip_cache/frame.npz'
        result=convert_txt(archive,dest,1,2,3,hashlib.sha256(raw).hexdigest(),zip_member=member)
        self.assertEqual(result['input_sha256'],hashlib.sha256(raw).hexdigest())
        np.testing.assert_array_equal(sparse.load_npz(dest).toarray(),np.array([[0,1,2],[3,4,5]],np.float32))
        self.assertFalse((self.base/member).exists())
        self.assertTrue(convert_txt(archive,dest,1,2,3,hashlib.sha256(raw).hexdigest(),zip_member=member)['cache_hit'])

    def test_zip_member_traversal_symlink_and_hash_rejected(self):
        archive=self.base/'bad.zip';dest=self.base/'bad_cache/frame.npz'
        with zipfile.ZipFile(archive,'w') as z:z.writestr('../escape.txt',b'0 1\n2 3\n')
        with self.assertRaisesRegex(ValueError,'Unsafe'):
            convert_txt(archive,dest,1,2,2,zip_member='../escape.txt')
        info=zipfile.ZipInfo('frame.txt');info.create_system=3
        info.external_attr=(stat.S_IFLNK|0o777)<<16
        with zipfile.ZipFile(archive,'w') as z:z.writestr(info,b'../target')
        with self.assertRaisesRegex(ValueError,'regular TXT'):
            convert_txt(archive,dest,1,2,2,zip_member='frame.txt')
        with zipfile.ZipFile(archive,'w') as z:z.writestr('frame.txt',b'0 1\n2 3\n')
        with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):
            convert_txt(archive,dest,1,2,2,expected_sha256='0'*64,zip_member='frame.txt')
        self.assertFalse(dest.exists())


if __name__=='__main__':unittest.main()
