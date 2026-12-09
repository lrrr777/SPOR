#!/usr/bin/env python3
"""Check saved-number aggregation, parsers, metric edge cases, and optional replay."""
import argparse
import ast
import csv
import importlib.util
import json
import hashlib
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tools'))
import numpy as np
from evaluation.kernels import BIN, geometry_metrics
from evaluation.flying_intensity import apply_saved_test_fitted_transform
from evaluate_livox import metrics_from_rows
from reaggregate_saved_scores import audit
from check_configs import main as config_check


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def metric_cases():
    # Two eligible peaks: select the nearest rear peak, not the closest to GT.
    hist=np.zeros((1,1,672),np.float32)
    hist[0,0,80]=1;hist[0,0,110]=0.9
    mask=np.ones((1,1),bool)
    rays=np.array([[[0.,0.,1.]]],np.float32)
    shift=np.zeros((1,1),np.float32)
    semantic=np.ones((1,672),np.int8)
    layer=np.zeros((1,1),np.int32)
    target=np.array([[110*BIN]],np.float32)
    c2w=np.eye(4)
    original,_=geometry_metrics(target,mask,rays,shift,semantic,layer,hist,c2w)
    selected=metrics_from_rows(hist.reshape(1,672),np.array([0]),target,rays,shift,semantic,layer,c2w)
    for a,b in [('depth_l1_m','depth_l1_proj_gt'),('coverage','coverage'),('cd_l1_m','cd_l1'),('fscore_0p5m','fscore05')]:
        assert original[a]==selected[b],(a,original[a],selected[b])
    assert selected['top2_r3']==1 and selected['depth_l1_proj_gt']>3
    empty=metrics_from_rows(np.zeros((1,672),np.float32),np.array([0]),target,rays,shift,semantic,layer,c2w)
    assert empty['coverage']==empty['fscore05']==empty['top2_r3']==0
    assert empty['cd_l1'] is None and empty['depth_l1_proj_gt'] is None
    return {'row_kernel_exact_regression':True,'rear_selection_not_closest_GT':True,'empty_prediction_policy':True}


def fitted_cases():
    source=ROOT/'evaluation/reference_implementations/evaluate_intensity_split_groups.py'
    text=source.read_text()
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='apply_calibration')
    space={'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen calibration stage>','exec'),space)
    test=np.array([[-0.1,0.,0.15,0.6,2.]],np.float32)
    for row in read(ROOT/'reference/flying_test_fitted_intensity_calibration.csv'):
        params=tuple(float(row[k]) for k in ('calibration_exponent','calibration_scale','calibration_bias'))
        assert np.array_equal(apply_saved_test_fitted_transform(test,int(row['scene'])),space['apply_calibration'](test,params))
    return {'fitted_stage_exact_comparisons':54,'full_intensity_pipeline_replayed':False}


def packaging_case():
    with tempfile.TemporaryDirectory(prefix='spor-packaging-check-') as td:
        temp=Path(td)
        source=temp/'semantic.npy'
        np.save(source,np.zeros((20,672),np.int8),allow_pickle=False)
        manifest=temp/'input.csv'
        destination='scenes/scene_001/annotations/example_semantic.npy'
        with manifest.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['source','destination','archive','role','source_bytes'])
            w.writeheader();w.writerow({'source':str(source),'destination':destination,
                'archive':'annotations/scene_001.zip','role':'annotation','source_bytes':source.stat().st_size})
        out=temp/'data'
        command=[sys.executable,str(ROOT/'tools/pack_dataset.py'),'--data-root',str(out),'--source-manifest',str(manifest)]
        dry=subprocess.run(command,check=True,capture_output=True,text=True)
        assert not out.exists()
        subprocess.run(command+['--execute'],check=True,capture_output=True,text=True)
        with zipfile.ZipFile(out/'annotations/scene_001.zip') as z:
            assert z.testzip() is None
            assert z.read(destination)==source.read_bytes()
            assert z.getinfo(destination).compress_type==zipfile.ZIP_DEFLATED
        sums=json.loads((out/'checksums/payload_all.json').read_text())
        assert sums['members'][0]['sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
        repeated=subprocess.run(command+['--execute'],capture_output=True,text=True)
        assert repeated.returncode!=0
    return {'dry_run_has_no_output':True,'zip_round_trip':True,'source_sha256':True,'overwrite_refused':True}


def replay_check(run):
    evidence=ROOT/'reference/evidence'
    oldg={(r['method'],r['scene'],int(r['index'])):r for r in read(evidence/'livox_geometry_per_frame.csv')}
    oldr={(r['method'],r['scene'],int(r['index'])):r for r in read(evidence/'livox_recall_per_frame.csv')}
    rows=read(run/'per_frame.csv')
    assert len(rows)==675 and len({(r['method'],r['scene'],r['test_index']) for r in rows})==675
    compared=0
    for r in rows:
        key=(r['method'],r['scene'],int(r['test_index']))
        assert r['status']==oldg[key]['status']==oldr[key]['status']
        if r['status']!='OK':
            continue
        for new,old in [('depth_l1_proj_gt','depth_l1_m'),('coverage','coverage'),('cd_l1','cd_l1_m'),('fscore05','fscore_0p5m')]:
            assert float(r[new])==float(oldg[key][old]),(key,new)
        for name in ['top2_r3','top2_r5']:
            assert float(r[name])==float(oldr[key][name]),(key,name)
        compared+=1
    expected=json.loads((ROOT/'reference/expected_table.json').read_text())
    aggregates=read(run/'aggregate.csv')
    count=0
    for r in aggregates:
        for name in ['top2_r3','top2_r5','depth_l1_proj_gt','coverage','cd_l1','fscore05']:
            want=expected['groups']['scene036_054'][r['method']][expected['metrics'].index(name)]
            assert f'{float(r[name]):.4f}'==f'{want:.4f}',(r['method'],name)
            count+=1
    return {'records':len(rows),'valid_method_views':compared,'skipped_method_views':len(rows)-compared,
            'per_view_metrics_exactly_equal':compared*6,'main_table_cells_match_4dec':count,
            'level':'existing tensor predictions -> newly projected targets -> metrics; no training or rendering'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--livox-run',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    saved=audit();assert saved['status']=='PASS'
    configs=config_check()
    out={'status':'PASS','saved_metric_aggregation':{k:v for k,v in saved.items() if k!='checks'},
         'config_parser_check':{k:v for k,v in configs.items() if k!='checks'},
         'metric_edge_cases':metric_cases(),'Flying_fitted_transform':fitted_cases(),'packaging_smoke_test':packaging_case(),
         'fresh_training_verified':False,'checkpoint_export_replayed':False,
         'complete_fresh_intensity_pipeline_verified':False}
    workflow=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],capture_output=True,text=True)
    if workflow.returncode:
        raise RuntimeError(workflow.stdout+'\n'+workflow.stderr)
    count=re.search(r'Ran (\d+) tests',workflow.stderr)
    out['downloaded_data_workflow_tests']={'status':'PASS','tests':int(count.group(1)) if count else None,'real_GPU_training_started':False}
    if a.livox_run:
        out['new_Livox_tensor_metric_replay']=replay_check(a.livox_run)
    if a.output:
        a.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
