#!/usr/bin/env python3
"""Render portable saved configs and show a launch command; --execute is explicit."""
import argparse
import ast
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import hashlib
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
VENDOR={'nerf':'transientnerf','angelo':'transientangelo_min','flying':'flying_with_photons'}


def render(method,scene,data_root,runtime_root,output_root):
    suffix='.yaml' if method=='angelo' else '.ini'
    p=ROOT/'configs'/method/(scene+suffix)
    text=p.read_text()
    text=text.replace('__DATA_ROOT__/runtime',str(Path(runtime_root).resolve()))
    text=text.replace('__DATA_ROOT__',str(Path(data_root).resolve()))
    if method!='angelo':
        text=text.replace('__OUTPUT_ROOT__/'+method,str(Path(output_root).resolve()/method/scene))
    text=text.replace('__OUTPUT_ROOT__',str(Path(output_root).resolve()))
    if '__UNRESOLVED_PATH__' in text or '__DATA_ROOT__' in text:raise ValueError('Unresolved runtime paths')
    return text,suffix


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=tuple(VENDOR),required=True)
    p.add_argument('--scene',type=int,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--runtime-root',type=Path,help='Default: OUTPUT_ROOT/_runtime/METHOD')
    p.add_argument('--cache-root',type=Path,help='Shared TXT-to-NPZ cache; default OUTPUT_ROOT/_data_cache')
    p.add_argument('--output-root',type=Path,default=Path('outputs'))
    p.add_argument('--gpu',default='0')
    p.add_argument('--cuda-arch',help='Optional GPU capability check; otherwise detected at execution')
    p.add_argument('--source-map',type=Path,help='Local staging only; unnecessary for downloaded data')
    p.add_argument('--execute',action='store_true',help='Actually start training; default only shows the command')
    p.add_argument('--profile',choices=['paper','smoke'],default='paper')
    p.add_argument('--steps',type=int,help='Smoke profile only; default 20')
    p.add_argument('--ray-batch',type=int,help='Smoke profile only; default 32')
    a=p.parse_args();scene=f'scene_{a.scene:03d}'
    a.data_root=a.data_root.resolve()
    a.output_root=a.output_root.resolve()
    a.runtime_root=(a.runtime_root or a.output_root/'_runtime'/a.method).resolve()
    a.cache_root=(a.cache_root or a.output_root/'_data_cache').resolve()
    if not 1<=a.scene<=54:p.error('--scene must be between 1 and 54')
    if (a.steps is not None and a.steps<2) or (a.ray_batch is not None and a.ray_batch<1):
        p.error('Smoke steps must be >=2 and ray batch must be positive')
    text,suffix=render(a.method,scene,a.data_root,a.runtime_root,a.output_root)
    if a.profile=='paper' and (a.steps is not None or a.ray_batch is not None):
        p.error('--steps/--ray-batch belong to --profile smoke; paper settings are read from configs/')
    if a.profile=='smoke':
        from spor.profiles import smoke_config
        text=smoke_config(text,a.method,a.steps or 20,a.ray_batch or 32)
    cfg=a.output_root/'resolved_configs'/a.method/(scene+suffix)
    manifest=a.output_root/'run_manifests'/a.method/(scene+'.json')
    if a.execute and manifest.exists():
        raise FileExistsError('Run already exists; choose another --output-root: '+str(manifest))
    vendor=ROOT/'vendor'/VENDOR[a.method]
    if a.method=='angelo':
        command=[sys.executable,str(vendor/'launch.py'),'--config',str(cfg),'--train','--gpu',a.gpu,
                 '--runs_dir',str(a.output_root/'angelo'/scene/'tensorboard')]
    else:
        command=[sys.executable,str(vendor/'train_ours.py'),'--my-config',str(cfg)]
    report={'mode':'TRAINING' if a.execute else 'DRY_RUN_NO_GPU_NO_TRAINING',
            'method':a.method,'scene':scene,'working_directory':str(vendor),
            'cuda_arch':a.cuda_arch or 'auto-detect-at-execution','config_file':str(cfg),'command':shlex.join(command),
            'automatic_data_preparation':True,'runtime_root':str(a.runtime_root),
            'profile':a.profile,'cache_root':str(a.cache_root),
            'source_config_sha256':hashlib.sha256((ROOT/'configs'/a.method/(scene+suffix)).read_bytes()).hexdigest(),
            'hyperparameters_reestimated':False}
    print(json.dumps(report,indent=2))
    if not a.execute:return
    sys.path.insert(0,str(ROOT))
    from spor.data import Dataset,prepare_scene
    runtime=prepare_scene(Dataset(a.data_root,a.source_map),scene,a.runtime_root,a.cache_root)
    data=json.loads((runtime/'poses/transforms_train.json').read_text())
    if not data['frames']:raise ValueError('Empty training split')
    for f in data['frames']:
        if not Path(f['file_path']).is_file():raise FileNotFoundError(f['file_path'])
    cfg.parent.mkdir(parents=True,exist_ok=True);cfg.write_text(text)
    (a.output_root/a.method/scene).mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    if a.profile=='smoke':
        env.update(SPOR_SMOKE_RAYS=str(a.ray_batch or 32),SPOR_LOW_MEMORY='1',SPOR_SKIP_RENDER='1')
    if a.method!='angelo':env['CUDA_VISIBLE_DEVICES']=a.gpu
    # Hardware/environment correctness must be verified before a long training run.
    probe="import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_capability(0))"
    checked=subprocess.run([sys.executable,'-c',probe],env=dict(env,CUDA_VISIBLE_DEVICES=a.gpu),capture_output=True,text=True)
    if checked.returncode:raise RuntimeError(checked.stderr)
    major,minor=ast.literal_eval(checked.stdout.strip().splitlines()[-1])
    actual_arch=f'{major}{minor}'
    if a.cuda_arch and actual_arch!=a.cuda_arch:raise RuntimeError('CUDA architecture differs from the requested build profile')
    env['TCNN_CUDA_ARCHITECTURES']=actual_arch
    manifest.parent.mkdir(parents=True,exist_ok=True)
    record=dict(report,status='RUNNING',resolved_config_sha256=hashlib.sha256(text.encode()).hexdigest(),
                training_started_unix=time.time())
    manifest.write_text(json.dumps(record,indent=2)+'\n')
    try:
        subprocess.run(command,cwd=str(vendor),env=env,check=True)
    except Exception as error:
        record.update(status='FAILED',error=repr(error));manifest.write_text(json.dumps(record,indent=2)+'\n');raise
    record.update(status='COMPLETE',training_finished_unix=time.time())
    manifest.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
