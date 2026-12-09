#!/usr/bin/env python3
"""Verify published-number aggregation only; this does not train or render models."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'reference/evidence'
LABELS={'TransientNeRF':'nerf','TransientAngelo':'angelo','Flying with Photons':'flying'}


def rows(name):
    with (E/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def number(v):
    try:
        v=float(v)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None


def avg(values):
    vv=[number(v) for v in values];vv=[v for v in vv if v is not None]
    return statistics.mean(vv) if vv else None


def method(r):return LABELS.get(r['method'],r['method'])


def subset(name,m):return [r for r in rows(name) if method(r)==m]


def scene_macro(name,m,key):
    rr=[r for r in subset(name,m) if r['status']=='OK']
    scene_values={}
    for r in rr:scene_values.setdefault(r['scene'],[]).append(r.get(key))
    return avg(avg(v) for v in scene_values.values())


def value(group,m,metric):
    a=group=='scene001_035'
    if metric in ('psnr','ssim','lpips'):
        key={'psnr':'psnr_valid','ssim':'ssim','lpips':'lpips'}[metric]
        return avg(r[key] for r in subset('intensity_a.csv' if a else 'intensity_b.csv',m))
    if metric=='hist_psnr':return avg(r['normalized_hist_psnr'] for r in subset('waveform_a.csv' if a else 'waveform_b.csv',m))
    if metric in ('top2_r3','top2_r5'):
        if a:return avg(r['top2_occ_recall_at%dbin_check'%(3 if metric=='top2_r3' else 5)] for r in subset('waveform_a.csv',m))
        return scene_macro('livox_recall_per_frame.csv',m,metric)
    if a and metric in ('depth_l1_ann','coverage'):
        rr=rows('depth_coverage_a_'+m+'.csv')
        target=sum(int(r['target_pixels']) for r in rr)
        covered=sum(int(r['covered_pixels']) for r in rr)
        if metric=='coverage':return covered/target
        error=sum((number(r['conditional_depth_l1_m_micro']) or 0)*int(r['covered_pixels']) for r in rr)
        return error/covered
    if not a and metric=='depth_l1_ann':return avg(r['depth_lann_m'] for r in subset('depth_ann_b.csv',m))
    if a and metric in ('cd_l1','fscore05'):
        key='chamfer_l1_m' if metric=='cd_l1' else 'fscore_0p5m'
        return avg(r[key] for r in subset('annotation_cd_f_a.csv',m))
    if not a and metric in ('depth_l1_proj_gt','coverage','cd_l1','fscore05'):
        key={'depth_l1_proj_gt':'depth_l1_m','coverage':'coverage','cd_l1':'cd_l1_m','fscore05':'fscore_0p5m'}[metric]
        return scene_macro('livox_geometry_per_frame.csv',m,key)
    return None


def audit():
    expected=json.loads((ROOT/'reference/expected_table.json').read_text())
    checks=[]
    for group,methods in expected['groups'].items():
        for m,values in methods.items():
            for key,want in zip(expected['metrics'],values):
                if want is None:continue
                got=value(group,m,key)
                ok=got is not None and format(got,'.4f')==format(float(want),'.4f')
                checks.append({'group':group,'method':m,'metric':key,'expected':want,'reaggregated':got,'match_4dec':ok})
    assert len(checks)==63
    return {'status':'PASS' if all(r['match_4dec'] for r in checks) else 'FAIL',
            'matched_cells':sum(r['match_4dec'] for r in checks),'applicable_cells':63,
            'verification_level':'saved-metric aggregation, not fresh model execution',
            'fresh_training_or_inference_verified':False,'checks':checks}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path)
    a=p.parse_args();result=audit()
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
    for r in result['checks']:
        if not r['match_4dec']:print('MISMATCH',r)
    if result['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
