#!/usr/bin/env python3
"""Export a per-cell table-to-source index, without historical machine paths."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LEGACY='evaluation/reference_implementations/'


def main():
    expected=json.loads((ROOT/'reference/expected_table.json').read_text())
    rows=[]
    for group,methods in expected['groups'].items():
        a=group=='scene001_035'
        for method,values in methods.items():
            for metric,value in zip(expected['metrics'],values):
                if value is None:
                    continue
                level='SAVED_SCORE_AGGREGATION_VERIFIED; fresh portable replay pending'
                if metric in ('psnr','ssim','lpips'):
                    source=LEGACY+'evaluate_intensity_split_groups.py'
                    evidence='intensity_a.csv' if a else 'intensity_b.csv'
                    support='historical intensity masks; Flying explicitly test-GT-fitted'
                elif metric=='hist_psnr' or (a and metric in ('top2_r3','top2_r5')):
                    source=LEGACY+'complete_annotated_table_metrics.py'
                    evidence='waveform_a.csv' if a else 'waveform_b.csv'
                    support='annotation occlusion support; measured front SPL waveform for Hist.PSNR'
                elif metric=='depth_l1_ann' or (a and metric=='coverage'):
                    source=LEGACY+'evaluate_transient_rear_layer_coverage.py'
                    evidence='depth_coverage_a_'+method+'.csv' if a else 'depth_ann_b.csv'
                    support='semantic rear prediction; annotation target; pooled-pixel groupA vs scene macro groupB'
                elif a:
                    source=LEGACY+'evaluate_annotation_derived_pointcloud.py'
                    evidence='annotation_cd_f_a.csv'
                    support='legacy nearest-Top2-to-annotation; candidate-valid target subset; no voxel'
                else:
                    source='tools/evaluate_livox.py; evaluation/kernels.py'
                    evidence='livox_recall_per_frame.csv' if metric in ('top2_r3','top2_r5') else 'livox_geometry_per_frame.csv'
                    support='all valid annotation-layer-projected rear Livox targets; 0.05m point-set voxel'
                    level='PREDICTION_TENSOR_TO_METRIC_REPLAY_VERIFIED_ALL19SCENES'
                rows.append({'scene_group':group,'method':method,'metric':metric,'main_table_value':f'{value:.4f}',
                    'training_config':f'configs/{method}/scene_XXX'+('.yaml' if method=='angelo' else '.ini'),
                    'metric_implementation':source,'saved_evidence':'reference/evidence/'+evidence,
                    'support_notes':support,'verification_level':level,'fresh_training_verified':False})
    assert len(rows)==63
    with (ROOT/'reference/TABLE_LINEAGE.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Exported 63 applicable table cells to reference/TABLE_LINEAGE.csv')


if __name__=='__main__':
    main()
