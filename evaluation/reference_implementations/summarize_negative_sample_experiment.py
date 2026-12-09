#!/usr/bin/env python3
"""Summarize completed negative-sample audit without reopening giant peak files."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from run_negative_sample_experiment import decode_annotation


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader(); w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    out = args.out
    main_df = pd.read_csv(out / 'A_per_scene_frame_metrics.csv')
    sens = pd.read_csv(out / 'sensitivity_analysis.csv')
    input_df = pd.read_csv(out / 'input_audit.csv')
    if len(main_df) != 1818 or len(sens) != 16362:
        raise ValueError(f'Unexpected completed row counts: {len(main_df)}, {len(sens)}')
    rows = []
    for (partition, method, threshold, k), group in sens.groupby(
            ['partition','method','threshold','k_bins'], sort=True):
        scene_recall = group.groupby('scene').recall.mean()
        scene_unmatched = group.groupby('scene').unmatched_peaks.mean()
        n = int(group.positives.sum())
        rows.append({'partition':partition,'method':method,'threshold':threshold,'k_bins':k,
                     'scenes':group.scene.nunique(),'frames':len(group),'positive_pixels':n,
                     'recall_scene_macro':scene_recall.mean(),
                     'recall_pixel_micro':group.tp.sum()/n,
                     'unmatched_peaks_per_frame_scene_macro':scene_unmatched.mean(),
                     'unmatched_peaks_per_1000_positive_pixel_micro':group.unmatched_peaks.sum()*1000/n,
                     'pixels_with_any_unmatched_micro':group.pixels_with_any_unmatched_peak.sum()/n,
                     'peaks_per_positive_pixel_micro':group.all_detected_peaks.sum()/n,
                     'matched_event_tp':int(group.tp.sum()),'missed_event_fn':int(group.fn.sum()),
                     'extra_peaks_within_target':int(group.extra_peaks_within_target.sum()),
                     'foreground_ambiguous_pixels':int(group.foreground_ambiguous_pixels.sum()),
                     'foreground_resolved_pixels':int(group.foreground_resolved_pixels.sum())})
    write_csv(out / 'A_sensitivity_summary.csv', rows)
    summary = pd.DataFrame(rows)
    paired = {(int(x.scene),int(x.test_index)) for x in main_df.itertuples()}
    skipped = []
    for x in input_df[input_df.method.eq('nerf')].itertuples():
        key = (int(x.scene), int(x.test_index))
        if key in paired:
            continue
        if not x.annotation_exists:
            skipped.append({'scene':x.scene,'test_index':x.test_index,'reason':'missing_annotation',
                            'mask_positive':None,'invalid_rear_pixels':None,'offset_or_gate_excluded':None})
        else:
            row = x._asdict()
            decoded = decode_annotation(row)
            reason = ('zero_positive_mask' if decoded['mask_positive'] == 0
                      else 'no_valid_rear_interval' if decoded['rear_invalid_count'] == decoded['mask_positive']
                      else 'all_outside_offset_or_common_gate')
            skipped.append({'scene':x.scene,'test_index':x.test_index,'reason':reason,
                            'mask_positive':decoded['mask_positive'],
                            'invalid_rear_pixels':decoded['rear_invalid_count'],
                            'offset_or_gate_excluded':decoded['offset_or_gate_excluded_count']})
    write_csv(out / 'A_excluded_frames.csv', skipped)
    b_rows = [{'stage':'B_verified_negative','reviewed_candidate_scenes':2,
               'human_confirmed_scenes':0,'human_confirmed_frames':0,
               'verified_negative_pixels':0,'negative_pixel_fpr':'NA',
               'false_positive_peaks_per_1000_negative':'NA',
               'specificity':'NA','status':'not_computed_no_verified_negative_mask'}]
    write_csv(out / 'B_summary.csv', b_rows)
    with (out / 'README_experiment.md').open('w') as f:
        f.write('''# SPOR 负样本与完整波形峰值实验（2026-10-26）

只使用正文采用的三个 transient baseline 已保存预测，不重新训练。预测目录按 `results_offsetcorrected_final/annotated/<method>/<scene>/summary.json` 固定；`input_audit.csv` 列出每个 held-out test frame、预测、原始 SPL 直方图和人工标注路径。原始 test split 由 `transforms_test.json` 核实。原预测格式样本为 NeRF `(192,256,672,3)`、Angelo `(192,256,672)`、Flying `(192,256,672,1)`；运行时所有纳入的张量在通道合并后均校验为 `(192,256,672)`。NeRF RGB 三通道取均值，Flying 单通道压缩；空间插值规则复用正文评估代码。

## A：预测全时间门检峰

在同一有效门 1–670 bin，对每像素完整预测曲线按正文协议高斯平滑 σ=3 bin、局部峰高度≥自身最大值 5% 检测**全部**峰；没有 Top-2 截断，也没有用后景区间预筛预测。然后用旧版人工标注 `output/scene_*` 的后景语义标签连续段作为闭区间 `[L,H]`，通过对应 `shift / 0.11242217175` 映射到模型时间轴。一个目标事件只匹配幅值最高的一个候选峰；主容差 ±3 bin，敏感性 ±5/±10 bin。剩余峰只在有可信 `foreground` 语义区间的像素中，排除前景区间后计作 **annotation-relative unmatched peak**；没有前景角色/有效区间的像素单列为 `foreground_ambiguous`，其未匹配峰不冒称 FP。若预测波形非有限则整行记无效、无匹配；负值按正文评估规则截为 0，但计数单列。全零行记 FN，不是成功的无假阳性。

主结果见 `A_summary.csv`、`A_per_scene_metrics.csv`、`A_per_scene_frame_metrics.csv`；1%/5%/10% 阈值与 k=3/5/10 见 `A_sensitivity_summary.csv`。`A_unfiltered_peaks.csv.gz` 保存主设置的**所有**检测峰，`A_peak_matching_details.csv.gz` 保存逐正样本像素匹配状态；采用 gzip 是因为完整 CSV 体量巨大（峰文件约 5.2 GB 压缩）。`figures_A/` 是事先由标注支持选择固定像素的例图，曲线归一化仅用于显示。

## B：独立空间负样本

`B_negative_region_review_sheet_v3/` 提供 Scene 044/048 的原始测量强度、人工 mask 与独立后视 SPL 投影覆盖对照，**不是已经核验的负样本 mask**。投影空洞、mask 外区域和未标注区域都保持 unknown。设备 XYZ 测距映射与跨视角参考质量尚有未解决问题，也没有研究者按独立证据确认任何“目标不存在”的 ROI。因此 `B_summary.csv` 明确记录 verified-negative FPR/Specificity 为 NA；没有生成 `B_verified_negative_masks/` 或虚构 B 指标。早期 v1/v2 复核图的灰度显示范围不合适，v3 改为原始 transient 积分强度并作为正式复核图，保留旧版本供审计。

## 汇总口径与限制

先逐帧、再逐 scene 宏平均 Recall 和每帧未匹配峰；每千正样本像素峰数和含未匹配峰像素比例另报 pooled/micro。两组分别为 001–035、036–054，不混合 A/B 支持集。严格要求标注后景语义区间，且像素校准有效并处于共同时间门，因此最终 606 个 held-out 测试帧/方法，少于正文某些指标使用的帧数；`A_excluded_frames.csv` 列明 21 个未纳入帧，不能把这里的 Recall 与正文 Top-2 R@3/5 直接作同定义数值比较。此次未运行 σ=1/5 的全场景平滑敏感性；已完成固定 σ=3 的阈值和匹配容差敏感性。Flying 在 gamma 压缩波形域检测峰，和正文峰指标一致，但 5% 相对阈值在不同波形域的物理含义不完全相同；巨量未匹配峰不能直接称为真实错误表面。

本轮只读原始数据、标注和预测，所有新文件均写入本实验目录。具体问题和解读见 `RESULTS.md`。
''')
    main_rows = summary[(summary.threshold.eq(.05)) & (summary.k_bins.eq(3))]
    with (out / 'RESULTS.md').open('w') as f:
        f.write('# SPOR 负样本实验结果与问题记录\n\n')
        f.write('**结论：**A 部分已经在与正文相同的三种模型预测版本上完成；不按标注后景区间预筛预测峰。B 部分没有经独立参考和人工确认的可靠负样本，故**没有** verified-negative FPR 数字。不能把 A 的未匹配峰说成物理真值假阳性。\n\n')
        f.write('| 场景组 | 方法 | scene 宏平均 Recall@3/5/10 | 未匹配峰/帧（scene 宏平均） | 未匹配峰/千标注正像素（micro） | 有未匹配峰的正像素（micro） |\n|---|---|---:|---:|---:|---:|\n')
        for r in main_rows.itertuples():
            g = summary[(summary.partition.eq(r.partition)) & (summary.method.eq(r.method)) & (summary.threshold.eq(.05))]
            recalls = [float(g[g.k_bins.eq(k)].recall_scene_macro.iloc[0]) for k in (3,5,10)]
            f.write(f'| {r.partition} | {r.method} | {recalls[0]:.4f} / {recalls[1]:.4f} / {recalls[2]:.4f} | {r.unmatched_peaks_per_frame_scene_macro:.1f} | {r.unmatched_peaks_per_1000_positive_pixel_micro:.1f} | {r.pixels_with_any_unmatched_micro:.3f} |\n')
        f.write('\n5% 阈值时，Flying 的平均检测峰数约为每正像素 24–26 个，显著多于 NeRF/Angelo 的约 2–4 个；部分额外峰可能源于其 gamma 压缩预测域、弱幅度结构或模型伪峰。该统计是对人工标注**相对**的、参数敏感的峰行为，不能单凭它断言这些都是物理上虚假的后景。\n\n')
        f.write('## 阈值敏感性（σ=3，k=3）\n\n| 场景组 | 方法 | Recall 1% / 5% / 10% | 未匹配峰/千正像素 1% / 5% / 10% |\n|---|---|---:|---:|\n')
        for r in main_rows.itertuples():
            g = summary[(summary.partition.eq(r.partition)) & (summary.method.eq(r.method)) & (summary.k_bins.eq(3))]
            g = g.set_index('threshold')
            recalls = [g.loc[t,'recall_scene_macro'] for t in (.01,.05,.10)]
            extras = [g.loc[t,'unmatched_peaks_per_1000_positive_pixel_micro'] for t in (.01,.05,.10)]
            f.write(f'| {r.partition} | {r.method} | {recalls[0]:.3f} / {recalls[1]:.3f} / {recalls[2]:.3f} | {extras[0]:.0f} / {extras[1]:.0f} / {extras[2]:.0f} |\n')
        f.write(f'\n## 纳入与缺失\n\n输入审计有 627 个测试帧×3 方法；其中 3 帧缺人工标注，另外 18 帧虽有文件但没有满足本实验“单段后景区间 + 有效校准 + 共同时间门”的正样本，所以每个方法纳入 606 帧。两组分别为 385/221 帧、35/19 scenes。排除细目见 `A_excluded_frames.csv`。前景身份不确定的正像素约 10.4%，未在这些像素上判定 annotation-relative FP；详见主 CSV 的计数。\n\n')
        f.write('## B 部分与实验问题\n\n没有任何 `verified_negative_mask` 被独立核验，因此 verified-negative pixels=0，FPR、每千负像素峰数和 specificity 均为 **NA**。`B_negative_region_review_sheet_v3/` 仅供后续研究者根据独立几何与可见性证据审核；投影缺点或 mask 外不能自动当负样本。现有设备 XYZ↔直方图测距映射与全局配准记录未完全解决，进一步限制了 B 的强结论。\n\n')
        f.write('已知协议差异：本文 A 检测全时间门所有峰，并用标注的**后景区间**而非正文 Top-2 与代表 bin 匹配，所以 Recall 不应要求等于正文数字。对于标注前景区间不可靠的像素，峰被标记为未分类而非 FP。已完成 σ=3、阈值 1/5/10%、k=3/5/10；尚未完成 σ=1/5 全场景敏感性。早期 B 复核图 v1/v2 因设备 GrayImage 近黑而不可读，v3 用原始 transient 积分强度修正，仅改变展示，不改变任何统计。没有重新训练、覆盖旧评测或修改原始文件。\n')
    (out / 'run_log.txt').write_text(
        f'A full-waveform run completed: {len(main_df)} method-frames; '
        f'{len(sens)} sensitivity rows; {len(skipped)} excluded test frames.\n'
        'Input data, original annotations, model predictions and paper result files read-only.\n'
        'B verified-negative FPR intentionally not computed without human-confirmed masks.\n')
    print(out)


if __name__ == '__main__':
    main()
