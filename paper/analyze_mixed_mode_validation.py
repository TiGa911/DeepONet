# -*- coding: utf-8 -*-
"""
analyze_mixed_mode_validation.py — 混合模式留出炮上的分类器-SXR 交叉验证（2026-12-28）

对 15 个新留出混合炮（150086-150921，筛选自 screen_mixed_mode_shots.py）：
  1) 十头集成 P(H)（profile_nn_models_mode，组合损失检查点）；
  2) 炮内 z-score 的 SXR10D 在各时间点的值；
  3) 统计：P(H)-SXR 相关（Spearman，池化与逐炮均值）、
     SXR 对 H98 标签的 AUC、P(H) 对标签的 AUC、逐炮排序正确率；
  4) 图：P(H) vs SXR(z) 散点（按标签着色）。

输出 paper_results/mixed_mode_probe/：
  mixed_validation.csv + fig_mixed_validation.png
"""
import os
import sys
import csv
import re
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import torch  # noqa: E402
from eval_mode_classifier import load_models, predict  # noqa: E402

RESULTS = os.path.join(SCRIPT_DIR, 'paper_results')
PROBE = os.path.join(RESULTS, 'mixed_mode_probe')
MODELS = os.path.join(SCRIPT_DIR, '..', 'profile_nn_models_mode_v3')
SHOTS = [150086, 150087, 150088, 150618, 150620, 150648, 150664, 150686,
         150763, 150776, 150778, 150789, 150872, 150886, 150921]


def parse_time(td):
    m = re.match(r'(\d+)\.(\d+)s', td)
    if not m:
        m = re.match(r'(\d+)\.(\d+)', td)
    return int(m.group(1)) + int(m.group(2)) / 10 ** len(m.group(2))


def auc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(set(y)) < 2:
        return np.nan
    o = np.argsort(s)
    y = y[o]
    n1, n0 = y.sum(), len(y) - y.sum()
    return (np.arange(1, len(y) + 1)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    print('加载模式头模型...')
    models = load_models(MODELS, ckpt_suffix='')
    if len(models) < 10:
        print(f'[WARN] 只加载了 {len(models)} 个模型')

    rows = []
    for shot in SHOTS:
        shot_dir = os.path.join(RESULTS, str(shot))
        if not os.path.isdir(shot_dir):
            print(f'{shot}: 目录缺失，跳过')
            continue
        sxr = np.load(os.path.join(PROBE, f'shot{shot}_EAST_SXR10D.npz'))
        sxr_t, sxr_y = sxr['time'], sxr['signal']
        z_sxr = (sxr_y - sxr_y.mean()) / (sxr_y.std() + 1e-9)
        for td in sorted(os.listdir(shot_dir)):
            tdp = os.path.join(shot_dir, td)
            meta_path = os.path.join(tdp, 'metadata.json')
            if not os.path.isdir(tdp) or not os.path.exists(meta_path):
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            t = parse_time(td)
            # 十头集成 P(H)
            probs = []
            for (arch, diag), model in models.items():
                p = predict(model, arch, diag, tdp)
                if p is not None:
                    probs.append(p)
            if not probs:
                continue
            p_h = float(np.mean(probs))
            sxr_z = float(np.interp(t, sxr_t, z_sxr))
            rows.append({'shot': shot, 'time_dir': td, 'time': t,
                         'mode': meta.get('plasma_mode', 'unknown'),
                         'h98': meta.get('h98', np.nan),
                         'p_h': p_h, 'sxr_z': sxr_z, 'n_heads': len(probs)})
            print(f'{shot} {td:12s} mode={meta.get("plasma_mode","?"):7s} '
                  f'H98={meta.get("h98", float("nan")):.3f} P(H)={p_h:.3f} '
                  f'SXR(z)={sxr_z:+.3f}')

    if not rows:
        print('无有效点，退出')
        return
    with open(os.path.join(PROBE, 'mixed_validation.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 统计 ----
    labeled = [r for r in rows if r['mode'] in ('H', 'L')]
    p_h = np.array([r['p_h'] for r in rows])
    sxr = np.array([r['sxr_z'] for r in rows])
    labels = np.array([1 if r['mode'] == 'H' else 0 for r in labeled])
    print(f'\n总点数 {len(rows)}；带标签 {len(labeled)} '
          f'（H {labels.sum():.0f} / L {len(labels) - labels.sum():.0f}）')

    r_all, pv = spearmanr(p_h, sxr)
    print(f'P(H) vs SXR(z) Spearman r = {r_all:.3f} (p = {pv:.4f})')

    # 逐炮相关（仅混合炮）
    rs = []
    for shot in SHOTS:
        sub = [r for r in rows if r['shot'] == shot]
        if len({r['mode'] for r in sub}) < 2 or len(sub) < 4:
            continue
        a = np.array([r['p_h'] for r in sub])
        b = np.array([r['sxr_z'] for r in sub])
        rs.append(spearmanr(a, b)[0])
    print(f'逐炮 Spearman（{len(rs)} 个混合炮）: 均值 {np.mean(rs):+.3f}，'
          f'中位 {np.median(rs):+.3f}')

    if len(labeled) >= 6:
        lp = np.array([r['p_h'] for r in labeled])
        ls_arr = np.array([r['sxr_z'] for r in labeled])
        print(f'AUC: P(H)={auc(labels, lp):.3f} | SXR(z)={auc(labels, ls_arr):.3f}')

    # 逐炮排序正确率（炮内 H 点应高于 L 点）
    rank_ok_p, rank_ok_s, rank_total = 0, 0, 0
    for shot in SHOTS:
        sub = [r for r in rows if r['shot'] == shot]
        hs = [r for r in sub if r['mode'] == 'H']
        ls_pts = [r for r in sub if r['mode'] == 'L']
        if not hs or not ls_pts:
            continue
        rank_total += 1
        if min(r['p_h'] for r in hs) > max(r['p_h'] for r in ls_pts):
            rank_ok_p += 1
        if min(r['sxr_z'] for r in hs) > max(r['sxr_z'] for r in ls_pts):
            rank_ok_s += 1
    print(f'逐炮排序正确率: P(H) {rank_ok_p}/{rank_total} | '
          f'SXR {rank_ok_s}/{rank_total}')

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = {'H': '#CC3311', 'L': '#009988', 'unknown': '#888888'}
    for r in rows:
        axes[0].scatter(r['sxr_z'], r['p_h'], s=22, alpha=0.7,
                        color=colors.get(r['mode'], '#888888'))
    axes[0].set_xlabel('SXR10D (per-shot z)')
    axes[0].set_ylabel(r'ensemble $P$(H)')
    axes[0].set_title(f'P(H) vs SXR: r = {r_all:.2f} (n = {len(rows)})', fontsize=10)
    for r in rows:
        c = {'H': '#CC3311', 'L': '#009988', 'unknown': '#888888'}[r['mode']]
        axes[1].scatter(r['h98'] if np.isfinite(r['h98']) else 0, r['sxr_z'],
                        s=22, alpha=0.7, color=c)
    axes[1].set_xlabel('$H_{98}$')
    axes[1].set_ylabel('SXR10D (per-shot z)')
    axes[1].set_title(f'SXR vs H98 labels: AUC = {auc(labels, ls_arr):.2f}', fontsize=10)
    axes[1].axvline(0.7, color='grey', ls='--', lw=0.8)
    fig.tight_layout()
    out_png = os.path.join(PROBE, 'fig_mixed_validation.png')
    fig.savefig(out_png, dpi=150)
    print('saved', out_png)


if __name__ == '__main__':
    main()
