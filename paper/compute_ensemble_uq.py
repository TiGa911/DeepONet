# -*- coding: utf-8 -*-
"""
compute_ensemble_uq.py — 集成分散度（UQ 5.3.1/5.3.3，本地零成本）

两部分：
A. 剖面层：测试集每个时间点取 5 架构预测的逐点标准差 σ_ens(ρ)，
   汇总各诊断的带宽均值、芯部/边缘带宽，输出示例图（预测带）。
B. 沉积层：从 all_lhw_metrics.csv 取每个 LHW 点 5 架构 I_LH 的散布
   （min/max/±1σ），与 mtanh 值比较，输出沉积不确定度区间统计与
   剖面边缘带宽 → 沉积散布的关系。

用法：python paper/compute_ensemble_uq.py
输出：paper_results/all_ensemble_uq.csv（剖面层）、
     paper_results/lhw_uncertainty.csv（沉积层）、
     paper_results/figures/fig_ensemble_band.png、
     paper_results/figures/fig_lhw_uncertainty.png
"""

import os
import sys
import csv
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
RESULT_BASE = os.path.join(SCRIPT_DIR, 'paper_results')
FIG_DIR = os.path.join(RESULT_BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

NN_METHODS = ['nn', 'lstm', 'cnn', 'cnn_deeponet', 'transformer']
DIAGS = ['Te', 'ne']


def load_profile(shot, time_dir, method, diag):
    p = os.path.join(RESULT_BASE, str(shot), time_dir, 'profiles',
                     f'{method}_{diag}.npz')
    if not os.path.exists(p):
        return None, None
    d = np.load(p)
    return np.asarray(d['rho'], dtype=np.float64), np.asarray(d['y'], dtype=np.float64)


def discover_points():
    pts = []
    for shot_name in sorted(os.listdir(RESULT_BASE)):
        shot_path = os.path.join(RESULT_BASE, shot_name)
        if not os.path.isdir(shot_path):
            continue
        try:
            shot = int(shot_name)
        except ValueError:
            continue
        for td in sorted(os.listdir(shot_path)):
            if not td.endswith('s') or not os.path.isdir(os.path.join(shot_path, td)):
                continue
            meta_path = os.path.join(shot_path, td, 'metadata.json')
            if not os.path.exists(meta_path):
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            pts.append((shot, td, meta.get('plasma_mode', 'unknown')))
    return pts


def ensemble_band(shot, td, diag):
    """返回 (rho, 中位剖面, σ_ens) 与各架构曲线。"""
    curves = {}
    rho_ref = None
    for m in NN_METHODS:
        rho, y = load_profile(shot, td, m, diag)
        if rho is None:
            continue
        curves[m] = y
        if rho_ref is None:
            rho_ref = rho
    if len(curves) < 3 or rho_ref is None:
        return None
    stack = np.array([curves[m] for m in curves])
    return rho_ref, np.median(stack, axis=0), stack.std(axis=0), stack


def main():
    pts = discover_points()
    print(f'时间点数: {len(pts)}')

    # ---- A. 剖面层 ----
    uq_rows = []
    for shot, td, mode in pts:
        for diag in DIAGS:
            res = ensemble_band(shot, td, diag)
            if res is None:
                continue
            rho, med, sig, stack = res
            core = rho < 0.85
            edge = rho >= 0.85
            row = {
                'shot': shot, 'time_dir': td, 'diag': diag, 'mode': mode,
                'band_mean': float(np.nanmean(sig)),
                'band_core': float(np.nanmean(sig[core])),
                'band_edge': float(np.nanmean(sig[edge])),
                'band_max': float(np.nanmax(sig)),
                'rho_band_max': float(rho[int(np.nanargmax(sig))]),
                'core_value': float(np.nanmedian(med[core])),
            }
            uq_rows.append(row)
    uq_path = os.path.join(RESULT_BASE, 'all_ensemble_uq.csv')
    with open(uq_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(uq_rows[0].keys()))
        w.writeheader()
        w.writerows(uq_rows)
    print(f'剖面层 CSV: {uq_path} ({len(uq_rows)} 行)')

    # 汇总
    for diag in DIAGS:
        sub = [r for r in uq_rows if r['diag'] == diag]
        if not sub:
            continue
        mean_band = np.mean([r['band_mean'] for r in sub])
        mean_core = np.mean([r['band_core'] for r in sub])
        mean_edge = np.mean([r['band_edge'] for r in sub])
        mean_ratio = mean_edge / max(mean_core, 1e-12)
        print(f'{diag}: 全剖面带宽均值 {mean_band:.4f}, 芯部 {mean_core:.4f}, '
              f'边缘 {mean_edge:.4f}（边缘/芯部比 {mean_ratio:.1f}x, n={len(sub)}）')

    # 示例图：H 模点（156400 005.01818s）+ L 模点（156100 003.01853s）
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=300)
    for ax, (shot, td, title) in zip(
            axes[:, 0], [('156400', '005.01818s', 'H-mode example'),
                         ('156100', '003.01853s', 'L-mode example')]):
        for diag, ax_i in zip(DIAGS, axes[:, 0].flatten()):
            pass
    # 直接逐面板画
    examples = [('156400', '005.01818s', 'H-mode'), ('156100', '003.01853s', 'L-mode')]
    for col, (shot, td, mode_name) in enumerate(examples):
        for row, diag in enumerate(DIAGS):
            ax = axes[row, col]
            res = ensemble_band(shot, td, diag)
            if res is None:
                ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes, ha='center')
                continue
            rho, med, sig, stack = res
            ax.fill_between(rho, med - sig, med + sig, color='#5dade2', alpha=0.35,
                            label='$\\pm\\sigma_{\\mathrm{ens}}$')
            for m, c in zip(NN_METHODS, ['#c0392b', '#2471a3', '#148f77',
                                         '#a569bd', '#e67e22']):
                rho_m, y_m = load_profile(shot, td, m, diag)
                if rho_m is not None:
                    ax.plot(rho_m, y_m, lw=0.8, alpha=0.55, color=c)
            ax.plot(rho, med, 'k-', lw=1.4, label='ensemble median')
            ax.set_title(f'{mode_name} {shot} — {diag}')
            ax.set_xlabel('$\\rho$')
            if row == 0:
                ax.legend(fontsize=8, loc='upper right')
    fig.suptitle('Ensemble dispersion of the five architectures (model uncertainty)',
                 fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    band_path = os.path.join(FIG_DIR, 'fig_ensemble_band.png')
    fig.savefig(band_path, bbox_inches='tight')
    plt.close(fig)
    print(f'预测带图: {band_path}')

    # ---- B. 沉积层（从 LHW CSV 取 5 架构散布）----
    lhw_csv = os.path.join(RESULT_BASE, 'all_lhw_metrics.csv')
    if not os.path.exists(lhw_csv):
        print('未找到 all_lhw_metrics.csv，跳过沉积层')
        return
    with open(lhw_csv) as f:
        lhw_rows = list(csv.DictReader(f))
    on_pts = {}
    for r in lhw_rows:
        if abs(float(r['p_in_kw'])) <= 100:
            continue
        key = (r['shot'], r['time_dir'])
        on_pts.setdefault(key, {})[r['method']] = float(r['dI_pct'])

    unc_rows = []
    for key, d in sorted(on_pts.items()):
        if len(d) < 3:
            continue
        vals = np.array(list(d.values()))
        unc_rows.append({
            'shot': key[0], 'time_dir': key[1],
            'I_spread_min_pct': float(vals.min()),
            'I_spread_max_pct': float(vals.max()),
            'I_spread_range_pct': float(vals.max() - vals.min()),
            'I_spread_std_pct': float(vals.std()),
            'I_spread_absmean_pct': float(np.abs(vals).mean()),
        })
    unc_path = os.path.join(RESULT_BASE, 'lhw_uncertainty.csv')
    with open(unc_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(unc_rows[0].keys()))
        w.writeheader()
        w.writerows(unc_rows)
    ranges = [r['I_spread_range_pct'] for r in unc_rows]
    stds = [r['I_spread_std_pct'] for r in unc_rows]
    print(f'\n沉积层: {len(unc_rows)} 个 LHW 点')
    print(f'  5 架构 I_LH 散布: 跨度中位 {np.median(ranges):.1f}pp, '
          f'均值 {np.mean(ranges):.1f}pp, 最大 {np.max(ranges):.1f}pp')
    print(f'  标准差: 中位 {np.median(stds):.1f}pp, 均值 {np.mean(stds):.1f}pp')

    # 剖面边缘带宽 vs 沉积散布（Te）
    te_edge = {f"{r['shot']}|{r['time_dir']}": r['band_edge'] for r in uq_rows
               if r['diag'] == 'Te'}
    xs, ys = [], []
    for r in unc_rows:
        e = te_edge.get(f"{r['shot']}|{r['time_dir']}")
        if e is not None:
            xs.append(e)
            ys.append(r['I_spread_range_pct'])
    if len(xs) >= 5:
        xs = np.array(xs)
        ys = np.array(ys)
        r = np.corrcoef(xs, ys)[0, 1]
        fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
        ax.scatter(xs, ys, s=36)
        ax.set_xlabel('$T_e$ ensemble band, edge region (keV)')
        ax.set_ylabel('$I_{\\mathrm{LH}}$ spread across 5 architectures (pp)')
        ax.set_title(f'Profile uncertainty propagates to LHW deposition '
                     f'(Pearson r = {r:.2f}, n = {len(xs)})')
        fig.tight_layout()
        unc_fig = os.path.join(FIG_DIR, 'fig_lhw_uncertainty.png')
        fig.savefig(unc_fig, bbox_inches='tight')
        plt.close(fig)
        print(f'传播图: {unc_fig} (Pearson r = {r:.2f})')
    else:
        print('传播散点样本不足')


if __name__ == '__main__':
    main()
