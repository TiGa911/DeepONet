# -*- coding: utf-8 -*-
"""
make_mc_figure.py — 学位论文 5.3.2 图：MC Dropout 相对带宽 vs 集成分散度
（图 5.5，输出 paper/paper_results/figures/fig_mc_band.png）

双面板（Te / ne），横轴 5 种方法（ProfileNet/LSTM/Transformer/CNNDeepONet 的
MC Dropout + 五架构集成），纵轴为逐点相对带宽中位（%），柱对 = 芯部/边缘。
"""
import os
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from compute_ensemble_uq import ensemble_band, discover_points

MC_CSV = os.path.join(HERE, 'paper_results', 'mc_dropout.csv')
OUT = os.path.join(HERE, 'paper_results', 'figures', 'fig_mc_band.png')

METHODS = ['ProfileNet', 'LSTM', 'Transformer', 'CNNDeepONet', 'Ensemble']


def mc_relative():
    """MC Dropout：逐点相对带宽（band/预测均值），返回 {diag: {method: (core%, edge%)}}"""
    out = {'Te': {}, 'ne': {}}
    rows = list(csv.DictReader(open(MC_CSV)))
    for arch in METHODS[:-1]:
        for diag in ('Te', 'ne'):
            sub = [r for r in rows if r['arch'] == arch and r['diag'] == diag]
            rc = 100 * np.array([float(r['band_core']) / max(float(r['pred_core_mean']), 1e-9)
                                 for r in sub])
            re_ = 100 * np.array([float(r['band_edge']) / max(float(r['pred_edge_mean']), 1e-9)
                                  for r in sub])
            out[diag][arch] = (float(np.median(rc)), float(np.median(re_)))
    return out


def ens_relative():
    """集成：逐点相对带宽 = band / 五模型中位剖面，返回 {diag: (core%, edge%)}"""
    out = {}
    for diag in ('Te', 'ne'):
        rc, re_ = [], []
        for shot, td, _mode in discover_points():
            res = ensemble_band(shot, td, diag)
            if res is None:
                continue
            rho, med, sig, _stack = res
            if len(sig) < 2:
                continue
            core, edge = rho < 0.85, rho >= 0.85
            rc.append(100 * np.nanmean(sig[core]) / max(np.nanmedian(med[core]), 1e-9))
            re_.append(100 * np.nanmean(sig[edge]) / max(np.nanmedian(med[edge]), 1e-9))
        out[diag] = (float(np.median(rc)), float(np.median(re_)))
    return out


def main():
    mc = mc_relative()
    ens = ens_relative()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=False)
    x = np.arange(len(METHODS))
    w = 0.36
    colors = {'core': '#4477AA', 'edge': '#DDAA33'}
    labels = {'core': r'$\rho<0.85$ (core)', 'edge': r'$\rho\geq0.85$ (edge)'}

    for ax, diag in zip(axes, ('Te', 'ne')):
        core_vals, edge_vals = [], []
        for m in METHODS:
            if m == 'Ensemble':
                c, e = ens[diag]
            else:
                c, e = mc[diag][m]
            core_vals.append(c)
            edge_vals.append(e)
        b1 = ax.bar(x - w / 2, core_vals, w, color=colors['core'], label=labels['core'])
        b2 = ax.bar(x + w / 2, edge_vals, w, color=colors['edge'], label=labels['edge'])
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f'{b.get_height():.1f}', (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS, fontsize=8)
        ax.set_ylabel('relative band (%)', fontsize=9)
        ax.set_title(f'({chr(97)}) $T_e$' if diag == 'Te' else f'({chr(98)}) $n_e$', fontsize=10)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        ax.tick_params(axis='y', labelsize=8)

    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Per-point relative half-width (median): MC Dropout vs ensemble',
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print('saved:', OUT)

    for diag in ('Te', 'ne'):
        print(diag, {m: (mc[diag][m] if m != 'Ensemble' else ens[diag]) for m in METHODS})


if __name__ == '__main__':
    main()
