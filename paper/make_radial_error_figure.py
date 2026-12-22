# -*- coding: utf-8 -*-
"""
make_radial_error_figure.py — 学位论文 4.1 图：选定模型的径向误差分布
（Te→CNN-1D、ne→ProfileNet、Ti→LSTM；逐 0.05 宽 ρ 区间的平均 |pred−ref| 与相对误差）
输出 paper/paper_results/figures/fig_radial_error.png
"""
import os
import glob
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'paper_results')
OUT = os.path.join(BASE, 'figures', 'fig_radial_error.png')

SEL = {'Te': ('cnn', '#4477AA', r'$T_e$ (CNN-1D)'),
       'ne': ('nn', '#EE7733', r'$n_e$ (ProfileNet)'),
       'Ti': ('lstm', '#009988', r'$T_i$ (LSTM)')}
BINS = np.arange(0, 1.001, 0.05)
CENTERS = (BINS[:-1] + BINS[1:]) / 2


def collect():
    acc = {d: {'err': np.zeros(len(BINS) - 1), 'ref': np.zeros(len(BINS) - 1),
               'n': 0} for d in SEL}
    for shot_dir in sorted(glob.glob(os.path.join(BASE, '[0-9]*'))):
        for td in sorted(os.listdir(shot_dir)):
            p = os.path.join(shot_dir, td, 'profiles')
            if not os.path.isdir(p):
                continue
            for diag, (m, _, _) in SEL.items():
                ref = os.path.join(p, f'mtanh_{diag}.npz')
                fp = os.path.join(p, f'{m}_{diag}.npz')
                if not (os.path.exists(ref) and os.path.exists(fp)):
                    continue
                yref, y = np.load(ref)['y'], np.load(fp)['y']
                rho = np.linspace(0, 1, len(yref))
                for i in range(len(BINS) - 1):
                    sel = (rho >= BINS[i]) & (rho < BINS[i + 1])
                    acc[diag]['err'][i] += np.mean(np.abs(y[sel] - yref[sel]))
                    acc[diag]['ref'][i] += np.mean(np.abs(yref[sel]))
                acc[diag]['n'] += 1
    return acc


def main():
    acc = collect()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for diag, (_, color, label) in SEL.items():
        err = acc[diag]['err'] / acc[diag]['n']
        ref = acc[diag]['ref'] / acc[diag]['n']
        rel = 100 * err / np.maximum(ref, 1e-9)
        axes[0].plot(CENTERS, err, '-o', ms=3, lw=1.2, color=color, label=label)
        axes[1].plot(CENTERS, rel, '-o', ms=3, lw=1.2, color=color, label=label)
    axes[0].set_xlabel(r'$\rho$')
    axes[0].set_ylabel(r'mean $|\hat{y}-y_{\mathrm{ref}}|$')
    axes[0].set_title('(a) absolute error')
    axes[1].set_xlabel(r'$\rho$')
    axes[1].set_ylabel('relative error (%)')
    axes[1].set_title('(b) relative error')
    axes[1].legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.axvline(0.85, color='grey', ls='--', lw=0.8)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print('saved:', OUT, '| n =', {d: acc[d]['n'] for d in SEL})


if __name__ == '__main__':
    main()
