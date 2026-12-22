# -*- coding: utf-8 -*-
"""
analyze_bulk_signals.py — 30 炮规模下信号 vs H98 标签的一致性验证（2026-12-22）

对 26 炮 h98_index.csv 样本点：插值 BOLO3/SXR10D/CIIIL3 取值，
计算与 H98 的相关、按 H98≥0.7 标签的分离 AUC、阈值判对率；
输出散点图与 CSV。
"""
import os
import csv
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
BULK = os.path.join(HERE, 'paper_results', 'mode_signal_probe', 'bulk')
H98_CSV = os.path.join(HERE, '..', 'profile_nn_data', 'h98_index.csv')

SIGNALS = ['BOLO3', 'SXR10D', 'CIIIL3']


def load_index():
    rows = []
    with open(H98_CSV) as f:
        for r in csv.DictReader(f):
            rows.append({'shot': int(r['shot']), 'time': float(r['time']),
                         'h98': float(r['h98']), 'mode': r['plasma_mode']})
    return rows


def auc_from_labels(labels, s):
    y = np.array([1 if l == 'H' else 0 for l in labels])
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(set(y)) < 2:
        return np.nan
    order = np.argsort(s)
    y = y[order]
    n1, n0 = y.sum(), len(y) - y.sum()
    return (np.arange(1, len(y) + 1)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    index = load_index()
    shots = sorted(set(int(os.path.basename(p).split('_')[0][4:])
                         for p in glob.glob(os.path.join(BULK, 'shot*_EAST_BOLO3.npz'))))
    print(f'参与炮数: {len(shots)}')

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    summary = []
    for si, sig in enumerate(SIGNALS):
        vals, h98s, labels, ts, ss = [], [], [], [], []
        for shot in shots:
            p = os.path.join(BULK, f'shot{shot}_EAST_{sig}.npz')
            d = np.load(p)
            for r in index:
                if r['shot'] != shot:
                    continue
                v = np.interp(r['time'], d['time'], d['signal'])
                vals.append(v)
                h98s.append(r['h98'])
                labels.append('H' if r['h98'] >= 0.7 else 'L')
                ts.append(r['time'])
                ss.append(shot)
        vals, h98s, labels = np.array(vals), np.array(h98s), np.array(labels)
        ok = np.isfinite(vals) & (h98s > 0)
        vals, h98s, labels = vals[ok], h98s[ok], labels[ok]
        rp, _ = pearsonr(vals, h98s)
        rs, _ = spearmanr(vals, h98s)
        a = auc_from_labels(labels, vals)
        summary.append({'signal': sig, 'n': len(vals), 'pearson': rp,
                        'spearman': rs, 'auc': a})

        ax = axes[si]
        colors = {'H': '#CC3311', 'L': '#009988'}
        for m in ('H', 'L'):
            mm = labels == m
            ax.scatter(h98s[mm], vals[mm], s=8, alpha=0.55, color=colors[m],
                       label=f'{m} (n={mm.sum()})')
        ax.set_xlabel('$H_{98}$')
        ax.set_ylabel(sig)
        ax.axvline(0.7, color='grey', ls='--', lw=0.8)
        ax.set_title(f'{sig}: r={rp:.2f}, AUC={a:.3f} (n={len(vals)})', fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    out_png = os.path.join(BULK, 'fig_bulk_validation.png')
    fig.savefig(out_png, dpi=150)
    print('saved', out_png)

    with open(os.path.join(BULK, 'bulk_validation.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['signal', 'n', 'pearson', 'spearman', 'auc'])
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"{s['signal']:10s} n={s['n']:4d} r={s['pearson']:.3f} "
              f"rs={s['spearman']:.3f} AUC={s['auc']:.3f}")


if __name__ == '__main__':
    main()
