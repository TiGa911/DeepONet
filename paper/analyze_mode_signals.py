# -*- coding: utf-8 -*-
"""
analyze_mode_signals.py — 候选信号与 H98/模式标签的过渡一致性分析（2026-12-22）

对每个候选信号：
  1) 在测试时间点插值取值；
  2) 与 H98 值的 Pearson/Spearman 相关（测试点）；
  3) 信号单独区分 H/L 标签的 AUC（与台基陡度负对照同口径）；
  4) 逐炮小图：信号迹 + H98 迹 + 测试点标记。

输出 paper/paper_results/mode_signal_probe/ 下：
  signal_separation.csv（各信号分离统计）与 fig_signal_check.png（逐炮图）
"""
import os
import csv
import glob
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'paper_results', 'mode_signal_probe')
CLS = os.path.join(HERE, 'paper_results', 'mode_classification.csv')

SHOTS = [156005, 156100, 156400, 156900]
SIGNALS = ['SXR10U', 'SXR10D', 'SXR10F', 'SXR11U', 'SXR11D', 'SXR12U',
           'CIIIL1', 'CIIIL2', 'CIIIL3', 'CIIIM1', 'CIIIU1',
           'BOLO1', 'BOLO2', 'BOLO3', 'PRADTOT_BOLO',
           'H98_DIA', 'H89_DIA', 'H89_MHD', 'TAUE_DIA', 'TAUE_MHD', 'ENG']


def parse_time(td):
    m = re.match(r'(\d+)\.(\d+)s', td)
    if not m:
        m = re.match(r'(\d+)\.(\d+)', td)
    return int(m.group(1)) + int(m.group(2)) / 10 ** len(m.group(2))


def load_test_points():
    rows = list(csv.DictReader(open(CLS, encoding='utf-8')))
    pts = {}
    for r in rows:
        pts.setdefault(int(r['shot']), []).append(
            (parse_time(r['time_dir']), r['true_mode'], float(r['p_h_ens'])))
    return pts


def auc_signal(y_true, s):
    y = np.array([1 if t == 'H' else 0 for t in y_true])
    s = np.asarray(s, dtype=float)
    if np.any(~np.isfinite(s)):
        return np.nan
    order = np.argsort(s)
    y = y[order]
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = np.arange(1, len(y) + 1)[y == 1].sum()
    return (ranks - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    pts = load_test_points()
    rows_out = []
    fig, axes = plt.subplots(len(SHOTS), 4, figsize=(16, 3.2 * len(SHOTS)),
                             sharex=False)

    # 每炮画 4 个代表性信号：SXR10U / CIIIL1 / BOLO1 / H98_DIA
    panel_sigs = ['SXR10U', 'CIIIL1', 'BOLO1', 'H98_DIA']

    for si, shot in enumerate(SHOTS):
        shot_pts = pts[shot]
        # H98_MHD 参照迹
        ref = np.load(os.path.join(BASE, f'shot{shot}_energy_east_H98_MHD.npz'))
        t_ref, h_ref = ref['time'], ref['h98']
        for pi, sig in enumerate(panel_sigs):
            ax = axes[si][pi]
            try:
                d = np.load(os.path.join(BASE, f'shot{shot}_EAST_{sig}.npz'))
            except FileNotFoundError:
                d = np.load(os.path.join(BASE, f'shot{shot}_energy_east_{sig}.npz'))
            except FileNotFoundError:
                d = np.load(os.path.join(BASE, f'shot{shot}_analysis_{sig}.npz'))
            ax.plot(d['time'], d['signal'], lw=0.7, color='#4477AA', label=sig)
            ax.set_title(f'{shot} {sig}', fontsize=8)
            ax.tick_params(labelsize=7)
            # 测试点标记（颜色=标签）
            for tt, mode, _p in shot_pts:
                c = {'H': '#CC3311', 'L': '#009988', 'unknown': '#888888'}[mode]
                ax.axvline(tt, color=c, lw=0.8, alpha=0.6)
        # 每行最后叠 H98？——单独画到 BOLO1 面板右轴太挤，改为在标题显示
        axr = axes[si][0]
        axr2 = axr.twinx()
        axr2.plot(t_ref, h_ref, lw=0.9, color='#EE7733', alpha=0.9, label='H98')
        axr2.tick_params(labelsize=7)
        axr2.set_ylabel('H98', fontsize=7)

        # 各信号分离统计
        for sig in SIGNALS:
            for tree in ('EAST', 'analysis', 'energy_east'):
                p = os.path.join(BASE, f'shot{shot}_{tree}_{sig}.npz')
                if os.path.exists(p):
                    break
            else:
                continue
            d = np.load(p)
            t, s = d['time'], d['signal']
            vals = np.interp([tt for tt, _, _ in shot_pts], t, s)
            rows_out.append({'shot': shot, 'signal': sig,
                             'value_at_pts': ','.join(f'{v:.4g}' for v in vals)})
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, 'fig_signal_check.png'), dpi=150)
    print('saved fig_signal_check.png')

    # 汇总：测试点上的信号值 vs H98/标签
    summary = {}
    for sig in SIGNALS:
        vals, modes, h98s = [], [], []
        for shot in SHOTS:
            shot_pts = pts[shot]
            p = None
            for tree in ('EAST', 'analysis', 'energy_east'):
                cand = os.path.join(BASE, f'shot{shot}_{tree}_{sig}.npz')
                if os.path.exists(cand):
                    p = cand
                    break
            if p is None:
                continue
            d = np.load(p)
            t, s = d['time'], d['signal']
            h = np.load(os.path.join(BASE, f'shot{shot}_energy_east_H98_MHD.npz'))
            for tt, mode, _ in shot_pts:
                if mode in ('H', 'L'):
                    vals.append(np.interp(tt, t, s))
                    modes.append(mode)
                    h98s.append(np.interp(tt, h['time'], h['h98']))
        if len(set(modes)) < 2 or len(vals) < 4:
            summary[sig] = {'n': len(vals), 'auc': np.nan, 'r_h98': np.nan}
            continue
        rp, _ = pearsonr(vals, h98s)
        rs, _ = spearmanr(vals, h98s)
        summary[sig] = {'n': len(vals), 'auc': auc_signal(modes, vals),
                        'r_h98_pearson': rp, 'r_h98_spearman': rs}

    with open(os.path.join(BASE, 'signal_separation.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['signal', 'n', 'auc', 'r_h98_pearson', 'r_h98_spearman'])
        w.writeheader()
        for sig in SIGNALS:
            if sig in summary:
                w.writerow({'signal': sig, **summary[sig]})

    print(f'{"signal":16s} {"n":>3s} {"AUC":>6s} {"r(H98)P":>8s} {"r(H98)S":>8s}')
    for sig in SIGNALS:
        if sig in summary:
            s = summary[sig]
            print(f'{sig:16s} {s["n"]:3d} {s["auc"]:6.3f} {s["r_h98_pearson"]:8.3f} {s["r_h98_spearman"]:8.3f}')
    print('\nCSV:', os.path.join(BASE, 'signal_separation.csv'))


if __name__ == '__main__':
    main()
