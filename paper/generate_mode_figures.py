# -*- coding: utf-8 -*-
"""
generate_mode_figures.py — PPCF 模式分类研究三张图

  fig_mode_validation.png    — 逐炮 P(H)(t)（按真实模式着色）+ H98(t) 阶梯线（右轴）
                              （原 fig_dalpha_validation 因 Dα 不可用弃用）
  fig_classification.png     — 混淆矩阵（集成）+ 各架构/诊断 acc/AUC 条形图
  fig_interpretability.png   — P(H) vs 台基陡度散点（Spearman r）+ 颜色按真实模式

用法:
  python paper/generate_mode_figures.py --results ./paper/paper_results \
      --csv ./paper/paper_results/mode_classification.csv \
      --dalpha-dir ./paper/paper_results/dalpha --outdir ./paper/paper_results
"""

import os
import sys
import json
import argparse
import numpy as np
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

H_COLOR = '#c0392b'
L_COLOR = '#2471a3'
U_COLOR = '#7f8c8d'


# ---------------------------------------------------------------
# 通用加载器（与 generate_paper_figures.py 同源模式）
# ---------------------------------------------------------------

def load_csv(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def parse_time(td):
    """'004.01790s' → 4.01790。容忍 's' 后缀与纯数字（2026-12-15 修正：
    时间点目录名带 's' 后缀，float() 直接解析会失败）。"""
    try:
        return float(str(td).replace('s', '').strip())
    except (ValueError, AttributeError):
        return float('nan')


def load_transitions(dalpha_dir, shot):
    p = Path(dalpha_dir) / f'{shot}_transitions.json'
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return []


def load_dalpha(dalpha_dir, shot):
    p = Path(dalpha_dir) / f'{shot}_dalpha.npz'
    if not p.exists():
        return None
    d = np.load(p)
    return {'t': np.asarray(d['t'], dtype=np.float64),
            'signal': np.asarray(d['signal'], dtype=np.float64),
            'h98_t': np.asarray(d.get('h98_t', np.array([])), dtype=np.float64),
            'h98': np.asarray(d.get('h98', np.array([])), dtype=np.float64)}


def load_mtanh_te(results_dir, shot, td):
    p = Path(results_dir) / str(shot) / td / 'profiles' / 'mtanh_Te.npz'
    if not p.exists():
        return None
    d = np.load(p)
    rho = np.asarray(d['rho'], dtype=np.float64)
    y = np.asarray(d['y'], dtype=np.float64)
    if np.nanmax(y) > 100:
        y = y / 1000.0
    return rho, y


def pedestal_steepness(rho, y):
    """台基陡度 = ρ∈[0.85,0.97] 内 -dy/dρ 最大值，按芯部中位数归一化。"""
    m = (rho >= 0.85) & (rho <= 0.97)
    if m.sum() < 3:
        return np.nan
    grad = -np.gradient(y[m], rho[m])
    core = np.nanmedian(y[rho < 0.85])
    return float(np.nanmax(grad) / max(core, 1e-9))


def spearman_r(x, y):
    """秩相关（Spearman），处理 NaN。"""
    # === 修改版（2026-12-15）：argsort-argsort 对并列秩不取平均，r 虚高
    #（陡度数据 0.417 vs scipy 0.085）。改用 scipy 标准实现。===
    from scipy.stats import spearmanr
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return np.nan
    res = spearmanr(x[ok], y[ok])
    return float(res.statistic)
    # === 原始版本（保留参考）===
    # x, y = x[ok], y[ok]
    # rx = np.argsort(np.argsort(x)).astype(float)
    # ry = np.argsort(np.argsort(y)).astype(float)
    # return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------
# 图1：H98 交叉验证（原 Dα 验证版因 Dα 信号不可用弃用，2026-12-15 重构）
# ---------------------------------------------------------------

def fig_mode_validation(csv_rows, results_dir, outdir):
    """图1：逐炮 P(H)(t) 散点（按真实模式着色）+ H98(t) 阶梯线（右轴）。

    Dα 探测确认 EAST 主树无 Dα 信号（见 优化记录.md 15.3），验证口径改为：
    集成 P(H) 与 H98 标签（H98≥0.7 → H）在测试时间点上的一致性。
    """
    shots = sorted({int(r['shot']) for r in csv_rows})
    ncols = 4
    nrows = int(np.ceil(len(shots) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.2 * ncols, 3.1 * nrows),
                             squeeze=False)
    markers = {'H': 'o', 'L': 'o', 'unknown': 's'}
    colors = {'H': H_COLOR, 'L': L_COLOR, 'unknown': U_COLOR}

    for i, shot in enumerate(shots):
        ax = axes[i // ncols][i % ncols]
        shot_rows = [r for r in csv_rows if int(r['shot']) == shot]

        ts, ps, ms = [], [], []
        for r in shot_rows:
            t = parse_time(r['time_dir'])
            if not np.isfinite(t) or 'p_h_ens' not in r:
                continue
            ts.append(t); ps.append(float(r['p_h_ens'])); ms.append(r['true_mode'])

        for t, p, m in zip(ts, ps, ms):
            ax.scatter(t, p, color=colors.get(m, U_COLOR),
                       marker=markers.get(m, 's'), s=42, zorder=3)

        # H98 右轴阶梯线（metadata.json 中该时间点的 H98 标签依据）
        hts, hys = [], []
        for r in shot_rows:
            meta_path = Path(results_dir) / r['shot'] / r['time_dir'] / 'metadata.json'
            if not meta_path.exists():
                continue
            try:
                h98 = json.load(open(meta_path)).get('h98')
            except (OSError, json.JSONDecodeError):
                continue
            t = parse_time(r['time_dir'])
            if h98 is not None and np.isfinite(t):
                hts.append(t); hys.append(float(h98))
        ax2 = ax.twinx()
        if hts:
            order = np.argsort(hts)
            ax2.step(np.array(hts)[order], np.array(hys)[order],
                     where='post', color='#148f77', lw=1.1, alpha=0.85)
        ax2.axhline(0.7, color='#148f77', ls=':', lw=0.8)  # H98=0.7 标签阈值
        if hys:
            ax2.set_ylim(0, max(1.4, np.nanmax(hys) * 1.25))
        else:
            ax2.set_ylim(0, 1.4)

        ax.axhline(0.5, color='gray', ls=':', lw=0.8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f'shot {shot}', fontsize=10)
        ax.set_xlabel('time (s)')
        ax.set_ylabel('P(H)')

    for j in range(i + 1, nrows * ncols):
        axes[j // ncols][j % ncols].axis('off')

    handles = [plt.Line2D([], [], marker='o', ls='', color=H_COLOR, label='true H'),
               plt.Line2D([], [], marker='o', ls='', color=L_COLOR, label='true L'),
               plt.Line2D([], [], marker='s', ls='', color=U_COLOR, label='unknown'),
               plt.Line2D([], [], color='#148f77', lw=1.1, label='H98 (right axis)')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9,
               frameon=False)
    fig.suptitle('Profile-shape ensemble P(H) vs H98-based mode label '
                 '(H98 $\\geq$ 0.7 $\\leftrightarrow$ H, dashed green line)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    out = os.path.join(outdir, 'fig_mode_validation.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  {out} saved')


# === 原始版本（保留参考）：fig_dalpha_validation — Dα 验证版，因 Dα 不可用弃用 ===
def fig_dalpha_validation(csv_rows, dalpha_dir, results_dir, outdir):
    shots = sorted({int(r['shot']) for r in csv_rows})
    n = len(shots)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(2 * nrows, ncols,
                             figsize=(4.2 * ncols, 3.4 * nrows * 2),
                             squeeze=False)

    for i, shot in enumerate(shots):
        ax_top = axes[2 * (i // ncols)][i % ncols]
        ax_bot = axes[2 * (i // ncols) + 1][i % ncols]
        dalpha = load_dalpha(dalpha_dir, shot)
        trans = load_transitions(dalpha_dir, shot)
        shot_rows = [r for r in csv_rows if int(r['shot']) == shot]

        if dalpha is not None:
            t, y = dalpha['t'], dalpha['signal']
            ax_top.plot(t, y, color='#333333', lw=0.7)
            for ev in trans:
                c = H_COLOR if ev['type'] == 'LH' else L_COLOR
                ax_top.axvline(ev['t'], color=c, ls='--', lw=1.1)
            ax_top.set_title(f'shot {shot} — Dα')
        else:
            ax_top.text(0.5, 0.5, 'Dα unavailable', transform=ax_top.transAxes,
                        ha='center', va='center', color='gray', style='italic')

        # 测试时间点：按集成 P(H) 着色（红色高=H 似然，蓝色高=L 似然）
        for r in shot_rows:
            try:
                # === 原始版本（保留参考）===
                # td = float(r['time_dir'])
                # === 修改版：目录名带 's' 后缀，改用 parse_time ===
                td = parse_time(r['time_dir'])
                p = float(r.get('p_h_ens', np.nan))
            except (ValueError, KeyError):
                continue
            if not np.isfinite(p) or not np.isfinite(td):
                continue
            ax_top.axvline(td, color=(p, 0.2, 1 - p), lw=2.2, alpha=0.85)

        ax_top.set_ylabel('Dα (a.u.)')

        # 下排：P(H) vs time + H98
        # === 修改版：parse_time 解析（原 float(r['time_dir']) 对 's' 后缀失败）===
        ts = [parse_time(r['time_dir']) for r in shot_rows if 'p_h_ens' in r]
        ps = [float(r['p_h_ens']) for r in shot_rows if 'p_h_ens' in r]
        if ts:
            ax_bot.scatter(ts, ps, c=[(p, 0.2, 1 - p) for p in ps],
                           s=36, zorder=3)
            ax_bot.axhline(0.5, color='gray', ls=':', lw=0.8)
        if dalpha is not None and len(dalpha['h98_t']):
            ht, hy = dalpha['h98_t'], dalpha['h98']
            hy_norm = np.clip(hy / np.nanmax(np.abs(hy) + 1e-9), 0, 1) if len(hy) else []
            if len(hy_norm):
                ax_bot.plot(ht, hy_norm, color='#148f77', lw=1.0, alpha=0.7,
                            label='H98 (norm)')
        for ev in trans:
            c = H_COLOR if ev['type'] == 'LH' else L_COLOR
            ax_bot.axvline(ev['t'], color=c, ls='--', lw=1.1, alpha=0.8)
        ax_bot.set_ylim(-0.05, 1.05)
        ax_bot.set_ylabel('P(H)')
        ax_bot.set_xlabel('time (s)')

    for j in range(i + 1, nrows * ncols):
        axes[2 * (j // ncols)][j % ncols].axis('off')
        axes[2 * (j // ncols) + 1][j % ncols].axis('off')

    fig.suptitle('Dα validation: ensemble P(H) follows L→H / H→L transitions',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(outdir, 'fig_dalpha_validation.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  {out} saved')


# ---------------------------------------------------------------
# 图2：分类性能
# ---------------------------------------------------------------

def fig_classification(csv_rows, outdir):
    labeled = [r for r in csv_rows if r.get('true_mode') in ('H', 'L')]
    if not labeled:
        print('  无有标签点，跳过分类图')
        return

    keys = [k for k in labeled[0].keys()
            if k not in ('shot', 'time_dir', 'true_mode', 'p_h_ens')]
    ens = [r for r in labeled if 'p_h_ens' in r]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))

    # 左：集成混淆矩阵
    y = np.array([1 if r['true_mode'] == 'H' else 0 for r in ens])
    p = np.array([float(r['p_h_ens']) for r in ens])
    pred = (p >= 0.5).astype(int)
    cm = np.array([[(pred[y == 0] == 0).sum(), (pred[y == 0] == 1).sum()],
                   [(pred[y == 1] == 0).sum(), (pred[y == 1] == 1).sum()]])
    ax = axes[0]
    im = ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]}', ha='center', va='center', fontsize=16)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['pred L', 'pred H'])
    ax.set_yticklabels(['true L', 'true H'])
    ax.set_title(f'Ensemble confusion matrix (n={len(ens)})')
    fig.colorbar(im, ax=ax, fraction=0.046)

    # 右：各 (arch, diag) 的 acc / AUC 条形图
    ax = axes[1]
    labels, accs, aucs = [], [], []
    for k in keys:
        # === 修改版（2026-12-15）：CSV 缺列行回读为 ''，过滤后再转 float ===
        sub = [(float(r[k]), 1 if r['true_mode'] == 'H' else 0)
               for r in labeled if k in r and r[k] not in ('', 'nan')]
        # === 原始版本（保留参考）===
        # sub = [(float(r[k]), 1 if r['true_mode'] == 'H' else 0)
        #        for r in labeled if k in r]
        if len(sub) < 4:
            continue
        s = np.array([a for a, _ in sub])
        yy = np.array([b for _, b in sub])
        pred = (s >= 0.5).astype(int)
        labels.append(k)
        accs.append(float((pred == yy).mean()))
        # 简易 AUC
        order = np.argsort(s)[::-1]
        yy2 = yy[order]
        tpr = np.cumsum(yy2) / yy2.sum()
        fpr = np.cumsum(1 - yy2) / (1 - yy2).sum()
        aucs.append(float(np.trapz(tpr, fpr)))
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, accs, w, label='accuracy', color='#5dade2')
    ax.bar(x + w / 2, aucs, w, label='AUC', color='#a569bd')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.set_title('Per-model accuracy / AUC (labeled test points)')

    fig.tight_layout()
    out = os.path.join(outdir, 'fig_classification.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  {out} saved')


# ---------------------------------------------------------------
# 图3：可解释性（P(H) vs 台基陡度）
# ---------------------------------------------------------------

def fig_interpretability(csv_rows, results_dir, outdir):
    pts = []
    for r in csv_rows:
        if 'p_h_ens' not in r:
            continue
        rho_y = load_mtanh_te(results_dir, r['shot'], r['time_dir'])
        if rho_y is None:
            continue
        rho, y = rho_y
        steep = pedestal_steepness(rho, y)
        pts.append({'p': float(r['p_h_ens']), 'steep': steep,
                    'mode': r['true_mode']})
    if len(pts) < 4:
        print('  陡度数据不足，跳过可解释性图')
        return

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = {'H': H_COLOR, 'L': L_COLOR}
    for m in ('H', 'L'):
        sub = [pt for pt in pts if pt['mode'] == m]
        if sub:
            ax.scatter([pt['steep'] for pt in sub], [pt['p'] for pt in sub],
                       c=colors[m], s=60, label=f'true {m}', alpha=0.85)
    unk = [pt for pt in pts if pt['mode'] not in ('H', 'L')]
    if unk:
        ax.scatter([pt['steep'] for pt in unk], [pt['p'] for pt in unk],
                   c=U_COLOR, s=60, marker='s', label='unknown', alpha=0.85)

    # === 修改版（2026-12-15）：r 仅在有 H/L 标签点上计算（unknown 稀释相关），
    # 且口径改为负对照——单标量陡度不足以分离模式 ===
    valid = [pt for pt in pts if np.isfinite(pt['steep']) and pt['mode'] in ('H', 'L')]
    # === 原始版本（保留参考）===
    # valid = [pt for pt in pts if np.isfinite(pt['steep'])]
    r = spearman_r([pt['steep'] for pt in valid], [pt['p'] for pt in valid])
    ax.axhline(0.5, color='gray', ls=':', lw=0.9)
    ax.set_xlabel('Pedestal steepness (max −dTe/dρ / core Te, ρ∈[0.85,0.97])')
    ax.set_ylabel('Ensemble P(H-mode)')
    ax.set_title(f'The mode signature is not a single pedestal scalar\n'
                 f'(r(P(H), steepness) = {r:.2f}, labeled points; '
                 f'steepness-only AUC = 0.55 vs full-shape 0.957)')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(outdir, 'fig_interpretability.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  {out} saved (Spearman r={r:.3f})')


def main():
    parser = argparse.ArgumentParser(description='模式分类研究三张图')
    parser.add_argument('--results', type=str, default='./paper/paper_results')
    parser.add_argument('--csv', type=str,
                        default='./paper/paper_results/mode_classification.csv')
    parser.add_argument('--dalpha-dir', type=str,
                        default='./paper/paper_results/dalpha')
    parser.add_argument('--outdir', type=str, default='./paper/paper_results')
    args = parser.parse_args()

    csv_rows = load_csv(args.csv)
    if not csv_rows:
        print('CSV 为空，请先运行 eval_mode_classifier.py。')
        sys.exit(1)

    # === 修改版（2026-12-15）：Dα 放弃 → 图1 改为 H98 交叉验证版 ===
    fig_mode_validation(csv_rows, args.results, args.outdir)
    # === 原始版本（保留参考）===
    # fig_dalpha_validation(csv_rows, args.dalpha_dir, args.results, args.outdir)
    fig_classification(csv_rows, args.outdir)
    fig_interpretability(csv_rows, args.results, args.outdir)
    print('done')


if __name__ == '__main__':
    main()
