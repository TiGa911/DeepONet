# -*- coding: utf-8 -*-
"""
compute_pedestal_metrics.py — 台基区精度单独量化（导师建议②）

对两类集合计算台基区（ρ≥0.85 与 ρ≥0.90）MAE/RMSE/MaxAE/MeanRel%：
  (a) 7 炮主测试集：模式标签取 all_metrics.csv 的 plasma_mode（H/L/unknown）
  (b) 15 炮 150xxx 补充留出集：标签取 mixed_mode_probe/mixed_validation.csv

输出：
  paper_results/pedestal_metrics_test.csv / pedestal_summary_test.csv
  paper_results/pedestal_metrics_ext.csv  / pedestal_summary_ext.csv
  paper_results/figures/fig_pedestal_mae.png（主测试集 H/L 分组柱状图）

用法：python3 paper/compute_pedestal_metrics.py
"""

import numpy as np
import os
import csv
import glob

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_BASE = os.path.join(SCRIPT_DIR, 'paper_results')

TEST_SHOTS = [156005, 156010, 156100, 156400, 156900, 158100, 158500]
EXT_SHOTS = [150086, 150087, 150088, 150618, 150620, 150648, 150664,
             150686, 150763, 150776, 150778, 150789, 150872, 150886, 150921]
DIAGNOSTICS = ['Te', 'ne', 'Ti']
METHODS = ['nn', 'lstm', 'cnn', 'cnn_deeponet', 'transformer']
METHOD_LABEL = {'nn': 'ProfileNet', 'lstm': 'LSTM', 'cnn': 'CNN-1D',
                'cnn_deeponet': 'CNN-DeepONet', 'transformer': 'Transformer'}
PED_RHO_LO = 0.85      # §3.2.2 现有口径：台基区 0.85 ≤ ρ ≤ 1
PED_PROPER_LO = 0.90   # 图 2 图注口径：台基本体 ρ ≥ 0.90
EPS = 1e-3             # 相对误差除零保护（与 metrics_utils.compute_metrics 一致）


def region_metrics(ref, pred, rho, rho_lo):
    """rho ≥ rho_lo 区域的逐点指标。"""
    m = rho >= rho_lo
    if m.sum() < 2:
        return None
    diff = np.abs(pred[m] - ref[m])
    refm = ref[m]
    rel = np.where(np.abs(refm) > EPS, diff / np.abs(refm) * 100.0, 0.0)
    rel = np.clip(rel, 0.0, 1000.0)
    return {
        'MAE': float(np.mean(diff)),
        'RMSE': float(np.sqrt(np.mean(diff ** 2))),
        'MaxAE': float(np.max(diff)),
        'MeanRel%': float(np.mean(rel)),
    }


def whole_mae(ref, pred):
    return float(np.mean(np.abs(pred - ref)))


def load_test_labels():
    """(shot, time_dir) -> plasma_mode，取自 all_metrics.csv。"""
    labels = {}
    p = os.path.join(RESULT_BASE, 'all_metrics.csv')
    with open(p, newline='') as f:
        for r in csv.DictReader(f):
            labels[(int(r['shot']), r['time_dir'])] = r['plasma_mode']
    return labels


def load_ext_labels():
    """(shot, time_dir) -> mode，取自 mixed_validation.csv；缺省 unknown。"""
    labels = {}
    p = os.path.join(RESULT_BASE, 'mixed_mode_probe', 'mixed_validation.csv')
    if os.path.exists(p):
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                labels[(int(r['shot']), r['time_dir'])] = r['mode']
    return labels


REF_MAX = {'Te': 15.0, 'ne': 15.0, 'Ti': 15.0}   # 与 §2.1 哨兵值一致（同时滤除 eV 单位文件）


def ref_anomalous(diag, y):
    """参考剖面异常判定（与主测试集 §2.1 排除准则一致）：
    芯部为负（负芯部拟合）或幅值超过哨兵值（外推/单位错误）。"""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return True
    core = np.mean(y[:40])  # ρ<0.2 芯部均值
    if core < 0 or np.min(y) < -1e-3:
        return True
    if np.max(np.abs(y)) > REF_MAX[diag]:
        return True
    return False


def collect(shots, label_fn, tag):
    """遍历 profiles npz，逐剖面计算整剖面 + 台基指标。返回行列表。"""
    rows = []
    n_ref_bad = 0
    n_pred_bad = 0
    for shot in shots:
        for td in sorted(glob.glob(os.path.join(RESULT_BASE, str(shot), '*/'))):
            time_dir = os.path.basename(os.path.normpath(td))
            prof_dir = os.path.join(td, 'profiles')
            if not os.path.isdir(prof_dir):
                continue
            label = label_fn.get((shot, time_dir), 'unknown')
            for diag in DIAGNOSTICS:
                ref_f = os.path.join(prof_dir, f'mtanh_{diag}.npz')
                if not os.path.exists(ref_f):
                    continue
                ref = np.load(ref_f)
                rho, y_ref = np.asarray(ref['rho']), np.asarray(ref['y'])
                if ref_anomalous(diag, y_ref):
                    n_ref_bad += 1
                    continue
                for m in METHODS:
                    mf = os.path.join(prof_dir, f'{m}_{diag}.npz')
                    if not os.path.exists(mf):
                        continue
                    pred = np.load(mf)
                    rho_p, y_p = np.asarray(pred['rho']), np.asarray(pred['y'])
                    if rho_p.shape != rho.shape or not np.allclose(rho_p, rho):
                        from scipy.interpolate import interp1d
                        interp = interp1d(rho_p, y_p, kind='linear',
                                          bounds_error=False, fill_value='extrapolate')
                        y_p = interp(rho)
                    # 预测爆炸判定：幅值超过参考 3 倍 + 1 个诊断单位
                    if np.nanmax(np.abs(y_p)) > 3 * np.nanmax(np.abs(y_ref)) + 1.0:
                        n_pred_bad += 1
                        continue
                    p85 = region_metrics(y_ref, y_p, rho, PED_RHO_LO)
                    p90 = region_metrics(y_ref, y_p, rho, PED_PROPER_LO)
                    rows.append({
                        'set': tag, 'shot': shot, 'time_dir': time_dir,
                        'mode': label, 'diag': diag, 'method': m,
                        'whole_MAE': whole_mae(y_ref, y_p),
                        'ped_MAE': p85['MAE'], 'ped_RMSE': p85['RMSE'],
                        'ped_MaxAE': p85['MaxAE'], 'ped_MeanRel%': p85['MeanRel%'],
                        'ped90_MAE': p90['MAE'],
                    })
    print(f'[{tag}] excluded ref-anomalous profiles: {n_ref_bad}; '
          f'excluded predictor blowups: {n_pred_bad}')
    return rows


def summarize(rows):
    """按 (diag, method, mode) 汇总均值 ± 标准差。"""
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r['diag'], r['method'], r['mode'])].append(r)
    out = []
    for (diag, m, mode), rs in sorted(g.items()):
        def stat(key):
            v = np.array([r[key] for r in rs], dtype=float)
            return float(np.mean(v)), float(np.std(v))
        w = stat('whole_MAE'); p = stat('ped_MAE'); p90 = stat('ped90_MAE')
        out.append({
            'diag': diag, 'method': m, 'mode': mode, 'n': len(rs),
            'whole_MAE_mean': w[0], 'whole_MAE_std': w[1],
            'ped_MAE_mean': p[0], 'ped_MAE_std': p[1],
            'ped90_MAE_mean': p90[0], 'ped90_MAE_std': p90[1],
        })
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_pedestal(rows_test):
    """主测试集 H/L 分组的台基 MAE 柱状图（3 面板 × 5 模型）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=False)
    colors = {'H': '#c0392b', 'L': '#2471a3', 'unknown': '#999999'}
    for ax, diag in zip(axes, DIAGNOSTICS):
        x = np.arange(len(METHODS))
        w = 0.38
        for i, mode in enumerate(['H', 'L']):
            vals = []
            for m in METHODS:
                sub = [r['ped_MAE'] for r in rows_test
                       if r['diag'] == diag and r['method'] == m and r['mode'] == mode]
                vals.append(np.mean(sub) if sub else np.nan)
            ax.bar(x + (i - 0.5) * w, vals, w, color=colors[mode],
                   label='H-mode' if mode == 'H' else 'L-mode', alpha=0.9)
            for xi, v in zip(x + (i - 0.5) * w, vals):
                if np.isfinite(v):
                    ax.text(xi, v, f'{v:.3f}', ha='center', va='bottom', fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABEL[m] for m in METHODS], rotation=22, fontsize=7)
        unit = {'Te': 'keV', 'ne': r'$10^{19}$ m$^{-3}$', 'Ti': 'keV'}[diag]
        ax.set_title(f'{diag} pedestal MAE ({unit})', fontsize=9)
        ax.tick_params(labelsize=7)
        if diag == 'Te':
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle(r'Pedestal-region MAE ($\rho \geq 0.85$) by confinement group',
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(RESULT_BASE, 'figures', 'fig_pedestal_mae.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print('figure saved:', out)


def main():
    lab_test = load_test_labels()
    lab_ext = load_ext_labels()

    rows_test = collect(TEST_SHOTS, lab_test, 'test7')
    rows_ext = collect(EXT_SHOTS, lab_ext, 'ext15')
    print(f'test7 profiles: {len(rows_test)}; ext15 profiles: {len(rows_ext)}')

    write_csv(os.path.join(RESULT_BASE, 'pedestal_metrics_test.csv'), rows_test)
    write_csv(os.path.join(RESULT_BASE, 'pedestal_metrics_ext.csv'), rows_ext)
    write_csv(os.path.join(RESULT_BASE, 'pedestal_summary_test.csv'), summarize(rows_test))
    write_csv(os.path.join(RESULT_BASE, 'pedestal_summary_ext.csv'), summarize(rows_ext))
    plot_pedestal(rows_test)

    # 控制台打印主测试集摘要表
    print('\n=== test7 pedestal summary (mean ± std) ===')
    print(f'{"diag":<4}{"method":<16}{"mode":<9}{"n":>4}{"whole_MAE":>12}{"ped_MAE":>12}{"ped90_MAE":>12}')
    for r in summarize(rows_test):
        if r['mode'] not in ('H', 'L'):
            continue
        print(f"{r['diag']:<4}{METHOD_LABEL[r['method']]:<16}{r['mode']:<9}{r['n']:>4}"
              f"{r['whole_MAE_mean']:>12.3f}{r['ped_MAE_mean']:>12.3f}{r['ped90_MAE_mean']:>12.3f}")
    print('\n=== ext15 summary (Te/ne, by mode) ===')
    for r in summarize(rows_ext):
        print(f"{r['diag']:<4}{METHOD_LABEL[r['method']]:<16}{r['mode']:<9}{r['n']:>4}"
              f"{r['whole_MAE_mean']:>12.3f}{r['ped_MAE_mean']:>12.3f}")


if __name__ == '__main__':
    main()
