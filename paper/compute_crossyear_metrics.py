# -*- coding: utf-8 -*-
"""
compute_crossyear_metrics.py — 跨年份留出集（2018-2021 八炮）指标计算

读取 paper_results/{shot}/{time_dir}/profiles/*.npz 与 metadata.json（模式/H98 标签），
沿用 compute_pedestal_metrics 的参考筛选准则，输出：
  paper_results/crossyear_metrics.csv      # 逐剖面
  paper_results/crossyear_summary.csv      # 分组汇总

用法：python3 paper/compute_crossyear_metrics.py
"""

import numpy as np
import os
import csv
import json
import glob

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_BASE = os.path.join(SCRIPT_DIR, 'paper_results')

CROSSYEAR_SHOTS = [66337, 69638, 71099, 71539, 73848, 78430, 79528, 79917]
DIAGNOSTICS = ['Te', 'ne', 'Ti']
METHODS = ['nn', 'lstm', 'cnn', 'cnn_deeponet', 'transformer']
PED_RHO_LO = 0.85
EPS = 1e-3

from compute_pedestal_metrics import ref_anomalous, region_metrics  # 复用筛选与区域指标


def collect(shots):
    rows = []
    n_ref_bad, n_pred_bad = 0, 0
    for shot in shots:
        for td in sorted(glob.glob(os.path.join(RESULT_BASE, str(shot), '*/'))):
            time_dir = os.path.basename(os.path.normpath(td))
            prof_dir = os.path.join(td, 'profiles')
            if not os.path.isdir(prof_dir):
                continue
            mode, h98 = 'unknown', None
            md = os.path.join(td, 'metadata.json')
            if os.path.exists(md):
                try:
                    m = json.load(open(md, encoding='utf-8'))
                    mode = m.get('plasma_mode', 'unknown')
                    h98 = m.get('h98')
                except Exception:
                    pass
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
                    if np.nanmax(np.abs(y_p)) > 3 * np.nanmax(np.abs(y_ref)) + 1.0:
                        n_pred_bad += 1
                        continue
                    p85 = region_metrics(y_ref, y_p, rho, PED_RHO_LO)
                    rows.append({
                        'shot': shot, 'time_dir': time_dir, 'mode': mode,
                        'h98': h98 if h98 is not None else '',
                        'diag': diag, 'method': m,
                        'whole_MAE': float(np.mean(np.abs(y_p - y_ref))),
                        'ped_MAE': p85['MAE'],
                    })
    print(f'excluded: ref-anomalous={n_ref_bad}, predictor blowup={n_pred_bad}; '
          f'rows={len(rows)}')
    return rows


def summarize(rows):
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r['diag'], r['method'], r['mode'])].append(r)
    out = []
    for (diag, m, mode), rs in sorted(g.items()):
        w = np.array([r['whole_MAE'] for r in rs], dtype=float)
        p = np.array([r['ped_MAE'] for r in rs], dtype=float)
        out.append({'diag': diag, 'method': m, 'mode': mode, 'n': len(rs),
                    'whole_MAE_mean': float(np.mean(w)),
                    'whole_MAE_std': float(np.std(w)),
                    'ped_MAE_mean': float(np.mean(p)),
                    'ped_MAE_std': float(np.std(p))})
    return out


def main():
    rows = collect(CROSSYEAR_SHOTS)
    with open(os.path.join(RESULT_BASE, 'crossyear_metrics.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RESULT_BASE, 'crossyear_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summarize(rows)[0].keys()))
        w.writeheader()
        w.writerows(summarize(rows))
    print('\n=== crossyear summary (whole_MAE mean ± std) ===')
    for r in summarize(rows):
        print(f"{r['diag']:>3} {r['method']:<14} {r['mode']:<8} n={r['n']:>3} "
              f"whole={r['whole_MAE_mean']:.3f}±{r['whole_MAE_std']:.3f} "
              f"ped={r['ped_MAE_mean']:.3f}")


if __name__ == '__main__':
    main()
