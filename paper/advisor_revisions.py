# -*- coding: utf-8 -*-
"""
advisor_revisions.py — PPCF 论文导师意见落地（②③④，2026-12-22）
② 按炮聚类的置信区间：按炮重抽样 bootstrap 给出 AUC 聚类置信区间 + 逐炮排序统计
③ 概率校准：可靠性曲线 + ECE（10 等宽箱）+ Brier + 温度定标
④ 固定检查点：主报告 = 组合损失检查点（mode_classification.csv / _probe.csv）
输出：paper_results/advisor/ 下的统计 JSON、校准图、新 AUC 表数据
"""
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'paper_results')
OUT = os.path.join(RES, 'advisor')
os.makedirs(OUT, exist_ok=True)

CSV_FT = os.path.join(RES, 'mode_classification.csv')          # 微调 + 组合损失检查点
CSV_PR = os.path.join(RES, 'mode_classification_probe.csv')    # 探针 + 组合损失检查点
CSV_FT_AUC = os.path.join(RES, 'mode_classification_aucbest.csv')
CSV_PR_AUC = os.path.join(RES, 'mode_classification_probe_aucbest.csv')


def load(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding='utf-8')))
    return [r for r in rows if r['true_mode'] in ('H', 'L')]


def auc_score(y_true, p):
    """手写 AUC（样本量小，避免依赖）"""
    y = np.asarray([1 if t == 'H' else 0 for t in y_true])
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    y = y[order]
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = np.arange(1, len(y) + 1)[y == 1].sum()
    return (ranks - n1 * (n1 + 1) / 2) / (n1 * n0)


def arch_auc_table():
    """组合损失检查点口径下的逐架构 AUC（微调 + 探针）"""
    ft, pr = load(CSV_FT), load(CSV_PR)
    heads = [c for c in ft[0].keys() if c not in ('shot', 'time_dir', 'true_mode', 'p_h_ens')]
    out = {'fine_tuned': {}, 'probe': {}}
    for name, rows in (('fine_tuned', ft), ('probe', pr)):
        for h in heads:
            sub = [r for r in rows if r[h] not in ('', 'nan', 'NaN')]
            if len({r['true_mode'] for r in sub}) < 2:
                out[name][h] = np.nan
                continue
            out[name][h] = auc_score([r['true_mode'] for r in sub], [float(r[h]) for r in sub])
        out[name]['ensemble'] = auc_score([r['true_mode'] for r in rows],
                                          [float(r['p_h_ens']) for r in rows])
    return out


def clustered_bootstrap_ci():
    """按炮聚类 bootstrap：重抽样炮（非点），AUC 分布 → 中位与 90% CI"""
    rows = load(CSV_FT)
    shots = {}
    for r in rows:
        shots.setdefault(int(r['shot']), []).append(r)
    shot_list = list(shots.values())
    n_shots = len(shot_list)
    rng = np.random.default_rng(42)
    aucs = []
    for _ in range(2000):
        idx = rng.integers(0, n_shots, n_shots)
        sub = [r for i in idx for r in shot_list[i]]
        y = [r['true_mode'] for r in sub]
        p = [float(r['p_h_ens']) for r in sub]
        if len(set(y)) < 2:
            continue
        aucs.append(auc_score(y, p))
    aucs = np.array(aucs)
    return {
        'n_shots': n_shots,
        'n_points': len(rows),
        'auc_point': auc_score([r['true_mode'] for r in rows], [float(r['p_h_ens']) for r in rows]),
        'auc_median_boot': float(np.median(aucs)),
        'auc_ci90': [float(np.percentile(aucs, 5)), float(np.percentile(aucs, 95))],
        'auc_std_boot': float(aucs.std()),
    }


def shot_ranking_stats():
    """逐炮排序：每炮内 H 点概率 > L 点概率的比例（H/L 混合炮）"""
    rows = load(CSV_FT)
    shots = {}
    for r in rows:
        shots.setdefault(int(r['shot']), []).append(r)
    stats = []
    for s, rs in sorted(shots.items()):
        hs = [float(r['p_h_ens']) for r in rs if r['true_mode'] == 'H']
        ls = [float(r['p_h_ens']) for r in rs if r['true_mode'] == 'L']
        if hs and ls:
            correct = sum(1 for h in hs for l in ls if h > l)
            total = len(hs) * len(ls)
            stats.append({'shot': s, 'H_pts': len(hs), 'L_pts': len(ls),
                          'rank_frac': correct / total,
                          'P_H_range': [min(hs), max(hs)],
                          'P_L_range': [min(ls), max(ls)]})
    return stats


def calibration():
    """可靠性曲线（10 等宽箱）、ECE、Brier、温度定标"""
    rows = load(CSV_FT)
    y = np.array([1 if r['true_mode'] == 'H' else 0 for r in rows])
    p = np.array([float(r['p_h_ens']) for r in rows])
    bins = np.linspace(0, 1, 11)
    bin_c, bin_p, bin_n = [], [], []
    for i in range(10):
        m = (p >= bins[i]) & (p < bins[i + 1])
        if m.sum() == 0:
            continue
        bin_c.append(y[m].mean())
        bin_p.append(p[m].mean())
        bin_n.append(int(m.sum()))
    ece = sum(n / len(y) * abs(c - pp) for c, pp, n in zip(bin_c, bin_p, bin_n))
    brier = float(np.mean((p - y) ** 2))
    # 温度定标（在 24 点上的最小二乘拟合，仅作报告）
    # 对 logit 拟合单参数：logit(p) = a + b*logit(p_raw)
    eps = 1e-6
    x = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps))
    A = np.stack([np.ones_like(x), x], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    p_cal = expit(coef[0] + coef[1] * x)
    ece_cal = 0.0
    for i in range(10):
        m = (p_cal >= bins[i]) & (p_cal < bins[i + 1])
        if m.sum() == 0:
            continue
        ece_cal += m.sum() / len(y) * abs(y[m].mean() - p_cal[m].mean())
    brier_cal = float(np.mean((p_cal - y) ** 2))
    return {'bins_centers': [float((bins[i] + bins[i + 1]) / 2) for i in range(len(bin_c))],
            'bin_frac_pos': [float(c) for c in bin_c],
            'bin_mean_p': [float(pp) for pp in bin_p],
            'bin_n': bin_n,
            'ece': float(ece), 'brier': brier,
            'temp_scale': [float(coef[0]), float(coef[1])],
            'ece_cal': float(ece_cal), 'brier_cal': float(brier_cal)}


def make_calibration_figure(cal):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, label='perfectly calibrated')
    ax.errorbar(cal['bins_centers'], cal['bin_frac_pos'],
                xerr=0.05, fmt='o-', color='#4477AA', lw=1.2, ms=4,
                label='ensemble (combined-loss)')
    for xc, f, n in zip(cal['bins_centers'], cal['bin_frac_pos'], cal['bin_n']):
        ax.annotate(f'n={n}', (xc, f), textcoords='offset points', xytext=(0, 6),
                    ha='center', fontsize=6)
    ax.set_xlabel('mean predicted $P$(H)')
    ax.set_ylabel('fraction of H-mode points')
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"Reliability (ECE = {cal['ece']:.3f}, Brier = {cal['brier']:.3f})",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_calibration.png'), dpi=200)
    print('saved fig_calibration.png')


def main():
    auc = arch_auc_table()
    boot = clustered_bootstrap_ci()
    rank = shot_ranking_stats()
    cal = calibration()
    make_calibration_figure(cal)

    report = {'arch_auc_combined_loss': auc, 'clustered_bootstrap': boot,
              'shot_ranking': rank, 'calibration': cal}
    with open(os.path.join(OUT, 'advisor_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print('\n=== ④ 组合损失检查点 AUC 表（微调 / 探针）===')
    print(f'{"head":20s} {"fine-tuned":>10s} {"probe":>10s}')
    for h in sorted(auc['fine_tuned']):
        if h != 'ensemble':
            print(f'{h:20s} {auc["fine_tuned"][h]:10.3f} {auc["probe"][h]:10.3f}')
    print(f'{"ensemble":20s} {auc["fine_tuned"]["ensemble"]:10.3f} {auc["probe"]["ensemble"]:10.3f}')
    print('\n=== ② 按炮聚类 bootstrap（ensemble, 组合损失）===')
    for k, v in boot.items():
        print(f'  {k}: {v}')
    print('\n=== 逐炮排序 ===')
    for s in rank:
        print(f'  {s}')
    print('\n=== ③ 校准 ===')
    for k in ('ece', 'brier', 'ece_cal', 'brier_cal', 'temp_scale'):
        print(f'  {k}: {cal[k]}')


if __name__ == '__main__':
    main()
