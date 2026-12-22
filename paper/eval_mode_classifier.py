# -*- coding: utf-8 -*-
"""
eval_mode_classifier.py — 测试集 L/H 模式分类评估（多任务模型）

对 7 炮测试集（paper/paper_results/{shot}/{time_dir}/metadata.json，跳过 _excluded/）
逐时间点前向 profile_nn_models_mode/ 中的多任务模型，输出：
  mode_classification.csv  — shot, time_dir, arch, diag, p_h（+ 集成 p_h_ens）
  并在控制台打印：各架构/诊断的准确率、平衡准确率、AUC、混淆矩阵
  （unknown 组不参与指标，仅报 P(H) 值供 Dα 图使用）

用法:
  python paper/eval_mode_classifier.py --models ./profile_nn_models_mode \
      --results ./paper/paper_results --output ./paper/paper_results/mode_classification.csv
"""

import os
import sys
import csv
import json
import argparse
import numpy as np
import torch
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from profile_nn.model import ProfileNet_Te, ProfileNet_ne
from profile_nn.lstm_baseline import LSTMProfileNet_Te, LSTMProfileNet_ne
from profile_nn.transformer_baseline import TransformerProfileNet_Te, TransformerProfileNet_ne
from profile_nn.cnn_deeponet import CNNDeepONet_Te, CNNDeepONet_ne
from profile_nn.cnn_baseline import ProfileCNN, scatter_to_grid, GRID_SIZE
from profile_nn.mode_classifier import ModeHead

ARCHES = ['ProfileNet', 'LSTM', 'Transformer', 'CNNDeepONet', 'CNN']
BUILDERS = {
    'ProfileNet': {'Te': ProfileNet_Te, 'ne': ProfileNet_ne},
    'LSTM': {'Te': LSTMProfileNet_Te, 'ne': LSTMProfileNet_ne},
    'Transformer': {'Te': TransformerProfileNet_Te, 'ne': TransformerProfileNet_ne},
    'CNNDeepONet': {'Te': CNNDeepONet_Te, 'ne': CNNDeepONet_ne},
    'CNN': {'Te': ProfileCNN, 'ne': ProfileCNN},
}
GRID_ARCHES = {'CNNDeepONet', 'CNN'}
DIAGS = ['Te', 'ne']


def infer_transformer_max_len(sd):
    for key in ['encoder.pos_embed']:
        if key in sd:
            return sd[key].shape[1]
    return 64


def build_model(arch, diag, sd):
    cls = BUILDERS[arch][diag]
    if arch == 'Transformer':
        max_len = infer_transformer_max_len(sd)
        hidden = sd['encoder.pos_embed'].shape[2]
        return cls(hidden=hidden, max_len=max_len)
    return cls()


def head_dim(model, arch):
    if arch == 'CNN':
        return model.base_channels
    return model.hidden


def load_models(models_dir, ckpt_suffix=''):
    """加载全部 (arch, diag) 多任务模型。返回 {(arch, diag): model}。

    ckpt_suffix: 检查点后缀（'' = total-best，'_aucbest' = AUC 最优）。
    论文报告优先用 AUC 最优（早停按 total 会选中回归主导的轮次）。
    """
    loaded = {}
    for arch in ARCHES:
        for diag in DIAGS:
            # === 修改版：支持 _aucbest 检查点（2026-12-15）===
            path = Path(models_dir) / f'{arch}_{diag}{ckpt_suffix}.pt'
            # === 原始版本（保留参考）===
            # path = Path(models_dir) / f'{arch}_{diag}.pt'
            if not path.exists():
                print(f"[WARN] 缺 {path.name}，跳过")
                continue
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            sd = ckpt['model_state_dict']
            model = build_model(arch, diag, sd)
            # === 修改版（2026-12-15 冒烟发现）：先挂 mode_head 再 strict 载入 ===
            # train_mode.py 保存时已含 mode_head.* 键，必须先注册再载入；
            # 原两段式（先 strict 载主干再挂头）对含头检查点必报 Unexpected key
            model.mode_head = ModeHead(head_dim(model, arch))
            model.load_state_dict(sd, strict=True)
            # === 原始版本（保留参考）===
            # model.load_state_dict(sd, strict=True)
            # model.mode_head = ModeHead(head_dim(model, arch))
            # model.load_state_dict(sd, strict=True)  # 挂头后再载入头权重
            model.eval()
            loaded[(arch, diag)] = model
            print(f"已加载 {arch}_{diag}{ckpt_suffix}")
    return loaded


def scatter_inputs(shot_dir, diag):
    """读取 raw/scatter_{diag}.npz → 返回模型输入。"""
    path = Path(shot_dir) / 'raw' / f'scatter_{diag}.npz'
    if not path.exists():
        return None
    data = np.load(path)
    rho = np.asarray(data['rho'], dtype=np.float32)
    val = np.asarray(data['y'], dtype=np.float32)
    if diag == 'Te' and np.nanmax(val) > 100:
        val = val / 1000.0  # eV -> keV
    x = np.stack([rho, val], axis=-1)
    return torch.from_numpy(x).unsqueeze(0)


def predict(model, arch, diag, shot_dir):
    x = scatter_inputs(shot_dir, diag)
    if x is None:
        return None
    with torch.no_grad():
        if arch in GRID_ARCHES:
            gval, gmask = scatter_to_grid(x[0, :, 0].numpy(), x[0, :, 1].numpy(),
                                          GRID_SIZE)
            grid = torch.from_numpy(np.stack([gval, gmask], axis=0)).unsqueeze(0)
            _, logits = model.forward_with_mode(grid)
        else:
            _, logits = model.forward_with_mode(x, torch.ones_like(x[..., 0], dtype=torch.bool))
    return float(torch.sigmoid(logits).squeeze().item())


def collect_time_points(results_dir):
    """扫描测试集时间点：返回 [(shot, time_dir, mode)]，跳过 _excluded/。"""
    pts = []
    for shot_dir in sorted(Path(results_dir).iterdir()):
        if not shot_dir.is_dir() or not shot_dir.name.isdigit():
            continue
        for td in sorted(shot_dir.iterdir()):
            if td.name.startswith('_excluded'):
                continue
            meta_path = td / 'metadata.json'
            if not meta_path.exists():
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            pts.append((int(shot_dir.name), td.name, meta.get('plasma_mode', 'unknown')))
    return pts


def auc_from_scores(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(labels) < 2 or labels.min() == labels.max():
        return float('nan')
    order = np.argsort(scores)[::-1]
    labels = labels[order]
    tpr = np.cumsum(labels) / labels.sum()
    fpr = np.cumsum(1 - labels) / (1 - labels).sum()
    return float(np.trapz(tpr, fpr))


def main():
    parser = argparse.ArgumentParser(description='多任务 L/H 分类测试集评估')
    parser.add_argument('--models', type=str, default='./profile_nn_models_mode')
    parser.add_argument('--results', type=str, default='./paper/paper_results')
    parser.add_argument('--output', type=str,
                        default='./paper/paper_results/mode_classification.csv')
    parser.add_argument('--aucbest', action='store_true',
                        help='使用 {Arch}_{diag}_aucbest.pt（AUC 最优检查点，论文报告口径）')
    args = parser.parse_args()

    ckpt_suffix = '_aucbest' if args.aucbest else ''
    loaded = load_models(args.models, ckpt_suffix)
    if not loaded:
        print("无可用模型，请先运行 train_mode.py（Phase 3）。")
        sys.exit(1)

    pts = collect_time_points(args.results)
    print(f"测试时间点: {len(pts)} 个（含 unknown）")

    rows = []
    for shot, td, mode in pts:
        shot_dir = Path(args.results) / str(shot) / td
        row = {'shot': shot, 'time_dir': td, 'true_mode': mode}
        for (arch, diag), model in loaded.items():
            p = predict(model, arch, diag, shot_dir)
            if p is None:
                continue
            row[f'{arch}_{diag}'] = f'{p:.4f}'
        # 集成：所有可用 (arch, diag) 头的 sigmoid 概率均值
        ps = [float(v) for k, v in row.items() if k not in ('shot', 'time_dir', 'true_mode')]
        if ps:
            row['p_h_ens'] = f'{np.mean(ps):.4f}'
        rows.append(row)

    fieldnames = list(rows[0].keys()) if rows else []
    with open(args.output, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"CSV 已保存: {args.output}")

    # ---- 指标（仅 H/L 有标签点）----
    for (arch, diag), model in loaded.items():
        key = f'{arch}_{diag}'
        labeled = [(float(r[key]), r['true_mode']) for r in rows
                   if key in r and r['true_mode'] in ('H', 'L')]
        if len(labeled) < 2:
            continue
        scores = np.array([p for p, m in labeled])
        labels = np.array([1 if m == 'H' else 0 for p, m in labeled])
        pred = (scores >= 0.5).astype(int)
        acc = float((pred == labels).mean())
        bal = float((pred[labels == 1].mean() + (1 - pred[labels == 0]).mean()) / 2
                    if labels.sum() not in (0, len(labels)) else acc)
        auc = auc_from_scores(scores, labels)
        tp = int(((pred == 1) & (labels == 1)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        tn = int(((pred == 0) & (labels == 0)).sum())
        print(f"{arch}_{diag}: acc={acc:.3f} bal={bal:.3f} auc={auc:.3f} "
              f"混淆 [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]] n={len(labeled)}")

    # 集成指标
    ens = [(float(r['p_h_ens']), r['true_mode']) for r in rows
           if 'p_h_ens' in r and r['true_mode'] in ('H', 'L')]
    if len(ens) >= 2:
        scores = np.array([p for p, m in ens])
        labels = np.array([1 if m == 'H' else 0 for p, m in ens])
        pred = (scores >= 0.5).astype(int)
        acc = float((pred == labels).mean())
        bal = float((pred[labels == 1].mean() + (1 - pred[labels == 0]).mean()) / 2
                    if labels.sum() not in (0, len(labels)) else acc)
        auc = auc_from_scores(scores, labels)
        print(f"\n集成 (Te+ne × 5 架构): acc={acc:.3f} bal={bal:.3f} auc={auc:.3f} "
              f"n={len(ens)}")

    # unknown 组 P(H)（供 Dα 图重标注）
    unk = [(r['shot'], r['time_dir'], float(r['p_h_ens'])) for r in rows
           if 'p_h_ens' in r and r['true_mode'] not in ('H', 'L')]
    if unk:
        print(f"\nunknown 组集成 P(H): {len(unk)} 个")
        for shot, td, p in unk:
            print(f"  {shot} @ {td}: P(H)={p:.3f}")


if __name__ == '__main__':
    main()
