"""多任务训练脚本：剖面回归（PhysicsConstrainedLoss）+ L/H 模式分类（BCE）。

在现有剖面拟合模型（V4 检查点）的共享编码器潜向量 z 上挂接 ModeHead，
联合训练：L = L_PC + λ_cls · BCEWithLogits（仅对 mode_label≥0 的样本计入分类项；
unknown 与合成样本只进回归项）。

训练模式：
  - 微调（默认）：从 V4 检查点初始化（--init-from ./profile_nn_models），lr=1e-4
  - 线性探针（--freeze-encoder）：冻结除 ModeHead 外的全部参数
  - 从头训练：--init-from scratch（回退方案）

使用方法：
    python -m profile_nn.train_mode --data ./profile_nn_data --datatype Te \
        --arch profile --init-from ./profile_nn_models --output ./profile_nn_models_mode
    python -m profile_nn.train_mode --data ./profile_nn_data --datatype all --arch all \
        --freeze-encoder
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from profile_nn.model import (
    ProfileNet_Te, ProfileNet_ne, ProfileNet_Ti, PhysicsConstrainedLoss,
)
from profile_nn.lstm_baseline import (
    LSTMProfileNet_Te, LSTMProfileNet_ne, LSTMProfileNet_Ti,
)
from profile_nn.transformer_baseline import (
    TransformerProfileNet_Te, TransformerProfileNet_ne, TransformerProfileNet_Ti,
)
from profile_nn.cnn_deeponet import (
    CNNDeepONet_Te, CNNDeepONet_ne, CNNDeepONet_Ti,
)
from profile_nn.cnn_baseline import (
    ProfileCNN, ProfileCNN_Ti, GridDataset, collate_cnn_with_mode, GRID_SIZE,
)
from profile_nn.dataset import (
    ProfileDataset, StratifiedProfileDataset,
    collate_fn_with_mode, load_h98_labels,
)
from profile_nn.mode_classifier import ModeHead

# 架构注册表：arch -> {datatype: builder}
BUILDERS = {
    'profile': {'Te': ProfileNet_Te, 'ne': ProfileNet_ne, 'Ti': ProfileNet_Ti},
    'lstm': {'Te': LSTMProfileNet_Te, 'ne': LSTMProfileNet_ne, 'Ti': LSTMProfileNet_Ti},
    'transformer': {'Te': TransformerProfileNet_Te, 'ne': TransformerProfileNet_ne,
                    'Ti': TransformerProfileNet_Ti},
    'cnn_deeponet': {'Te': CNNDeepONet_Te, 'ne': CNNDeepONet_ne, 'Ti': CNNDeepONet_Ti},
    'cnn1d': {'Te': ProfileCNN, 'ne': ProfileCNN, 'Ti': ProfileCNN_Ti},
}
GRID_ARCHES = {'cnn_deeponet', 'cnn1d'}
# arch -> V4 检查点/输出文件名前缀（与 profile_nn_models/ 命名一致）
CKPT_PREFIX = {
    'profile': 'ProfileNet',
    'lstm': 'LSTM',
    'transformer': 'Transformer',
    'cnn_deeponet': 'CNNDeepONet',
    'cnn1d': 'CNN',
}


def infer_transformer_max_len(sd):
    """从检查点 state_dict 反推 Transformer 的 max_len（与 infer_transformer 一致）。"""
    for key in ['encoder.pos_embed', 'encoder_main.pos_embed']:
        if key in sd:
            return sd[key].shape[1]
    return 64


def build_model(arch, datatype, init_sd=None):
    """构造模型（Transformer 按检查点 config 反推 max_len）。"""
    cls = BUILDERS[arch][datatype]
    if arch == 'transformer':
        max_len = infer_transformer_max_len(init_sd) if init_sd else 64
        hidden = (init_sd['encoder_main.pos_embed'].shape[2] if init_sd and datatype == 'Ti'
                  else (init_sd['encoder.pos_embed'].shape[2] if init_sd else 64))
        model = cls(hidden=hidden, max_len=max_len)
    else:
        model = cls()
    return model


def head_dim(model):
    """ModeHead 输入维度：CNN-1D 为 base_channels（Ti 为 2×），其余为 hidden。"""
    if isinstance(model, ProfileCNN_Ti):
        return 2 * model.base_channels
    if isinstance(model, ProfileCNN):
        return model.base_channels
    return model.hidden


def auc_from_scores(scores, labels):
    """手写梯形积分 AUC（避免 sklearn 依赖）。scores/abels 为 0/1 一维数组。"""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(labels) < 2 or labels.min() == labels.max():
        return float('nan')
    order = np.argsort(scores)[::-1]
    labels = labels[order]
    tpr = np.cumsum(labels) / labels.sum()
    fpr = np.cumsum(1 - labels) / (1 - labels).sum()
    return float(np.trapz(tpr, fpr))


def train_one_model(datatype, arch, data_dir, output_dir, epochs=300, batch_size=64,
                    lr=1e-4, w_mono=0.05, w_bdy=0.05, w_smooth=0.01, w_log=0.1,
                    lambda_cls=0.5, pos_weight=None, patience=100, device='cpu',
                    split_method='stratified', h98_csv=None, init_from=None,
                    freeze_encoder=False):
    """训练单个 (架构, 诊断) 的多任务模型。"""
    print(f"\n{'='*60}")
    print(f"多任务训练 {arch}_{datatype}  (λ_cls={lambda_cls}, freeze={freeze_encoder})")
    print(f"{'='*60}")

    if h98_csv is None:
        h98_csv = os.path.join(data_dir, 'h98_index.csv')
    if not os.path.exists(h98_csv):
        print(f"[WARN] 未找到 h98_index.csv ({h98_csv})：所有样本 mode_label=-1，"
              f"分类项恒为 0，仅回归有效。请先在服务器上运行 paper/label_h98.py。")

    is_grid = (arch in GRID_ARCHES)
    if is_grid:
        # GridDataset 需显式传 split_method（默认 'random' 会造成同炮泄漏，
        # 与散点架构的 stratified 划分不可比——2026-12-14 修正）
        train_ds = GridDataset(data_dir, datatype, split='train',
                               h98_csv=h98_csv, split_method=split_method)
        val_ds = GridDataset(data_dir, datatype, split='val',
                             h98_csv=h98_csv, split_method=split_method)
    elif split_method == 'stratified':
        train_ds = StratifiedProfileDataset(data_dir, datatype, split='train',
                                            h98_csv=h98_csv)
        val_ds = StratifiedProfileDataset(data_dir, datatype, split='val',
                                          h98_csv=h98_csv)
    else:
        train_ds = ProfileDataset(data_dir, datatype, split='train',
                                  h98_csv=h98_csv)
        val_ds = ProfileDataset(data_dir, datatype, split='val',
                                h98_csv=h98_csv)
    print(f"训练集: {len(train_ds)} 样本, 验证集: {len(val_ds)} 样本")

    collate = collate_cnn_with_mode if is_grid else collate_fn_with_mode
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate)

    # ---- 标签统计与 pos_weight ----
    if split_method == 'stratified':
        train_labels = np.array([it['mode_label'] for it in train_ds], dtype=int)
    else:
        train_labels = np.array([it['mode_label'] for it in train_ds], dtype=int)
    n_h = int((train_labels == 1).sum())
    n_l = int((train_labels == 0).sum())
    print(f"训练集标签: {n_h} H / {n_l} L / {(train_labels < 0).sum()} unknown")
    if pos_weight is None and n_h > 0:
        pos_weight = n_l / max(n_h, 1)
        print(f"pos_weight 自动 = n_L/n_H = {pos_weight:.2f}")
    pos_weight_t = torch.tensor(float(pos_weight or 1.0), device=device)

    # ---- 模型：V4 初始化 + 挂分类头 ----
    init_sd = None
    if init_from and init_from != 'scratch':
        ckpt_path = os.path.join(init_from, f'{CKPT_PREFIX[arch]}_{datatype}.pt')
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"初始化检查点不存在: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        init_sd = ckpt['model_state_dict']
        print(f"从 {ckpt_path} 初始化（V4 检查点）")

    model = build_model(arch, datatype, init_sd)
    if init_sd is not None:
        model.load_state_dict(init_sd, strict=True)  # mode_head 未注册 → strict 成功
    model.mode_head = ModeHead(head_dim(model)).to(device)
    model = model.to(device)

    if freeze_encoder:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.mode_head.parameters():
            p.requires_grad = True
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        print(f"线性探针模式：仅训练 {len(trainable)} 个张量（ModeHead）")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {n_params:,}")

    criterion = PhysicsConstrainedLoss(w_mono=w_mono, w_bdy=w_bdy,
                                       w_smooth=w_smooth, w_log=w_log)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    is_ti = (datatype == 'Ti')
    best_val_total = float('inf')
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    best_auc = -1.0
    best_auc_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    best_auc_metrics = {}
    patience_counter = 0
    history = {'train': [], 'val': []}
    best_metrics = {}

    def forward_batch(model, batch):
        if is_grid:
            if is_ti:
                x_main, x_ped, Y, mode_label = [b.to(device) for b in batch]
                return model.forward_with_mode(x_main, x_ped), Y, mode_label
            x_main, Y, mode_label = [b.to(device) for b in batch]
            return model.forward_with_mode(x_main), Y, mode_label
        if is_ti:
            X, mask, X_ped, mask_ped, Y, mode_label = [b.to(device) for b in batch]
            return model.forward_with_mode(X, mask, X_ped, mask_ped), Y, mode_label
        X, mask, Y, mode_label = [b.to(device) for b in batch]
        return model.forward_with_mode(X, mask), Y, mode_label

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            (y_pred, logits), Y, mode_label = forward_batch(model, batch)

            loss_pc, loss_dict = criterion(y_pred, Y)
            valid = mode_label >= 0
            if valid.any():
                loss_cls = F.binary_cross_entropy_with_logits(
                    logits[valid].squeeze(-1), mode_label[valid].float(),
                    pos_weight=pos_weight_t)
                loss_dict['cls'] = float(loss_cls.detach())
                total = loss_pc + lambda_cls * loss_cls
            else:
                loss_dict['cls'] = 0.0
                total = loss_pc
            loss_dict['total'] = float(total.detach())

            if total.requires_grad:
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            # 批内无有效标签（全部 unknown）时 total 无梯度路径（尤其冻结模式），跳过
            train_losses.append(loss_dict)

        scheduler.step()

        model.eval()
        val_losses = []
        val_scores, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                (y_pred, logits), Y, mode_label = forward_batch(model, batch)
                loss_pc, loss_dict = criterion(y_pred, Y)
                valid = mode_label >= 0
                if valid.any():
                    loss_cls = F.binary_cross_entropy_with_logits(
                        logits[valid].squeeze(-1), mode_label[valid].float(),
                        pos_weight=pos_weight_t)
                    loss_dict['cls'] = float(loss_cls.detach())
                    loss_dict['total'] = (float(loss_pc.detach())
                                          + lambda_cls * float(loss_cls.detach()))
                else:
                    loss_dict['cls'] = 0.0
                    loss_dict['total'] = float(loss_pc.detach())
                val_losses.append(loss_dict)
                p = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                val_scores.extend(p.tolist())
                val_labels.extend(mode_label.cpu().tolist())

        def avg_key(dicts, key):
            return float(np.mean([d.get(key, 0.0) for d in dicts]))

        train_avg = {k: avg_key(train_losses, k) for k in train_losses[0]}
        val_avg = {k: avg_key(val_losses, k) for k in val_losses[0]}
        history['train'].append(train_avg)
        history['val'].append(val_avg)

        # 分类指标（仅有效标签）
        valid_idx = [i for i, l in enumerate(val_labels) if l >= 0]
        if len(valid_idx) >= 2:
            sc = np.array(val_scores)[valid_idx]
            lb = np.array(val_labels)[valid_idx]
            pred = (sc >= 0.5).astype(int)
            acc = float((pred == lb).mean())
            auc = auc_from_scores(sc, lb)
        else:
            acc, auc = float('nan'), float('nan')

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | 训练 total={train_avg['total']:.4e} "
                  f"cls={train_avg['cls']:.4e} | 验证 total={val_avg['total']:.4e} "
                  f"| val_acc={acc:.3f} val_auc={auc if np.isnan(auc) else round(auc, 3)}")

        val_total = val_avg['total']
        if val_total < best_val_total - 1e-6:
            best_val_total = val_total
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {'val_acc': acc, 'val_auc': auc, 'epoch': epoch + 1}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停于 epoch {epoch+1}")
                break

        # AUC 最优检查点（早停按 total 会选中回归主导的轮次，分类指标非最优；
        # 另存 AUC 最优快照供评估与论文报告使用——2026-12-14 修正）
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_auc_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_auc_metrics = {'val_acc': acc, 'val_auc': auc, 'epoch': epoch + 1}

    model.load_state_dict(best_state)
    fname = f'{CKPT_PREFIX[arch]}_{datatype}.pt'
    save_path = os.path.join(output_dir, fname)
    torch.save({
        'model_state_dict': model.state_dict(),
        'datatype': datatype,
        'arch': arch,
        'history': history,
        'best_metrics': best_metrics,
        'config': {
            'hidden': model.hidden if hasattr(model, 'hidden') else None,
            'num_output': 201,
            'w_mono': w_mono, 'w_bdy': w_bdy, 'w_smooth': w_smooth, 'w_log': w_log,
            'lambda_cls': lambda_cls, 'pos_weight': float(pos_weight or 1.0),
            'init_from': init_from, 'freeze_encoder': freeze_encoder,
            'split_method': split_method, 'h98_csv': h98_csv,
            'head_dim': head_dim(model),
        },
    }, save_path)
    print(f"模型已保存至 {save_path}")
    print(f"最佳验证: total={best_val_total:.4e}, "
          f"acc={best_metrics.get('val_acc')}, auc={best_metrics.get('val_auc')}")

    # AUC 最优检查点（另存；评估与论文报告优先使用）
    if best_auc_state:
        model.load_state_dict(best_auc_state)
        auc_save_path = os.path.join(output_dir,
                                     f'{CKPT_PREFIX[arch]}_{datatype}_aucbest.pt')
        torch.save({
            'model_state_dict': model.state_dict(),
            'datatype': datatype,
            'arch': arch,
            'history': history,
            'best_metrics': best_auc_metrics,
            'config': {
                'hidden': model.hidden if hasattr(model, 'hidden') else None,
                'num_output': 201,
                'w_mono': w_mono, 'w_bdy': w_bdy, 'w_smooth': w_smooth, 'w_log': w_log,
                'lambda_cls': lambda_cls, 'pos_weight': float(pos_weight or 1.0),
                'init_from': init_from, 'freeze_encoder': freeze_encoder,
                'split_method': split_method, 'h98_csv': h98_csv,
                'head_dim': head_dim(model),
            },
        }, auc_save_path)
        print(f"AUC 最优模型已保存至 {auc_save_path} "
              f"(acc={best_auc_metrics.get('val_acc')}, "
              f"auc={best_auc_metrics.get('val_auc')}, "
              f"epoch={best_auc_metrics.get('epoch')})")

    return model, history


def main():
    parser = argparse.ArgumentParser(description='多任务训练：剖面回归 + L/H 模式分类')
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--datatype', type=str, default='all',
                        choices=['Te', 'ne', 'Ti', 'all'])
    parser.add_argument('--arch', type=str, default='all',
                        choices=['profile', 'lstm', 'transformer', 'cnn_deeponet',
                                 'cnn1d', 'all'])
    parser.add_argument('--output', type=str, default='./profile_nn_models_mode')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--w-mono', type=float, default=0.05)
    parser.add_argument('--w-bdy', type=float, default=0.05)
    parser.add_argument('--w-smooth', type=float, default=0.01)
    parser.add_argument('--w-log', type=float, default=0.1)
    parser.add_argument('--lambda-cls', type=float, default=0.5,
                        help='分类损失权重 λ_cls')
    parser.add_argument('--pos-weight', type=float, default=None,
                        help='BCE 正类权重（默认自动 = n_L/n_H）')
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--split-method', type=str, default='stratified',
                        choices=['random', 'stratified'])
    parser.add_argument('--h98-csv', type=str, default=None,
                        help='h98_index.csv 路径（默认 <data>/h98_index.csv）')
    parser.add_argument('--init-from', type=str, default=None,
                        help='V4 检查点目录（scratch=从头训练；None=从头训练）')
    parser.add_argument('--freeze-encoder', action='store_true',
                        help='线性探针模式：冻结编码器/解码器，仅训练 ModeHead')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA 不可用，回退到 CPU")
        device = 'cpu'

    datatypes = ['Te', 'ne', 'Ti'] if args.datatype == 'all' else [args.datatype]
    arches = list(BUILDERS.keys()) if args.arch == 'all' else [args.arch]

    for dt in datatypes:
        for arch in arches:
            try:
                train_one_model(
                    datatype=dt, arch=arch,
                    data_dir=args.data,
                    output_dir=str(output_dir),
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                    w_mono=args.w_mono, w_bdy=args.w_bdy,
                    w_smooth=args.w_smooth, w_log=args.w_log,
                    lambda_cls=args.lambda_cls, pos_weight=args.pos_weight,
                    patience=args.patience, device=device,
                    split_method=args.split_method, h98_csv=args.h98_csv,
                    init_from=args.init_from, freeze_encoder=args.freeze_encoder,
                )
            except FileNotFoundError as e:
                print(f"跳过 {arch}_{dt}: {e}")
            except Exception as e:
                print(f"训练 {arch}_{dt} 时出错: {e}")
                import traceback
                traceback.print_exc()

    print(f"\n模型已保存至 {output_dir.absolute()}")


if __name__ == '__main__':
    main()
