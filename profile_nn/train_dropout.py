# -*- coding: utf-8 -*-
"""
train_dropout.py — MC Dropout 训练（学位论文 5.3.2，服务器执行）

在 4 个 DeepONet 变体（profile/lstm/transformer/cnn_deeponet）× Te/ne 的
编码器最后一个 Linear 前注入 nn.Dropout(p=0.1)，从 V4 检查点微调回归任务
（PhysicsConstrainedLoss，与原协议一致），保存到 profile_nn_models_dropout/。

Transformer 特例：不包装 torch 内部 linear2（新版 torch 会直接访问
. weight 属性 → AttributeError），直接复用 TransformerEncoderLayer 自带的
dropout/dropout1/dropout2（V4 构造时 p=0.1，训练期间一直启用）。

推理时保持 model.train() 重复前向 M 次即得 MC Dropout 预测区间
（见 profile_nn/infer_dropout.py）。

用法（服务器）:
  env LD_LIBRARY_PATH=$LD_CLEAN python3 -m profile_nn.train_dropout \
      --data ./profile_nn_data --init-from ./profile_nn_models \
      --output ./profile_nn_models_dropout --epochs 200
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from profile_nn.model import (
    ProfileNet_Te, ProfileNet_ne, PhysicsConstrainedLoss,
)
from profile_nn.lstm_baseline import LSTMProfileNet_Te, LSTMProfileNet_ne
from profile_nn.transformer_baseline import TransformerProfileNet_Te, TransformerProfileNet_ne
from profile_nn.cnn_deeponet import CNNDeepONet_Te, CNNDeepONet_ne
from profile_nn.dataset import ProfileDataset, collate_fn
from profile_nn.cnn_baseline import GridDataset, collate_cnn

ARCHES = ['profile', 'lstm', 'transformer', 'cnn_deeponet']
BUILDERS = {
    'profile': {'Te': ProfileNet_Te, 'ne': ProfileNet_ne},
    'lstm': {'Te': LSTMProfileNet_Te, 'ne': LSTMProfileNet_ne},
    'transformer': {'Te': TransformerProfileNet_Te, 'ne': TransformerProfileNet_ne},
    'cnn_deeponet': {'Te': CNNDeepONet_Te, 'ne': CNNDeepONet_ne},
}
CKPT_PREFIX = {
    'profile': 'ProfileNet',
    'lstm': 'LSTM',
    'transformer': 'Transformer',
    'cnn_deeponet': 'CNNDeepONet',
}


def insert_dropout_before_last_linear(encoder, p=0.1):
    """在编码器最后一个 nn.Linear（无 Linear 则最后一个 Conv1d）前注入
    nn.Dropout(p)（原位修改）。CNN-DeepONet 编码器为纯卷积，无 Linear。"""
    lins = [(name, m) for name, m in encoder.named_modules()
            if isinstance(m, nn.Linear)]
    if not lins:
        lins = [(name, m) for name, m in encoder.named_modules()
                if isinstance(m, nn.Conv1d)]
    if not lins:
        raise ValueError('编码器中未找到 Linear/Conv1d 层')
    path = lins[-1][0]
    parts = path.split('.')
    parent = encoder
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    child_name = parts[-1]
    child = parent[int(child_name)] if child_name.isdigit() else getattr(parent, child_name)
    wrapped = nn.Sequential(nn.Dropout(p=p), child)
    if child_name.isdigit():
        parent[int(child_name)] = wrapped
    else:
        setattr(parent, child_name, wrapped)
    return path


def build_model(arch, diag, init_sd):
    cls = BUILDERS[arch][diag]
    if arch == 'transformer':
        max_len = init_sd['encoder.pos_embed'].shape[1] if init_sd else 64
        hidden = init_sd['encoder.pos_embed'].shape[2] if init_sd else 64
        model = cls(hidden=hidden, max_len=max_len)
    else:
        model = cls()
    if init_sd is not None:
        model.load_state_dict(init_sd, strict=True)
    return model


def train_one(arch, diag, data_dir, init_dir, output_dir, epochs, batch_size, lr, device):
    print(f'\n{"="*60}', flush=True)
    print(f'MC Dropout 训练 {arch}_{diag} (p=0.1, 微调自 V4)', flush=True)
    print(f'{"="*60}', flush=True)

    is_grid = (arch == 'cnn_deeponet')
    if is_grid:
        # CNN-DeepONet 吃网格输入（与 CNN-1D 同族），用 GridDataset 分层划分
        train_ds = GridDataset(data_dir, diag, split='train',
                               split_method='stratified')
        val_ds = GridDataset(data_dir, diag, split='val', split_method='stratified')
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  collate_fn=collate_cnn, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                collate_fn=collate_cnn)
    else:
        train_ds = ProfileDataset(data_dir, diag, split='train')
        val_ds = ProfileDataset(data_dir, diag, split='val')
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  collate_fn=collate_fn, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                collate_fn=collate_fn)

    ckpt_path = os.path.join(init_dir, f'{CKPT_PREFIX[arch]}_{diag}.pt')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = build_model(arch, diag, ckpt['model_state_dict'])
    if arch == 'transformer':
        # 不包装 torch 内部 linear2（新版 torch 会直接访问 .weight 属性 → AttributeError）。
        # TransformerEncoderLayer 自带 dropout/dropout1/dropout2（V4 构造时 p=0.1，训练期间
        # 一直启用），MC Dropout 直接复用内置 dropout：推理时 model.train() 即激活。
        for layer in model.encoder.transformer.layers:
            layer.dropout.p = layer.dropout1.p = layer.dropout2.p = 0.1
        path = 'builtin-attn-ffn'
    else:
        path = insert_dropout_before_last_linear(model.encoder, p=0.1)
    print(f'  dropout 注入: encoder.{path} 前 (p=0.1)', flush=True)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = PhysicsConstrainedLoss()

    best_val = float('inf')
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience, bad = 50, 0

    for epoch in range(epochs):
        model.train()
        tr_losses = []
        for batch in train_loader:
            if is_grid:
                X, Y = [b.to(device) for b in batch]
                optimizer.zero_grad()
                y_pred = model(X)
            else:
                X, mask, Y = [b.to(device) for b in batch]
                optimizer.zero_grad()
                y_pred = model(X, mask)
            loss, _ = criterion(y_pred, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_losses.append(float(loss.detach()))
        scheduler.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for batch in val_loader:
                if is_grid:
                    X, Y = [b.to(device) for b in batch]
                    y_pred = model(X)
                else:
                    X, mask, Y = [b.to(device) for b in batch]
                    y_pred = model(X, mask)
                loss, _ = criterion(y_pred, Y)
                va_losses.append(float(loss.detach()))
        v = float(np.mean(va_losses))
        if v < best_val - 1e-6:
            best_val = v
            best_state = {k: v2.cpu().clone() for k, v2 in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f'  早停于 epoch {epoch+1}', flush=True)
                break
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f'  Epoch {epoch+1:3d}/{epochs} | train={np.mean(tr_losses):.4e} '
                  f'val={v:.4e} (best {best_val:.4e})', flush=True)

    os.makedirs(output_dir, exist_ok=True)
    model.load_state_dict(best_state)
    save_path = os.path.join(output_dir, f'{CKPT_PREFIX[arch]}_{diag}_dropout.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'datatype': diag, 'arch': arch, 'dropout_p': 0.1,
        'dropout_at': f'encoder.{path}', 'best_val': best_val,
    }, save_path)
    print(f'  已保存: {save_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='MC Dropout 编码器重训')
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--init-from', type=str, default='./profile_nn_models')
    parser.add_argument('--output', type=str, default='./profile_nn_models_dropout')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--arch', type=str, default='all',
                        choices=ARCHES + ['all'])
    parser.add_argument('--datatype', type=str, default='all',
                        choices=['Te', 'ne', 'all'])
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'])
    args = parser.parse_args()

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print('CUDA 不可用，回退 CPU', flush=True)
        device = 'cpu'

    arches = ARCHES if args.arch == 'all' else [args.arch]
    datatypes = ['Te', 'ne'] if args.datatype == 'all' else [args.datatype]
    ok, fail = 0, 0
    for diag in datatypes:
        for arch in arches:
            try:
                train_one(arch, diag, args.data, args.init_from, args.output,
                          args.epochs, args.batch_size, args.lr, device)
                ok += 1
            except Exception as e:
                fail += 1
                print(f'  {arch}_{diag} 失败: {e}', flush=True)
                import traceback
                traceback.print_exc()
    print(f'\n完成: {ok} 成功 / {fail} 失败 | 模型目录: {os.path.abspath(args.output)}',
          flush=True)


if __name__ == '__main__':
    main()
