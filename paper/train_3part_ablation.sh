#!/bin/bash
# ================================================================
# train_3part_ablation.sh — 三部分重构所需的新训练（服务器端）
#
# 共 27 次训练：
#   0) physics-on Transformer Te/ne/Ti 重训（恢复 w_log=0.1 后，3 次）
#      → 暂存目录 profile_nn_models_tf_retrain/（不直接覆盖基线，取回验证后再替换）
#   1) ne 逐约束消融：4 架构 × 4 单约束关闭 = 16 次
#      （调 paper/train_per_constraint_ablation.py --datatype ne，
#        输出 profile_nn_models_ablation_pc_ne/）
#   2) ne physics-off：4 架构（全部约束置零，输出 profile_nn_models_ablation/）
#   3) Ti physics-off：4 架构（同上）
#
# 注意：第 0 步要求服务器端 profile_nn/transformer_baseline.py 为已恢复
# w_log 的版本（与本地同步；6386662 误删回归已修复）。
#
# 用法（服务器端）:
#   cd ~/fit
#   bash paper/train_3part_ablation.sh 2>&1 | tee train_3part.log
# ================================================================

DATA_DIR="./profile_nn_data"
EPOCHS=500

# HPC SDK 冲突规避
PYTORCH_RUN() {
    env LD_LIBRARY_PATH=$(echo $LD_LIBRARY_PATH | tr ':' '\n' | grep -v hpc_sdk | tr '\n' ':') python3 "$@"
}

echo "============================================"
echo "3-part restructure training"
echo "  Part 0/3: physics-on Transformer retrain Te/ne/Ti (3 runs)"
echo "  Part 1/3: ne per-constraint (16 runs)"
echo "  Part 2/3: ne physics-off (4 runs)"
echo "  Part 3/3: Ti physics-off (4 runs)"
echo "============================================"

# ---------- 0) physics-on Transformer 重训（恢复 log 项，3 次） ----------
echo ""
echo "########## [0/3] physics-on Transformer retrain (with w_log) ##########"
mkdir -p ./profile_nn_models_tf_retrain

for DT in Te ne Ti; do
    echo "--- Transformer $DT (physics-on, retrain) ---"
    PYTORCH_RUN -m profile_nn.transformer_baseline \
        --data "$DATA_DIR" --datatype "$DT" \
        --epochs "$EPOCHS" --output ./profile_nn_models_tf_retrain
done

# ---------- 1) ne 逐约束消融（16 次，自带 training_log.txt） ----------
echo ""
echo "########## [1/3] ne per-constraint ablation ##########"
PYTORCH_RUN paper/train_per_constraint_ablation.py --datatype ne

# ---------- 2) ne physics-off（4 次） ----------
echo ""
echo "########## [2/3] ne physics-off (pure MSE) ##########"
mkdir -p ./profile_nn_models_ablation

echo "--- ProfileNet ne (pure MSE) ---"
PYTORCH_RUN -m profile_nn.train \
    --data "$DATA_DIR" --datatype ne \
    --epochs "$EPOCHS" --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

echo "--- LSTM ne (pure MSE) ---"
PYTORCH_RUN -m profile_nn.lstm_baseline \
    --data "$DATA_DIR" --datatype ne --epochs "$EPOCHS" \
    --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

echo "--- CNN-1D ne (pure MSE) ---"
PYTORCH_RUN -m profile_nn.cnn_baseline \
    --data "$DATA_DIR" --datatype ne --epochs "$EPOCHS" \
    --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

echo "--- Transformer ne (pure MSE) ---"
PYTORCH_RUN -m profile_nn.transformer_baseline \
    --data "$DATA_DIR" --datatype ne --epochs "$EPOCHS" \
    --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

# ---------- 3) Ti physics-off（4 次） ----------
echo ""
echo "########## [3/3] Ti physics-off (pure MSE) ##########"

echo "--- ProfileNet Ti (pure MSE) ---"
PYTORCH_RUN -m profile_nn.train \
    --data "$DATA_DIR" --datatype Ti \
    --epochs "$EPOCHS" --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

echo "--- LSTM Ti (pure MSE) ---"
PYTORCH_RUN -m profile_nn.lstm_baseline \
    --data "$DATA_DIR" --datatype Ti --epochs "$EPOCHS" \
    --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

echo "--- CNN-1D Ti (pure MSE) ---"
PYTORCH_RUN -m profile_nn.cnn_baseline \
    --data "$DATA_DIR" --datatype Ti --epochs "$EPOCHS" \
    --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

echo "--- Transformer Ti (pure MSE) ---"
PYTORCH_RUN -m profile_nn.transformer_baseline \
    --data "$DATA_DIR" --datatype Ti --epochs "$EPOCHS" \
    --output ./profile_nn_models_ablation \
    --w-mono 0 --w-bdy 0 --w-smooth 0 --w-log 0

echo ""
echo "============================================"
echo "3-part training complete"
echo "  profile_nn_models_tf_retrain/      (3 physics-on Transformer retrains)"
echo "  profile_nn_models_ablation_pc_ne/  (16 per-constraint ne models)"
echo "  profile_nn_models_ablation/        (+8 physics-off ne/Ti models)"
echo "============================================"
