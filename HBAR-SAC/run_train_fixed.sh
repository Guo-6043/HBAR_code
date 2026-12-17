#!/bin/bash

# SAC训练脚本 - 固定终点模式
# 适用于学习特定路径的导航任务

echo "=========================================="
echo "SAC 固定终点模式训练"
echo "=========================================="
echo "起点: 左下方 (-3.5, -3.5)"
echo "终点: 右上方 (3.5, 3.5)"
echo "课程学习: 不启用"
echo "模型目录: ./pytorch_models/fixed"
echo "=========================================="
echo ""

cd "$(dirname "$0")"
mkdir -p logs
python train_velodyne_sac.py \
    --mode fixed \
    --max_timesteps 5000000 \
    --batch_size 256 \
    --lr 3e-4 \
    --gamma 0.99 \
    --tau 0.005 \
    --automatic_entropy_tuning \
    --episodes_per_epoch 50 \
    --eval_episodes 10 \
    --save_model \
    --model_dir ./pytorch_models \
    2>&1 | tee logs/train_fixed_$(date +%Y%m%d_%H%M%S).log
