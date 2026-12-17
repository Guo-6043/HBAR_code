#!/bin/bash

# SAC训练脚本 - 随机终点模式（启用课程学习）- 推荐
# 适用于学习通用导航能力，使用课程学习机制提高训练效率

echo "=========================================="
echo "SAC 随机终点模式训练（启用课程学习）"
echo "=========================================="
echo "起点: 左下方 (-3.5, -3.5)"
echo "终点: 随机位置"
echo "课程学习: 启用"
echo "  - 初始半径: 2.5 米"
echo "  - 最大半径: 12.0 米"
echo "  - 升级条件: 成功率 ≥ 70% 且 碰撞率 = 0"
echo "模型目录: ./pytorch_models/random"
echo "=========================================="
echo ""

# 创建日志目录
cd "$(dirname "$0")"
mkdir -p logs

python train_velodyne_sac.py \
    --mode random \
    --use_curriculum \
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
    2>&1 | tee logs/train_random_curriculum_$(date +%Y%m%d_%H%M%S).log
