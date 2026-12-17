#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/train_dynamic_fixed_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"
exec > >(tee "$LOG_FILE") 2>&1
export PYTHONUNBUFFERED=1

echo "=========================================="
echo "SAC 动态障碍物固定终点模式训练"
echo "=========================================="
echo "环境: SAC_Dynamic.launch"
echo "训练脚本: train_dynamic_velodyne_sac.py"
echo "初始化模型: ./pytorch_models/fixed/SAC_velodyne_fixed_best_*.pth"
echo "动态模型目录: ./pytorch_models_dynamic/fixed"
echo "断点续训: 不启用"
echo "日志文件: logs/$(basename "$LOG_FILE")"
echo "启动命令: python3 -u train_dynamic_velodyne_sac.py --mode fixed --save_model --pretrained_model_dir ./pytorch_models --dynamic_model_dir ./pytorch_models_dynamic"
echo "=========================================="
echo ""

cd "$SCRIPT_DIR"
python3 -u train_dynamic_velodyne_sac.py \
  --mode fixed \
  --save_model \
  --pretrained_model_dir ./pytorch_models \
  --dynamic_model_dir ./pytorch_models_dynamic
