#!/usr/bin/env bash
# 完整复现流程：训练（含三种融合方式 + 两种消融）并生成测试集预测。
# 运行前请先安装依赖：pip install -r requirements.txt
set -e
cd "$(dirname "$0")"

# 若存在 conda，优先激活 py311 环境
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate py311
fi

# 1) 主模型：concat 融合（双模态）
python train.py --fusion concat --modality both
# 2) 其它融合方式（公平对比）
python train.py --fusion gated --modality both
python train.py --fusion attn  --modality both
# 3) 消融实验
python train.py --fusion concat --modality text
python train.py --fusion concat --modality image

# 4) 用最优的 concat 双模态模型生成测试集预测
python predict.py --fusion concat --modality both

echo "全部完成。结果见 output/ 目录。"
