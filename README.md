# 实验五：多模态情感分析

给定**配对的文本 + 图片**，预测其情感标签（三分类：`positive` / `neutral` / `negative`）。

本仓库实现了一个基于 **CLIP 双塔 + 可切换融合头** 的多模态情感分析模型，冻结 CLIP 主干、仅训练轻量融合头，在 Apple Silicon（MPS）/CUDA/CPU 上均可复现。

---

## 1. 环境要求

- Python 3.11
- 依赖见 [`requirements.txt`](requirements.txt)，一键安装：

```bash
pip install -r requirements.txt
```

> 建议使用独立虚拟环境（如 conda）：`conda create -n py311 python=3.11 -y && conda activate py311`。

---

## 2. 代码文件结构

```
project5/
├── train.txt                   # 训练标签（guid, tag）
├── test_without_label.txt      # 测试集（guid, null）
├── data/                       # 原始数据（图片 + 文本，未提交，需自行放置）
├── train.py                    # 训练入口（含验证评估、消融）
├── predict.py                  # 测试集预测入口
├── run.sh                      # 一键复现脚本
├── requirements.txt            # 环境依赖
├── README.md                   # 本文件
├── .gitignore
├── src/
│   ├── config.py               # 全局超参数
│   ├── preprocess.py           # 文本清洗 + 图片增强
│   ├── dataset.py              # 数据集加载 / 采样
│   ├── model.py                # CLIP 双塔 + 融合头 + 损失函数
│   └── utils.py                # 种子 / 设备 / 指标 / 可视化
└── output/                     # 运行产物（权重、指标、图、测试预测，未提交）
    ├── concat_both/
    ├── gated_both/
    ├── attn_both/
    ├── concat_text/
    ├── concat_image/
    └── test_with_label.txt
```

---

## 3. 完整执行流程

### 3.1 准备数据

将数据按以下方式放置（`guid` 与文件名一一对应）：

```
data/
├── <guid>.txt   # 文本
└── <guid>.jpg   # 图片
train.txt
test_without_label.txt
```

### 3.2 训练 + 预测（一键）

```bash
bash run.sh
```

该脚本会依次执行：

| 命令 | 说明 |
|---|---|
| `python train.py --fusion concat --modality both` | 主模型（拼接融合，双模态） |
| `python train.py --fusion gated --modality both` | 门控融合（对比） |
| `python train.py --fusion attn --modality both` | 注意力融合（对比） |
| `python train.py --fusion concat --modality text` | 消融：仅文本 |
| `python train.py --fusion concat --modality image` | 消融：仅图像 |
| `python predict.py --fusion concat --modality both` | 生成测试集预测 |

也可以单独运行，例如只训练主模型：

```bash
python train.py --fusion concat --modality both --epochs 20
python predict.py --fusion concat --modality both
```

### 3.3 输出

- 每个配置在 `output/<fusion>_<modality>/` 下保存：
  - `head.pt` —— 融合头权重
  - `metrics.json` —— 验证集指标（准确率 / 宏 F1 / 加权 F1 / 每类 P·R·F1 / 混淆矩阵）
  - `training_curve.png` / `confusion_matrix.png`
- `output/test_with_label.txt` —— 测试集预测结果（`null` 已替换为预测标签）。

---

## 4. 方法简介

- **主干**：CLIP（`openai/clip-vit-base-patch32`）冻结，分别提取文本与图像各 512 维特征。
- **融合头**（可切换，共享同一投影层与分类头，保证对比公平）：
  - `concat`：Late Fusion，拼接两个模态投影向量；
  - `gated`：可学习门控，自适应加权融合；
  - `attn`：注意力加权融合。
- **消融**：通过 `--modality text/image` 把被丢弃模态特征置零，模型结构与参数量不变，公平评估单模态贡献。
- **类别不平衡处理**：加权交叉熵（可选 Focal Loss）。
- **预处理**：文本清洗（去 URL / @提及 / RT，保留 hashtag 关键词与 emoji）；图片增强（RandomResizedCrop / 水平翻转 / 颜色抖动，仅训练时）。

### 进阶实验（可选）

`train.py` 还支持两个额外开关，用于探索更激进的方案：

```bash
python train.py --fusion concat --modality both --loss focal                # Focal Loss（类别不平衡）
python train.py --fusion concat --modality both --tune_backbone --batch_size 32  # 微调 CLIP 主干
```

实验结果（验证集）：

| 方案 | 准确率 | 宏 F1 |
|---|---|---|
| 冻结 CLIP + 加权 CE（默认） | 76.17% | **66.26%** |
| 微调 CLIP 主干 + 加权 CE | 72.50% | 62.23% |
| 冻结 CLIP + Focal Loss | 64.00% | 59.26% |

**结论**：微调主干在小样本上过拟合、Focal Loss 在本任务上亦不适用，默认的「冻结 CLIP + 加权 CE」即为最优方案。

---

## 5. 参考仓库与论文

- **CLIP**：Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- **HuggingFace Transformers**（`CLIPModel` / `CLIPTokenizer` / `CLIPImageProcessor`）：https://github.com/huggingface/transformers
- **CLIP 官方仓库**：https://github.com/openai/CLIP
- 多模态情感分析中的 **Late / Early Fusion** 与跨模态交互范式，参考多模态情感分析综述（如 *Multimodal Sentiment Analysis: A Systematic Review* 等）。
- 文本模型思想参考 **BERT**：Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.

---

## 6. 复现说明

- 固定随机种子 `seed=42`，训练/验证按标签分层划分（`val_ratio=0.15`）。
- 结果随硬件（MPS/CUDA）可能存在极小浮点差异，指标量级一致。
