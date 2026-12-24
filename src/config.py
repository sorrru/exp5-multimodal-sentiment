"""全局配置。所有超参数集中在这里，保证结果可复现。"""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    # ---------- 数据 ----------
    data_dir: str = "data"
    train_file: str = "train.txt"
    test_file: str = "test_without_label.txt"
    # 标签 -> id（按字母序排列，保持稳定）
    label2id: dict = field(default_factory=lambda: {"negative": 0, "neutral": 1, "positive": 2})
    id2label: dict = field(default_factory=lambda: {0: "negative", 1: "neutral", 2: "positive"})

    # ---------- 模型 ----------
    clip_model: str = "openai/clip-vit-base-patch32"
    embed_dim: int = 512                 # clip-vit-base-patch32 的输出维度
    max_text_len: int = 64               # 文本截断长度（本数据文本平均 ~13 词）
    fusion: str = "concat"               # concat / gated / attn（三种融合方式）
    modality: str = "both"               # both / text / image（用于消融）
    proj_dim: int = 256                  # 融合前的投影维度
    hidden_dims: Tuple[int, ...] = (256, 128)  # 分类头 MLP 隐藏层
    dropout: float = 0.3
    freeze_backbone: bool = True         # 冻结 CLIP 主干

    # ---------- 训练 ----------
    seed: int = 42
    val_ratio: float = 0.15              # 从训练集划分的验证集比例
    batch_size: int = 64
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.1
    patience: int = 5                    # 早停
    num_workers: int = 0                 # macOS/MPS 上建议 0
    loss: str = "ce"                     # ce / focal
    focal_gamma: float = 2.0
    use_weighted_loss: bool = True       # 类别不平衡，使用类别加权
    tune_backbone: bool = False          # 是否微调 CLIP 主干
    backbone_lr: float = 2e-5            # 微调主干时的学习率（远小于融合头）
    image_aug: bool = True               # 训练时图片增强
    device: str = "auto"                 # auto / cuda / mps / cpu

    # ---------- 输出 ----------
    output_dir: str = "output"


cfg = Config()
