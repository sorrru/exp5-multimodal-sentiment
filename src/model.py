"""多模态情感分析模型：CLIP 双塔 + 可切换的融合头。

融合方式（用于公平对比与消融）：
- concat : Late Fusion，拼接两个模态的投影向量
- gated  : 可学习门控，自适应地加权融合两个模态
- attn   : 注意力加权融合，学习两个模态的相对重要度

三种方式共享同一个投影层与分类头，只改变融合算子，控制其它变量一致。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionHead(nn.Module):
    def __init__(self, embed_dim, proj_dim, hidden_dims, dropout, num_classes, fusion="concat"):
        super().__init__()
        self.fusion = fusion
        self.text_proj = nn.Linear(embed_dim, proj_dim)
        self.img_proj = nn.Linear(embed_dim, proj_dim)

        if fusion == "gated":
            self.gate = nn.Linear(2 * proj_dim, proj_dim)
        elif fusion == "attn":
            self.attn = nn.Linear(proj_dim, 1)

        if fusion == "concat":
            in_dim = 2 * proj_dim
        else:
            in_dim = proj_dim

        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, text_emb, image_emb):
        t = self.text_proj(text_emb)   # [B, proj]
        i = self.img_proj(image_emb)   # [B, proj]

        if self.fusion == "concat":
            x = torch.cat([t, i], dim=-1)
        elif self.fusion == "gated":
            g = torch.sigmoid(self.gate(torch.cat([t, i], dim=-1)))
            x = g * t + (1 - g) * i
        elif self.fusion == "attn":
            feat = torch.stack([t, i], dim=1)        # [B, 2, proj]
            w = torch.softmax(self.attn(feat), dim=1)  # [B, 2, 1]
            x = (feat * w).sum(dim=1)                # [B, proj]
        else:
            raise ValueError(f"unknown fusion: {self.fusion}")
        return self.classifier(x)


class MultimodalSentimentModel(nn.Module):
    """冻结 CLIP 主干提取文本/图像特征，仅训练融合头。

    modality: both / text / image。为做公平消融，被丢弃的模态特征用零向量替代，
    保持模型结构、参数量完全一致。
    """

    def __init__(self, clip, embed_dim, proj_dim, hidden_dims, dropout,
                 num_classes, fusion="concat", modality="both", tune_backbone=False):
        super().__init__()
        self.clip = clip
        self.modality = modality
        self.tune_backbone = tune_backbone
        self.embed_dim = embed_dim
        self.head = FusionHead(embed_dim, proj_dim, hidden_dims, dropout, num_classes, fusion)

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None):
        # 微调主干时不加 no_grad，让梯度回传到 CLIP；否则冻结主干只训练融合头
        if self.tune_backbone:
            out = self.clip(input_ids=input_ids, attention_mask=attention_mask,
                            pixel_values=pixel_values, return_dict=True)
        else:
            with torch.no_grad():
                out = self.clip(input_ids=input_ids, attention_mask=attention_mask,
                                pixel_values=pixel_values, return_dict=True)
        text_emb = out.text_embeds
        image_emb = out.image_embeds

        # 消融：显式把被丢弃模态的特征置零（结构与参数量不变，保证对比公平）
        if self.modality == "text":
            image_emb = torch.zeros_like(image_emb)
        elif self.modality == "image":
            text_emb = torch.zeros_like(text_emb)

        return self.head(text_emb, image_emb)


class FocalLoss(nn.Module):
    """Focal Loss，缓解类别不平衡。"""

    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        # 注册为 buffer，使 .to(device) 能正确同步到 GPU/MPS
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def build_loss(cfg, class_weights):
    """按配置构造损失函数。class_weights 为 numpy 数组或 None。"""
    w = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
    if cfg.loss == "focal":
        return FocalLoss(alpha=w, gamma=cfg.focal_gamma)
    return nn.CrossEntropyLoss(weight=w)
