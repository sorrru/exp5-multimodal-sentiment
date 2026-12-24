"""数据预处理：文本清洗 + 图片增强。"""
import re

from torchvision import transforms

# 社交媒体文本中的噪声模式
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_RT_RE = re.compile(r"\brt\b", flags=re.IGNORECASE)
_HASHTAG_RE = re.compile(r"#(\w+)")
_HTML_ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'"}


def clean_text(text: str) -> str:
    """清洗社交媒体文本。

    - 解码 HTML 实体
    - 去除 URL、@提及、RT 标记（保留 hashtag 关键词本身）
    - 保留 emoji 与标点（emoji 携带情感信号）
    - 合并空白
    """
    if not text:
        return ""
    for k, v in _HTML_ENTITIES.items():
        text = text.replace(k, v)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _RT_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_transforms(train: bool = True, size: int = 224):
    """图片增强（仅训练时）。CLIPImageProcessor 会完成 resize/center-crop/normalize。

    验证/测试时返回 None，走 CLIP 的标准预处理。
    """
    if not train:
        return None
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.75, 1.333)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    ])
