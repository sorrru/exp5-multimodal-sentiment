"""数据集加载。每个样本：guid 对应的 .txt（文本）与 .jpg（图片）。"""
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

from .preprocess import clean_text


def load_pairs(path: str):
    """读取 (guid, tag) 列表，跳过表头。"""
    pairs = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("guid"):
                continue
            guid, tag = line.split(",", 1)
            pairs.append((guid, tag))
    return pairs


class MVSADataset(Dataset):
    """多模态情感分析数据集（文本 + 图片）。"""

    def __init__(self, pairs, data_dir, label2id, image_processor, tokenizer,
                 max_text_len=64, img_transform=None, return_label=True):
        self.pairs = pairs
        self.data_dir = data_dir
        self.label2id = label2id
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.img_transform = img_transform
        self.return_label = return_label

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        guid, tag = self.pairs[idx]

        # 文本
        with open(os.path.join(self.data_dir, f"{guid}.txt"), encoding="utf-8", errors="replace") as f:
            text = clean_text(f.read())
        tok = self.tokenizer(
            text, padding="max_length", truncation=True,
            max_length=self.max_text_len, return_tensors="pt",
        )

        # 图片
        img = Image.open(os.path.join(self.data_dir, f"{guid}.jpg")).convert("RGB")
        if self.img_transform is not None:
            img = self.img_transform(img)
        pixel = self.image_processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)

        out = {
            "input_ids": tok["input_ids"].squeeze(0),
            "attention_mask": tok["attention_mask"].squeeze(0),
            "pixel_values": pixel,
            "guid": guid,
        }
        if self.return_label:
            out["label"] = torch.tensor(self.label2id[tag], dtype=torch.long)
        return out


def collate_fn(batch):
    """组装 batch（guid 与 label 可为 None）。"""
    out = {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "guid": [b["guid"] for b in batch],
    }
    if "label" in batch[0]:
        out["label"] = torch.stack([b["label"] for b in batch])
    return out
