"""测试集预测：用训练好的融合头对 test_without_label.txt 打标签。

输出 output/test_with_label.txt（直接把 null 换成预测标签）。
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from src.config import Config
from src.dataset import MVSADataset, collate_fn, load_pairs
from src.model import MultimodalSentimentModel
from src.utils import resolve_device, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fusion", type=str, default="concat", choices=["concat", "gated", "attn"])
    p.add_argument("--modality", type=str, default="both", choices=["both", "text", "image"])
    p.add_argument("--run_dir", type=str, default=None)
    p.add_argument("--tune_backbone", action="store_true")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config()
    cfg.fusion, cfg.modality = args.fusion, args.modality
    cfg.tune_backbone = args.tune_backbone
    run_dir = args.run_dir or os.path.join(cfg.output_dir, f"{cfg.fusion}_{cfg.modality}")
    ckpt_path = os.path.join(run_dir, "full.pt" if cfg.tune_backbone else "head.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"未找到权重 {ckpt_path}，请先运行 train.py")

    set_seed(cfg.seed)
    device = resolve_device(args.device or cfg.device)
    print(f"[device] {device}  [fusion] {cfg.fusion}  [modality] {cfg.modality}  "
          f"[tune_backbone] {cfg.tune_backbone}")

    tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_model)
    img_processor = CLIPImageProcessor.from_pretrained(cfg.clip_model)
    clip = CLIPModel.from_pretrained(cfg.clip_model).to(device)
    if not cfg.tune_backbone:
        clip.eval()
        for p in clip.parameters():
            p.requires_grad = False

    model = MultimodalSentimentModel(
        clip, cfg.embed_dim, cfg.proj_dim, cfg.hidden_dims, cfg.dropout,
        num_classes=len(cfg.label2id), fusion=cfg.fusion, modality=cfg.modality,
        tune_backbone=cfg.tune_backbone,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if cfg.tune_backbone:
        model.load_state_dict(state)
    else:
        model.head.load_state_dict(state)
    model.eval()

    test_pairs = load_pairs(cfg.test_file)
    test_ds = MVSADataset(
        test_pairs, cfg.data_dir, cfg.label2id, img_processor, tokenizer,
        max_text_len=cfg.max_text_len, img_transform=None, return_label=False,
    )
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=cfg.num_workers)

    guids, preds = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            pixel = batch["pixel_values"].to(device)
            logits = model(input_ids, mask, pixel)
            preds.extend(logits.argmax(-1).cpu().tolist())
            guids.extend(batch["guid"])

    # 保持与 test_without_label.txt 相同顺序（数据集按 pairs 顺序遍历，DataLoader 不打乱）
    out_path = os.path.join(cfg.output_dir, "test_with_label.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("guid,tag\n")
        for g, p in zip(guids, preds):
            f.write(f"{g},{cfg.id2label[p]}\n")
    print(f"[done] 测试集预测完成，共 {len(guids)} 条 -> {out_path}")


if __name__ == "__main__":
    main()
