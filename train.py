"""训练入口：训练多模态融合模型，并在验证集上评估。

用法示例：
    python train.py                          # 默认：concat 融合，双模态
    python train.py --fusion gated           # 门控融合
    python train.py --modality text          # 消融：仅文本
    python train.py --modality image         # 消融：仅图像
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from src.config import Config
from src.dataset import MVSADataset, collate_fn, load_pairs
from src.model import MultimodalSentimentModel, build_loss
from src.preprocess import build_transforms
from src.utils import (compute_metrics, format_metrics, plot_confusion_matrix,
                       plot_training, resolve_device, set_seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fusion", type=str, default=None, choices=["concat", "gated", "attn"])
    p.add_argument("--modality", type=str, default=None, choices=["both", "text", "image"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--loss", type=str, default=None, choices=["ce", "focal"])
    p.add_argument("--no_image_aug", action="store_true")
    p.add_argument("--tune_backbone", action="store_true")
    p.add_argument("--backbone_lr", type=float, default=None)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, y_true, y_pred = 0.0, [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        pixel = batch["pixel_values"].to(device)
        label = batch["label"].to(device)
        logits = model(input_ids, mask, pixel)
        total_loss += criterion(logits, label).item() * label.size(0)
        y_true.extend(label.cpu().tolist())
        y_pred.extend(logits.argmax(-1).cpu().tolist())
    return total_loss / len(loader.dataset), y_true, y_pred


def main():
    args = parse_args()
    cfg = Config()
    for k, v in [("fusion", args.fusion), ("modality", args.modality), ("epochs", args.epochs),
                 ("batch_size", args.batch_size), ("lr", args.lr), ("loss", args.loss),
                 ("backbone_lr", args.backbone_lr)]:
        if v is not None:
            setattr(cfg, k, v)
    if args.tune_backbone:
        cfg.tune_backbone = True
    if args.no_image_aug:
        cfg.image_aug = False
    if args.device is not None:
        cfg.device = args.device

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    print(f"[device] {device}  [fusion] {cfg.fusion}  [modality] {cfg.modality}  "
          f"[loss] {cfg.loss}  [tune_backbone] {cfg.tune_backbone}")

    # 幂等保护：已完成的配置直接跳过（支持断点续跑）
    suffix = ""
    if cfg.loss != "ce":
        suffix += f"_{cfg.loss}"
    if cfg.tune_backbone:
        suffix += "_tune"
    run_dir = os.path.join(cfg.output_dir, f"{cfg.fusion}_{cfg.modality}{suffix}")
    if os.path.exists(os.path.join(run_dir, "metrics.json")):
        print(f"[skip] {run_dir}/metrics.json 已存在，跳过训练")
        return

    # ---------- 加载 CLIP 主干 ----------
    tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_model)
    img_processor = CLIPImageProcessor.from_pretrained(cfg.clip_model)
    clip = CLIPModel.from_pretrained(cfg.clip_model).to(device)
    if not cfg.tune_backbone:
        clip.eval()
        for p in clip.parameters():
            p.requires_grad = False

    # ---------- 划分训练/验证集（分层抽样） ----------
    pairs = load_pairs(cfg.train_file)
    guids = [g for g, _ in pairs]
    tags = [t for _, t in pairs]
    y_all = [cfg.label2id[t] for t in tags]
    train_idx, val_idx = train_test_split(
        np.arange(len(pairs)), test_size=cfg.val_ratio,
        random_state=cfg.seed, stratify=y_all,
    )
    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]
    print(f"[data] train={len(train_pairs)}  val={len(val_pairs)}")

    # 类别权重（缓解不平衡）
    counts = np.bincount([cfg.label2id[t] for _, t in train_pairs], minlength=len(cfg.label2id))
    class_weights = None
    if cfg.use_weighted_loss:
        class_weights = len(train_pairs) / (len(cfg.label2id) * counts)
        class_weights = class_weights / class_weights.sum() * len(cfg.label2id)

    train_ds = MVSADataset(
        train_pairs, cfg.data_dir, cfg.label2id, img_processor, tokenizer,
        max_text_len=cfg.max_text_len,
        img_transform=build_transforms(train=True) if cfg.image_aug else None,
    )
    val_ds = MVSADataset(
        val_pairs, cfg.data_dir, cfg.label2id, img_processor, tokenizer,
        max_text_len=cfg.max_text_len, img_transform=None,
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=cfg.num_workers)

    # ---------- 模型与优化器 ----------
    model = MultimodalSentimentModel(
        clip, cfg.embed_dim, cfg.proj_dim, cfg.hidden_dims, cfg.dropout,
        num_classes=len(cfg.label2id), fusion=cfg.fusion, modality=cfg.modality,
        tune_backbone=cfg.tune_backbone,
    ).to(device)
    criterion = build_loss(cfg, class_weights).to(device)
    if cfg.tune_backbone:
        optimizer = torch.optim.AdamW([
            {"params": model.head.parameters(), "lr": cfg.lr},
            {"params": model.clip.parameters(), "lr": cfg.backbone_lr},
        ], weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = len(train_loader) * cfg.epochs
    warmup = int(total_steps * cfg.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=max(1, warmup),
    )

    # ---------- 训练循环 ----------
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_epoch, patience_left = -1.0, -1, cfg.patience

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            pixel = batch["pixel_values"].to(device)
            label = batch["label"].to(device)
            logits = model(input_ids, mask, pixel)
            loss = criterion(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * label.size(0)
        train_loss = running / len(train_ds)

        val_loss, y_true, y_pred = evaluate(model, val_loader, device, criterion)
        m = compute_metrics(y_true, y_pred, cfg.id2label)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(m["accuracy"])
        history["val_macro_f1"].append(m["macro_f1"])
        print(f"[epoch {epoch:02d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f}")

        if m["macro_f1"] > best_f1:
            best_f1, best_epoch = m["macro_f1"], epoch
            patience_left = cfg.patience
            best_metrics = m
            if cfg.tune_backbone:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                best_state = {k: v.cpu().clone() for k, v in model.head.state_dict().items()}
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[early stop] no improvement for {cfg.patience} epochs")
                break

    # ---------- 保存结果 ----------
    os.makedirs(run_dir, exist_ok=True)
    ckpt_name = "full.pt" if cfg.tune_backbone else "head.pt"
    torch.save(best_state, os.path.join(run_dir, ckpt_name))
    meta = {
        "fusion": cfg.fusion, "modality": cfg.modality, "clip_model": cfg.clip_model,
        "embed_dim": cfg.embed_dim, "proj_dim": cfg.proj_dim, "hidden_dims": list(cfg.hidden_dims),
        "dropout": cfg.dropout, "seed": cfg.seed, "best_epoch": best_epoch,
        "loss": cfg.loss, "tune_backbone": cfg.tune_backbone, "backbone_lr": cfg.backbone_lr,
        "num_classes": len(cfg.label2id), "class_weights": class_weights.tolist() if class_weights is not None else None,
        "metrics": best_metrics,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    plot_training(history, os.path.join(run_dir, "training_curve.png"))
    plot_confusion_matrix(np.array(best_metrics["confusion_matrix"]), best_metrics["labels"],
                          os.path.join(run_dir, "confusion_matrix.png"))

    print(f"\n===== 最佳验证结果 (epoch {best_epoch}) =====")
    print(format_metrics(best_metrics))
    print(f"已保存到 {run_dir}/")


if __name__ == "__main__":
    main()
