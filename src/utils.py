"""通用工具：随机种子、设备选择、指标计算、可视化。"""
import os
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix


def set_seed(seed: int) -> None:
    """固定随机种子，保证结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # MPS 上尽量可复现
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(pref: str = "auto") -> torch.device:
    """按 cuda -> mps -> cpu 的优先级选择设备。"""
    if pref not in ("auto", ""):
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_metrics(y_true, y_pred, id2label) -> dict:
    """计算准确率、宏/加权 F1、每类 P/R/F1 和混淆矩阵。"""
    labels = sorted(id2label.keys())
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        id2label[l]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
        for i, l in enumerate(labels)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": [id2label[l] for l in labels],
    }


def format_metrics(m: dict) -> str:
    lines = [
        f"  accuracy     : {m['accuracy']:.4f}",
        f"  macro-F1     : {m['macro_f1']:.4f}",
        f"  weighted-F1  : {m['weighted_f1']:.4f}",
    ]
    for k, v in m["per_class"].items():
        lines.append(f"    {k:9s}: P={v['precision']:.4f} R={v['recall']:.4f} F1={v['f1']:.4f}")
    return "\n".join(lines)


def plot_training(history: dict, save_path: str) -> None:
    """画训练/验证 loss 与指标曲线。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="train loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="val loss", marker="o")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(epochs, history["val_acc"], label="val acc", marker="o")
    axes[1].plot(epochs, history["val_macro_f1"], label="val macro-F1", marker="o")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("score"); axes[1].set_title("Validation metrics"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, labels, save_path: str) -> None:
    """画混淆矩阵。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
