"""生成报告所需的汇总柱状图（output/report_bar_chart.png）。

对比三种融合方式与两种消融实验的 Accuracy 与 Macro-F1。
用法：python plot_summary.py
"""
import json
import os

import numpy as np

from src.config import Config

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = ["concat_both", "gated_both", "attn_both", "concat_text", "concat_image"]
NAMES = ["concat\n(双模态)", "gated\n(双模态)", "attn\n(双模态)", "仅文本", "仅图像"]


def main():
    cfg = Config()
    m = {}
    for k in CONFIGS:
        with open(os.path.join(cfg.output_dir, k, "metrics.json"), encoding="utf-8") as f:
            m[k] = json.load(f)["metrics"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {x.name for x in font_manager.fontManager.ttflist}
    for f in ["Hiragino Sans GB", "PingFang SC", "STHeiti", "Arial Unicode MS"]:
        if f in available:
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False

    acc = [m[k]["accuracy"] * 100 for k in CONFIGS]
    f1 = [m[k]["macro_f1"] * 100 for k in CONFIGS]
    x = np.arange(len(CONFIGS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(x - w / 2, acc, w, label="Accuracy", color="#5B8FF9")
    ax.bar(x + w / 2, f1, w, label="Macro-F1", color="#F6903D")
    ax.set_xticks(x)
    ax.set_xticklabels(NAMES)
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.set_title("不同融合方式与消融实验对比")
    for i, v in enumerate(acc):
        ax.text(i - w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    for i, v in enumerate(f1):
        ax.text(i + w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(HERE, "output", "report_bar_chart.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[done] 汇总柱状图 -> {out}")


if __name__ == "__main__":
    main()
