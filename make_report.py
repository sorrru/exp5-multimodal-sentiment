"""生成实验报告：读取 output/ 下的训练结果，做坏例分析，填充模板并转成 PDF。

用法：
    python make_report.py --id 学号 --name 姓名 --github https://github.com/<user>/exp5-multimodal-sentiment
"""
import argparse
import json
import os
import subprocess

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from src.config import Config
from src.dataset import MVSADataset, collate_fn, load_pairs
from src.model import MultimodalSentimentModel
from src.preprocess import clean_text
from src.utils import resolve_device, set_seed

HERE = os.path.dirname(os.path.abspath(__file__))


def pct(x):
    return f"{x * 100:.2f}%"


def load_metrics(cfg):
    """读取 5 个配置的验证集指标。"""
    out = {}
    for key in ["concat_both", "gated_both", "attn_both", "concat_text", "concat_image"]:
        with open(os.path.join(cfg.output_dir, key, "metrics.json"), encoding="utf-8") as f:
            out[key] = json.load(f)["metrics"]
    return out


def make_bar_chart(m, save_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # 使用系统可用的中文字体，避免中文标签显示为方框
    available = {x.name for x in font_manager.fontManager.ttflist}
    for f in ["Hiragino Sans GB", "PingFang SC", "STHeiti", "Arial Unicode MS"]:
        if f in available:
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False
    order = ["concat_both", "gated_both", "attn_both", "concat_text", "concat_image"]
    names = ["concat\n(双模态)", "gated\n(双模态)", "attn\n(双模态)", "仅文本", "仅图像"]
    acc = [m[k]["accuracy"] * 100 for k in order]
    f1 = [m[k]["macro_f1"] * 100 for k in order]
    x = np.arange(len(order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(x - w / 2, acc, w, label="Accuracy", color="#5B8FF9")
    ax.bar(x + w / 2, f1, w, label="Macro-F1", color="#F6903D")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("%"); ax.set_ylim(0, 100)
    ax.set_title("不同融合方式与消融实验对比")
    for i, v in enumerate(acc):
        ax.text(i - w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    for i, v in enumerate(f1):
        ax.text(i + w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def bad_case_analysis(cfg, device):
    """加载 concat_both 模型，在验证集上找出误分类样本。"""
    set_seed(cfg.seed)
    tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_model)
    img_processor = CLIPImageProcessor.from_pretrained(cfg.clip_model)
    clip = CLIPModel.from_pretrained(cfg.clip_model).to(device)
    clip.eval()
    for p in clip.parameters():
        p.requires_grad = False
    model = MultimodalSentimentModel(
        clip, cfg.embed_dim, cfg.proj_dim, cfg.hidden_dims, cfg.dropout,
        num_classes=len(cfg.label2id), fusion="concat", modality="both",
    ).to(device)
    head_path = os.path.join(cfg.output_dir, "concat_both", "head.pt")
    model.head.load_state_dict(torch.load(head_path, map_location=device))
    model.eval()

    pairs = load_pairs(cfg.train_file)
    y_all = [cfg.label2id[t] for _, t in pairs]
    _, val_idx = train_test_split(np.arange(len(pairs)), test_size=cfg.val_ratio,
                                  random_state=cfg.seed, stratify=y_all)
    val_pairs = [pairs[i] for i in val_idx]
    val_ds = MVSADataset(val_pairs, cfg.data_dir, cfg.label2id, img_processor, tokenizer,
                         max_text_len=cfg.max_text_len, img_transform=None)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=cfg.num_workers)

    errors = []
    with torch.no_grad():
        for batch in val_loader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                           batch["pixel_values"].to(device))
            preds = logits.argmax(-1).cpu().tolist()
            for guid, t, p in zip(batch["guid"], batch["label"].tolist(), preds):
                if t != p:
                    errors.append((guid, t, p))
    # 优先取 neutral 相关的错误，再补其它
    errors.sort(key=lambda e: (e[1] != 1 and e[2] != 1))
    return errors, val_pairs


def render_bad_cases(errors, data_dir, id2label, max_n=4):
    lines = []
    for guid, t, p in errors[:max_n]:
        with open(os.path.join(data_dir, f"{guid}.txt"), encoding="utf-8", errors="replace") as f:
            text = clean_text(f.read()).strip()
        if len(text) > 80:
            text = text[:80] + "…"
        lines.append(f"- 文本「{text}」→ 真实 {id2label[t]}，预测 {id2label[p]}")
    return "\n".join(lines) if lines else "- （无明显误分类）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="学号")
    ap.add_argument("--name", required=True, help="姓名")
    ap.add_argument("--github", required=True, help="GitHub 仓库地址")
    args = ap.parse_args()

    cfg = Config()
    device = resolve_device(cfg.device)
    m = load_metrics(cfg)

    # 数值
    c = m["concat_both"]
    c_acc, c_f1, c_wf1 = c["accuracy"], c["macro_f1"], c["weighted_f1"]
    neu_f1 = c["per_class"]["neutral"]["f1"]
    text_f1 = m["concat_text"]["macro_f1"]
    image_f1 = m["concat_image"]["macro_f1"]

    # 图表
    report_dir = os.path.join(HERE, "report")
    os.makedirs(report_dir, exist_ok=True)
    bar_path = os.path.join(HERE, "output", "report_bar_chart.png")
    make_bar_chart(m, bar_path)

    # 坏例
    errors, _ = bad_case_analysis(cfg, device)
    bad_text = render_bad_cases(errors, cfg.data_dir, cfg.id2label)

    # 表格
    main_table = "| 类别 | Precision | Recall | F1 |\n|---|---|---|---|\n"
    for cls in ["negative", "neutral", "positive"]:
        r = c["per_class"][cls]
        main_table += f"| {cls} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |\n"
    main_table += f"| **整体** | — | — | 准确率 {c_acc:.4f} / 宏F1 {c_f1:.4f} / 加权F1 {c_wf1:.4f} |\n"

    fusion_table = "| 融合方式 | 准确率 | 宏 F1 | 加权 F1 |\n|---|---|---|---|\n"
    for k in ["concat", "gated", "attn"]:
        r = m[f"{k}_both"]
        fusion_table += f"| {k} | {pct(r['accuracy'])} | {pct(r['macro_f1'])} | {pct(r['weighted_f1'])} |\n"

    ablation_table = "| 输入模态 | 准确率 | 宏 F1 | 加权 F1 |\n|---|---|---|---|\n"
    for k, name in [("concat_both", "文本+图像"), ("concat_text", "仅文本"), ("concat_image", "仅图像")]:
        r = m[k]
        ablation_table += f"| {name} | {pct(r['accuracy'])} | {pct(r['macro_f1'])} | {pct(r['weighted_f1'])} |\n"

    # 填充模板
    tpl_path = os.path.join(report_dir, "report_template.md")
    with open(tpl_path, encoding="utf-8") as f:
        tpl = f.read()
    repl = {
        "{{STUDENT_ID}}": args.id, "{{NAME}}": args.name, "{{GITHUB_URL}}": args.github,
        "{{CONCAT_ACC}}": pct(c_acc), "{{CONCAT_MACRO_F1}}": pct(c_f1), "{{CONCAT_WEIGHTED_F1}}": pct(c_wf1),
        "{{MAIN_METRICS_TABLE}}": main_table, "{{FUSION_TABLE}}": fusion_table,
        "{{ABLATION_TABLE}}": ablation_table,
        "{{TEXT_MACRO_F1}}": pct(text_f1), "{{IMAGE_MACRO_F1}}": pct(image_f1),
        "{{NEU_F1}}": pct(neu_f1), "{{BAD_CASES}}": bad_text,
        "{{CONCAT_CURVE}}": os.path.join(HERE, "output", "concat_both", "training_curve.png"),
        "{{CONCAT_CM}}": os.path.join(HERE, "output", "concat_both", "confusion_matrix.png"),
        "{{BAR_CHART}}": bar_path,
    }
    for k, v in repl.items():
        assert k in tpl, f"模板缺少占位符 {k}"
        tpl = tpl.replace(k, v)

    md_path = os.path.join(report_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(tpl)

    # pandoc + typst 转 PDF
    pdf_path = os.path.join(report_dir, f"{args.id}-{args.name}-实验五报告.pdf")
    subprocess.run([
        "pandoc", md_path, "-o", pdf_path,
        "--pdf-engine=typst", "--resource-path", HERE,
    ], check=True)
    print(f"[done] 报告已生成 -> {pdf_path}")


if __name__ == "__main__":
    main()
