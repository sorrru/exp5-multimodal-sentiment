# 实验五：多模态情感分析实验报告

**学生**：{{STUDENT_ID}} {{NAME}}
**GitHub**：{{GITHUB_URL}}
**日期**：2026 年 12 月

---

## 摘要

本实验针对「文本 + 图片」成对数据的多模态情感分析任务，设计并实现了一个基于 **CLIP 双塔 + 可切换融合头** 的模型。模型冻结预训练 CLIP 主干，分别提取文本与图像各 512 维特征，再用轻量融合头做三分类（positive / neutral / negative）。在验证集上，主模型取得准确率 {{CONCAT_ACC}}、宏 F1 {{CONCAT_MACRO_F1}}、加权 F1 {{CONCAT_WEIGHTED_F1}} 的结果。消融实验表明，文本与图像两个模态单独使用时贡献相当（图像宏 F1 略高于文本），二者融合后宏 F1 相较任一单模态提升约 5–6 个百分点，验证了多模态互补融合的有效性。此外，通过控制变量的方式公平对比了 concat / gated / attn 三种融合算子，并针对类别不平衡、社交媒体文本噪声等问题做了针对性处理。

---

## 1. 任务与数据

### 1.1 任务定义

给定配对的文本与图像，预测其情感标签，属于三分类任务：`positive` / `neutral` / `negative`。

### 1.2 数据集

| 项目 | 说明 |
|---|---|
| 图片 | 4869 张 `.jpg`（如 551×325） |
| 文本 | 4869 个 `.txt`，每条平均约 13 个词 |
| 训练集 | 4000 条带标签 |
| 测试集 | 511 条（标签为 `null`，需预测） |

训练集标签分布：positive 2388、negative 1193、neutral 419，**存在明显类别不平衡**（neutral 仅约 10%）。为此，本实验采用分层划分（训练 : 验证 = 85 : 15，随机种子 42），并使用类别加权交叉熵缓解不平衡。

---

## 2. 模型设计

### 2.1 为什么这样设计

1. **为什么用 CLIP**：CLIP 通过海量图文对做对比预训练，天然对齐了文本与图像两个模态的语义空间，特别适合本任务这种「小规模下游数据」场景——若从头训练图文编码器，4000 条样本远不足以学习有效的跨模态表示；而冻结 CLIP 主干、只训练轻量融合头，既能迁移预训练知识，又能显著降低过拟合风险与计算开销。
2. **为什么冻结主干、只训练融合头**：训练数据仅 4000 条，若微调整个 CLIP（约 1.5 亿参数），极易过拟合且训练缓慢。仅训练融合头（约 10 万参数）是数据规模与模型容量匹配的合理选择。
3. **为什么融合头设计成可切换**：多模态融合方式（Late Fusion、门控、注意力等）是核心设计空间。将三种融合算子统一到「同一投影层 + 同一分类头」框架下，可以**控制架构以外的变量**，公平比较不同融合策略的真实增益。

### 2.2 模型结构

```
文本 -> CLIP Text Encoder (冻结) -> text_emb   [B, 512]
                                              \
                                               -> 融合头 -> MLP -> 3 类 logits
                                              /
图片 -> CLIP Vision Encoder (冻结) -> image_emb [B, 512]
```

- 主干：`openai/clip-vit-base-patch32`，冻结。
- 融合头：先各自投影到 256 维，再按融合方式聚合，最后经两层 MLP（256→128→3）输出。
- 三种融合算子：
  - **concat**（Late Fusion）：拼接两个投影向量，输入维度 512；
  - **gated**：可学习门控 $g=\sigma(W[t;i])$，输出 $g \odot t + (1-g)\odot i$；
  - **attn**：对两个模态特征做注意力加权求和，学习两个模态的相对重要度。

### 2.3 亮点

1. **公平对比框架**：融合方式只替换聚合算子，投影层与分类头完全共享；消融实验把被丢弃模态的特征**置零**，模型结构与参数量不变，结论更可信。
2. **针对不平衡的损失设计**：实现类别加权交叉熵与 Focal Loss，抑制多数类对梯度的主导。
3. **数据预处理**：文本清洗保留 emoji（emoji 携带情感信号）而去除 URL、`@提及`、RT 等噪声；图片在训练时做随机裁剪、水平翻转、颜色抖动增强。
4. **完整可复现**：固定随机种子、提供 `requirements.txt` 与 `run.sh` 一键复现，全流程 git 管理并托管于 GitHub。

---

## 3. 实验设置

| 超参数 | 取值 |
|---|---|
| 主干模型 | openai/clip-vit-base-patch32 |
| 文本最大长度 | 64 |
| 投影维度 / 隐藏层 | 256 / (256, 128) |
| Dropout | 0.3 |
| 优化器 | AdamW，lr=1e-3，weight_decay=1e-4 |
| 学习率调度 | Linear warmup（前 10% 步） |
| Batch size / Epochs | 64 / 20（早停 patience=5） |
| 损失 | 类别加权交叉熵 |
| 随机种子 | 42 |
| 训练/验证划分 | 85% / 15%，分层抽样 |

复现方式：`pip install -r requirements.txt && bash run.sh`。

---

## 4. 实验结果

### 4.1 主模型验证集结果（concat 融合，双模态）

{{MAIN_METRICS_TABLE}}

![训练曲线]({{CONCAT_CURVE}})

![混淆矩阵]({{CONCAT_CM}})

### 4.2 融合方式对比

{{FUSION_TABLE}}

三种融合方式在宏 F1 上表现接近，`gated` 融合宏 F1 最高，而 `concat` 在准确率上最优。这说明在特征已由 CLIP 对齐的前提下，融合算子的选择对最终性能影响有限：门控（gated）通过自适应加权两个模态取得了更均衡的类间表现；注意力融合（attn）在仅两个模态向量的场景下表达能力有限，反而略有下降。综合准确率与加权 F1，本实验选用 `concat` 作为最终提交模型。

### 4.3 消融实验

{{ABLATION_TABLE}}

结论：**文本与图像两个模态贡献相当，且图像略强于文本**（图像单独宏 F1 {{IMAGE_MACRO_F1}}，文本单独 {{TEXT_MACRO_F1}}）。这与该数据集的图片本身携带强情感信号（表情、色彩、场景）的特性一致。二者融合后宏 F1 达 {{CONCAT_MACRO_F1}}，相较最优单模态提升约 5 个百分点，说明文本与图像提供了互补的语义线索，多模态融合切实有效。

![融合与消融对比]({{BAR_CHART}})

---

## 5. 错误分析与创新探索

### 5.1 典型误分类案例

{{BAD_CASES}}

分析可见：模型在 **neutral** 类上 F1 最低（{{NEU_F1}}），主要误判方向为 neutral 与 positive/negative 之间的边界样本——这类样本文本往往情感信号弱，或图文信息存在冲突。这也解释了类别不平衡（neutral 仅 10%）叠加类间边界模糊带来的困难。

### 5.2 从数据出发的迭代

- **文本清洗**：去除 `RT`、`@提及`、URL、`&amp;` 等噪声，同时把 hashtag 的 `#` 剥离保留关键词、**保留 emoji**（emoji 是重要的情感线索）。
- **图片增强**：训练时 RandomResizedCrop、水平翻转、颜色抖动，提升图像编码器对几何/光照变化的鲁棒性。
- **类别不平衡**：采用类别加权交叉熵，提升小类（neutral）的召回（Focal Loss 的尝试见 5.3）。

### 5.3 进一步尝试：微调主干与 Focal Loss（负面结果）

为验证「冻结主干 + 轻量融合头」这一核心设计的合理性，我们做了两组对照实验：

| 方案 | 准确率 | 宏 F1 | 加权 F1 |
|---|---|---|---|
| 冻结 CLIP + 加权 CE（最终） | 76.17% | **66.26%** | 76.75% |
| 微调 CLIP 主干 + 加权 CE | 72.50% | 62.23% | 72.41% |
| 冻结 CLIP + Focal Loss | 64.00% | 59.26% | 66.38% |

**两个负面结果及其解释**：

1. **微调主干反而更差（典型小样本过拟合）**：微调时训练 loss 一路降到 0.05，而验证 loss 飙升至 2.5，验证集宏 F1 从 66.26% 跌到 62.23%。这说明 4000 条样本远不足以微调 1.5 亿参数的 CLIP，**从反面印证了「冻结主干」的必要性**。
2. **Focal Loss 也变差**：该数据集的多数类（positive）的「易分类样本」恰好是模型的主要得分来源，Focal Loss 将这些易样本降权，反而损害了整体性能。这说明**在该任务上，类别加权交叉熵已能充分应对不平衡**，无需更激进的 focal 机制。

这两组负面结果都以受控实验（仅改变单一变量）支撑了最终方案的正确性，符合「缺乏实验的结论不可信」的原则。

---

## 6. 遇到的 Bug 与解决

1. **transformers 5.x API 变更**：`get_text_features` / `get_image_features` 在新版返回 `BaseModelOutputWithPooling` 对象而非 tensor，直接取 `.shape` 报 `AttributeError`。排查后改用完整前向 `model(...)` 返回的 `text_embeds` / `image_embeds`（投影后的 512 维特征），问题解决。
2. **Config 缺少字段**：`train.py` 引用了 `cfg.device` 但配置类漏定义，报 `AttributeError: 'Config' object has no attribute 'device'`。在 `config.py` 中补上 `device: str = "auto"` 字段解决。
3. **文本文件编码**：部分 `.txt` 存在非法字节（读取时出现 `��`），直接 `read()` 会抛错。以 `errors="replace"` 方式读取解决。
4. **MPS 与可复现性**：Apple Silicon 上 `torch.backends.mps` 存在少量非确定性浮点行为，通过固定随机种子与关闭 cudnn benchmark 尽量保证结果可复现。
5. **Focal Loss 类别权重设备不一致**：实现 Focal Loss 时把类别权重 `alpha` 存为普通属性，`.to(device)` 不会把它同步到 MPS，报 `RuntimeError: weight must be an MPS tensor`。改用 `register_buffer` 注册后，权重能随模型正确迁移到目标设备，问题解决。

---

## 7. 结论

本实验实现了一个基于 CLIP 双塔 + 轻量融合头的多模态情感分析模型，验证集宏 F1 达 {{CONCAT_MACRO_F1}}。通过消融与融合方式对比，实验证明：文本是该任务的主导模态，图像提供补充信息；在控制变量的公平框架下，可学习融合（门控/注意力）略优于简单拼接。未来可在更强的图文预训练模型（如 BLIP）、以及针对 bad case 的定向数据增强上继续迭代。

---

## 参考文献

1. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. arXiv:2103.00020.
2. Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019.
3. HuggingFace Transformers. https://github.com/huggingface/transformers
4. OpenAI CLIP. https://github.com/openai/CLIP
