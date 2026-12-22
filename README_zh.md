# ECR-RAG

[English](README.md) | 简体中文

ECR-RAG 是一种实体条件多模态检索增强生成框架，旨在提升检索证据与问题目标实体之间的对齐程度。该框架由两个阶段组成：

1. **实体条件证据构建（Entity-Conditioned Evidence Construction，ECE）**：从问题中提取目标实体、属性和关系，定位候选区域，并将实体局部证据与全局场景上下文进行融合。
2. **一致性感知支持性重排序（Consistency-Aware Support Reranking，CSR）**：根据检索相关性、实体一致性、上下文一致性、模态可靠性以及两类结构化错配惩罚，对候选证据进行重排序。

```text
图像 + 问题
     |
     v
问题条件实体锚定
     |
     v
局部-全局证据融合
     |
     v
一致性感知支持性重排序
     |
     v
Top-K 证据 -> 多模态大语言模型
```

## 快速开始

```bash
python demo.py
python -m unittest discover -s tests -v
```

真实推理需要安装模型依赖并下载 VISTA、Grounding DINO 和 MM-RAIT 权重。

## 数据集

我们的实验使用 **M2RAG** 基准。该基准包含图像描述、多模态问答、事实核验和图像重排序四类任务。

- 官方代码：[NEUIR/M2RAG](https://github.com/NEUIR/M2RAG)
- 数据集：[whalezzz/M2RAG](https://huggingface.co/datasets/whalezzz/M2RAG)
- 论文：[Benchmarking Retrieval-Augmented Generation in Multi-Modal Contexts](https://arxiv.org/abs/2502.17297)

请按照 M2RAG 官方仓库中的说明准备数据。预期的数据目录结构如下：

```text
data/m2rag/
|-- fact_verify/
|-- image_cap/
|-- image_rerank/
|-- mmqa/
|-- imgs.lineidx.new
`-- imgs.tsv
```

## 模型与外部资源

完整实验流程依赖以下公开资源。本仓库不包含相关模型权重，请从原始提供方下载。

### Grounding DINO

Grounding DINO 用于开放词表条件下的问题相关实体定位。

- 代码与安装说明：[IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- Swin-T 权重：[groundingdino_swint_ogc.pth](https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth)

### Visualized-BGE / VISTA

Visualized-BGE 用于将多模态查询与候选证据编码到统一的检索空间中。

- 代码：[FlagOpen/FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding/tree/master/research/visual_bge)
- 模型权重：[BAAI/bge-visualized](https://huggingface.co/BAAI/bge-visualized)
- 论文：[VISTA: Visualized Text Embedding for Universal Multi-Modal Retrieval](https://arxiv.org/abs/2406.04292)

### 多模态大语言模型

完成证据选择后，可将最终证据输入多模态大语言模型，用于答案生成或事实核验。

- MM-RAIT-Qwen2.5-VL 权重：[whalezzz/MM-RAIT-Qwen2.5-VL](https://huggingface.co/whalezzz/MM-RAIT-Qwen2.5-VL)

下载或重新分发任何数据集和模型之前，请先阅读并遵守相应项目的许可证与使用条款。

## 论文方法实现与批量推理

代码按论文中的两个算法实现：ECE 包含规则式 QEA、最多两个 Grounding DINO 区域、VISTA 局部/全局编码、题型门控融合和 Top-$M$ 候选构建；CSR 包含逐查询 min-max 归一化（常数范围置零）、检索分数与零起始 rank prior、实体/上下文一致性分数、图像场景与实体成对相似度、结构化错配惩罚及 Top-$K$ 选择。对应参数见 `configs/mmqa.json` 和 `configs/fact_verify.json`，提示词见 `prompts/`。

真实模型批量推理使用 JSONL：查询行包含 `id`、`question`（或 `claim`）、可选 `image` 和 `task`；证据行包含 `id`、至少一个文本字段（`text`、`caption`、`title`、`label` 或 `ocr_text`），并可带 `image`、`entity`、`context` 和 `modality`。相对图片路径以 JSONL 文件所在目录为基准。

```bash
python -m pip install -r requirements-models.txt
python run_batch.py --queries queries.jsonl --corpus evidence.jsonl \
  --config configs/mmqa.json --backend real --limit 1 \
  --v6_root /root/autodl-tmp/M2RAG \
  --vista_weight /root/autodl-tmp/M2RAG/pretrained_model/Visualized_base_en_v1.5.pth \
  --bge_model /root/autodl-tmp/M2RAG/pretrained_model/bge-base-en-v1.5 \
  --grounding_model /root/autodl-tmp/models/grounding-dino-tiny \
  --mm_rait /root/autodl-tmp/MM-RAIT-Qwen2.5-VL --output predictions.jsonl
```

 `--config` 换成 `configs/fact_verify.json` 可运行事实核验。
 
 M2RAG 专用数据预处理和官方指标评测仍需使用基准仓库提供的脚本。

## 全量基准推理

配置好数据集、预训练权重和脚本中的路径后，运行：

```bash
bash scripts/run_full_mmqa.sh
bash scripts/run_full_fact_verify.sh
```

MMQA 和 Fact Verification 均使用官方划分。脚本会生成预测并调用 M2RAG 官方评测程序；输出目录已存在时会停止以避免覆盖结果。

## 引用

ECR-RAG 论文及其引用信息将在论文公开后补充。使用 M2RAG 基准时，请引用其原始论文：

```bibtex
@misc{liu2025benchmarkingretrievalaugmentedgenerationmultimodal,
  title         = {Benchmarking Retrieval-Augmented Generation in Multi-Modal Contexts},
  author        = {Zhenghao Liu and Xingsheng Zhu and Tianshuo Zhou and
                   Xinyi Zhang and Xiaoyuan Yi and Yukun Yan and Yu Gu and
                   Ge Yu and Maosong Sun},
  year          = {2025},
  eprint        = {2502.17297},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2502.17297}
}
```

## 致谢

本项目基于 M2RAG 基准、Grounding DINO、Visualized-BGE 以及开源多模态大语言模型构建。感谢相关工作作者公开代码、数据集和模型权重。

