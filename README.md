# ECR-RAG

[简体中文](README_zh.md) | English

ECR-RAG is an entity-conditioned multimodal retrieval-augmented generation framework designed to improve alignment between retrieved evidence and the target entity in a question. It has two stages:

1. **Entity-Conditioned Evidence Construction (ECE):** extracts entity, attribute, and relation constraints, grounds candidate regions, and fuses local entity evidence with global scene context.
2. **Consistency-Aware Support Reranking (CSR):** reranks candidate evidence using retrieval relevance, entity consistency, context consistency, modality reliability, and two structured-mismatch penalties.

```text
Image + question
       |
       v
Question-conditioned entity anchoring
       |
       v
Local-global evidence fusion
       |
       v
Consistency-aware support reranking
       |
       v
Top-K evidence -> multimodal large language model
```

## Quick start

```bash
python demo.py
python -m unittest discover -s tests -v
```

Real inference requires the model dependencies and VISTA, Grounding DINO, and MM-RAIT weights.

## Dataset

Our experiments use the **M2RAG** benchmark, which contains image captioning, multimodal question answering, fact verification, and image reranking tasks.

- Official code: [NEUIR/M2RAG](https://github.com/NEUIR/M2RAG)
- Dataset: [whalezzz/M2RAG](https://huggingface.co/datasets/whalezzz/M2RAG)
- Paper: [Benchmarking Retrieval-Augmented Generation in Multi-Modal Contexts](https://arxiv.org/abs/2502.17297)

Prepare the data according to the instructions in the official M2RAG repository. The expected layout includes:

```text
data/m2rag/
|-- fact_verify/
|-- image_cap/
|-- image_rerank/
|-- mmqa/
|-- imgs.lineidx.new
`-- imgs.tsv
```

## Models and external resources

The complete pipeline depends on the following public resources. Model weights are not included in this repository; download them from their original providers.

### Grounding DINO

Grounding DINO performs open-vocabulary question-conditioned entity grounding.

- Code and installation: [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- Swin-T checkpoint: [groundingdino_swint_ogc.pth](https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth)

### Visualized-BGE / VISTA

Visualized-BGE maps multimodal queries and candidate evidence into a shared retrieval space.

- Code: [FlagOpen/FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding/tree/master/research/visual_bge)
- Weights: [BAAI/bge-visualized](https://huggingface.co/BAAI/bge-visualized)
- Paper: [VISTA: Visualized Text Embedding for Universal Multi-Modal Retrieval](https://arxiv.org/abs/2406.04292)

### Multimodal language model

After evidence selection, the final evidence is passed to a multimodal large language model for answer generation or fact verification.

- MM-RAIT-Qwen2.5-VL: [Hugging Face model](https://huggingface.co/whalezzz/MM-RAIT-Qwen2.5-VL)

Read and follow the licenses and usage terms of each dataset and model before downloading or redistributing them.

## Paper implementation and batch inference

The code follows the two algorithms in the paper. ECE includes rule-based QEA, up to two Grounding DINO regions, VISTA local/global encoding, question-type gating, and Top-$M$ candidate construction. CSR includes query-wise min-max normalization (constant ranges are set to zero), retrieval scores and zero-based rank priors, entity/context consistency scores, image-scene and pairwise-entity similarities, structured-mismatch penalties, and Top-$K$ selection. The corresponding parameters are in `configs/mmqa.json` and `configs/fact_verify.json`; prompts are in `prompts/`.

Real-model batch inference uses JSONL. A query line contains `id`, `question` (or `claim`), optional `image`, and `task`; an evidence line contains `id` and at least one text field (`text`, `caption`, `title`, `label`, or `ocr_text`), and may also contain `image`, `entity`, `context`, and `modality`. Relative image paths are resolved from the JSONL file directory.

```bash
python -m pip install -r requirements-models.txt
python run_batch.py --queries queries.jsonl --corpus evidence.jsonl \
  --config configs/mmqa.json --backend real --limit 1 \
  --v6_root /path/to/M2RAG \
  --vista_weight /path/to/Visualized_base_en_v1.5.pth \
  --bge_model /path/to/bge-base-en-v1.5 \
  --grounding_model /path/to/grounding-dino-tiny \
  --mm_rait /path/to/MM-RAIT-Qwen2.5-VL --output predictions.jsonl
```

Use `configs/fact_verify.json` for fact verification. M2RAG-specific preprocessing and official metric evaluation should be performed with the scripts from the benchmark repository.

## Full benchmark inference

After configuring the datasets, pretrained weights, and paths in the scripts, run:

```bash
bash scripts/run_full_mmqa.sh
bash scripts/run_full_fact_verify.sh
```

Both MMQA and Fact Verification use the official data splits. The script generates predictions and invokes the official M2RAG evaluation program; it will halt if the output directory already exists to prevent overwriting results.

## Citation

Please cite the ECR-RAG paper and the original works for the models and tools used. When using M2RAG, cite its original paper:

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

## Acknowledgements

This project builds on the M2RAG benchmark, Grounding DINO, Visualized-BGE, and open-source multimodal language models. We thank the authors for releasing their code, datasets, and model weights.
