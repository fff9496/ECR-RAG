#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/root/autodl-tmp/M2RAG/ecr_rag_open_source
M2RAG_ROOT=/root/autodl-tmp/M2RAG
DATA_ROOT="$M2RAG_ROOT/data"
OUT_DIR="$M2RAG_ROOT/output/ecr_rag_open_source_mmqa"
QUERY_FILE="$OUT_DIR/queries_full_corpus.jsonl"
OUTPUT_FILE="$OUT_DIR/predictions_full_corpus.jsonl"
EVAL_FILE="$OUT_DIR/predictions_full_corpus_eval_format.jsonl"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate qwen
cd "$PROJECT_ROOT"

if [[ -e "$QUERY_FILE" || -e "$OUTPUT_FILE" || -e "$EVAL_FILE" ]]; then
  echo "Output already exists; choose a new OUT_DIR or move prior results." >&2
  exit 2
fi

python scripts/build_full_corpus_candidates.py \
  --task mmqa \
  --dataset "$DATA_ROOT/mmqa/test_data.jsonl" \
  --data-root "$DATA_ROOT" \
  --text-corpus "$DATA_ROOT/mmqa/cand_text_docs.jsonl" \
  --text-embeddings "$M2RAG_ROOT/output/official_mmqa_subset/embed/mmqa/webqa_cands_text_docs_embedding.pkl" \
  --image-embeddings "$M2RAG_ROOT/output/official_mmqa_subset/embed/mmqa/webqa_cands_images_caps_embedding.pkl" \
  --image-metadata "$DATA_ROOT/mmqa/all_imgs.json" \
  --image-lineidx "$DATA_ROOT/m2rag_mmqa_subset/imgs.lineidx.new" \
  --image-tsv "$DATA_ROOT/m2rag_mmqa_subset/imgs.tsv" \
  --config configs/mmqa.json \
  --v6-root "$M2RAG_ROOT" \
  --vista-weight "$M2RAG_ROOT/pretrained_model/Visualized_base_en_v1.5.pth" \
  --bge-model "$M2RAG_ROOT/pretrained_model/bge-base-en-v1.5" \
  --grounding-model /root/autodl-tmp/models/grounding-dino-tiny \
  --output "$QUERY_FILE"

if [[ -e "$OUTPUT_FILE" ]]; then
  echo "Refusing to overwrite existing output: $OUTPUT_FILE" >&2
  exit 2
fi

python run_batch.py \
  --queries "$QUERY_FILE" \
  --config configs/mmqa.json \
  --backend real \
  --v6_root "$M2RAG_ROOT" \
  --vista_weight "$M2RAG_ROOT/pretrained_model/Visualized_base_en_v1.5.pth" \
  --bge_model "$M2RAG_ROOT/pretrained_model/bge-base-en-v1.5" \
  --grounding_model /root/autodl-tmp/models/grounding-dino-tiny \
  --mm_rait /root/autodl-tmp/MM-RAIT-Qwen2.5-VL \
  --device cuda \
  --max_new_tokens 64 \
  --output "$OUTPUT_FILE"

python - "$OUTPUT_FILE" "$EVAL_FILE" <<'PY'
import json, sys
src, dst = sys.argv[1:]
with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
    for line in fi:
        row = json.loads(line)
        fo.write(json.dumps({"id": row["id"], "text": row["answer"]}, ensure_ascii=False) + "\n")
print(dst)
PY

python "$M2RAG_ROOT/src/evaluation/generation.py" \
  --reference_file "$DATA_ROOT/mmqa/test_data.jsonl" \
  --candidate_file "$EVAL_FILE"
