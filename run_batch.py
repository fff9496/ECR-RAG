#!/usr/bin/env python3
"""Run a JSONL query set with one initialized ECR-RAG model pipeline."""
import argparse
import json
from pathlib import Path

from ecr_rag import ECRRAGPipeline, PipelineInput
from ecr_rag.backends import SyntheticGrounder, HashingEncoder, ExtractiveGenerator
from run_ecr_rag import build_real_pipeline, image_value, load_config, load_corpus, load_corpus_rows
from demo import synthetic_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True, help="JSONL with id, question/claim, and image")
    ap.add_argument("--corpus", help="Shared evidence JSONL; optional when each query contains its own evidence list")
    ap.add_argument("--config", default="configs/mmqa.json")
    ap.add_argument("--output", default="predictions.jsonl")
    ap.add_argument("--backend", choices=("real", "smoke"), default="real")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--v6_root", default="..")
    ap.add_argument("--vista_weight", default="../pretrained_model/Visualized_base_en_v1.5.pth")
    ap.add_argument("--bge_model", default="../pretrained_model/bge-base-en-v1.5")
    ap.add_argument("--grounding_model", default="/root/autodl-tmp/models/grounding-dino-tiny")
    ap.add_argument("--mm_rait", default="/root/autodl-tmp/MM-RAIT-Qwen2.5-VL")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--no_generate", action="store_true")
    args = ap.parse_args()

    config, default_task = load_config(args.config)
    query_path = Path(args.queries).resolve()
    corpus = synthetic_corpus() if args.backend == "smoke" else (load_corpus(args.corpus, default_task) if args.corpus else [])
    if args.backend == "smoke":
        pipeline = ECRRAGPipeline(config, HashingEncoder(), SyntheticGrounder(), ExtractiveGenerator())
    else:
        pipeline = build_real_pipeline(args, config, default_task, args.no_generate)

    args_out = Path(args.output)
    args_out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with query_path.open(encoding="utf-8") as src, args_out.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            task = row.get("task", default_task)
            if task != default_task:
                raise ValueError(f"query task {task!r} does not match config task {default_task!r}")
            question = str(row.get("question", row.get("query", row.get("claim", ""))))
            if not question:
                raise ValueError(f"query row {row.get('id', count)!r} has no question/query/claim")
            request = PipelineInput(question, image_value(row.get("image", row.get("image_path")), query_path.parent), task)
            query_corpus = load_corpus_rows(row["evidence"], task, query_path.parent) if row.get("evidence") else corpus
            if not query_corpus:
                raise ValueError("provide --corpus or an evidence list in every query row")
            result = pipeline.run(request, query_corpus).to_dict()
            result["id"] = row.get("id", str(count))
            result["gold_answer"] = row.get("answer")
            result["gold_label"] = row.get("category", row.get("label"))
            dst.write(json.dumps(result, ensure_ascii=False) + "\n")
            count += 1
            if args.limit and count >= args.limit:
                break
    if not count:
        raise ValueError(f"no query rows found in {query_path}")
    print(json.dumps({"queries": count, "output": str(args_out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
