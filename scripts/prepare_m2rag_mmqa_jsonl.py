#!/usr/bin/env python3
"""Join official M2RAG MMQA examples with cached top-k retrieval candidates."""
import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",required=True,help="M2RAG MMQA test_data.jsonl")
    ap.add_argument("--retrieval",required=True,help="Cached top-k retrieval JSONL with id and cands")
    ap.add_argument("--image-root",required=True,help="M2RAG data directory containing mmqa/test_images")
    ap.add_argument("--output",required=True)
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    dataset=read_jsonl(args.dataset)
    retrieved={str(r["id"]):r for r in read_jsonl(args.retrieval)}
    image_root=Path(args.image_root).resolve()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    n=0; no_candidates=[]
    with out.open("w",encoding="utf-8") as f:
        for row in dataset:
            qid=str(row["id"])
            ret=retrieved.get(qid)
            if ret is None or not ret.get("cands"):
                no_candidates.append(qid); continue
            relative=row.get("pos_image_path")
            image=str((image_root/relative).resolve()) if relative and (image_root/relative).is_file() else None
            evidence=[]
            for rank,text in enumerate(ret["cands"]):
                if isinstance(text,dict):
                    text=" ".join(str(text.get(k,"")) for k in ("text","image_caption","caption","title","label") if text.get(k))
                evidence.append({"id":f"{qid}_retrieved_{rank+1}","text":str(text),"modality":"text","initial_rank":rank})
            sample={"id":qid,"question":row.get("query",row.get("question","")),"image":image,
                    "task":"mmqa","answer":row.get("answer"),"evidence":evidence}
            f.write(json.dumps(sample,ensure_ascii=False)+"\n"); n+=1
            if args.limit and n>=args.limit: break
    print(json.dumps({"queries_written":n,"missing_candidates":len(no_candidates),"output":str(out)},ensure_ascii=False))
    if no_candidates: print("missing candidate IDs (first 20):",no_candidates[:20])


if __name__=="__main__": main()
