#!/usr/bin/env python3
"""Join M2RAG Fact Verification examples with cached top-k image/text evidence."""
import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",required=True,help="M2RAG fact_verify val_data.jsonl")
    ap.add_argument("--retrieval",required=True,help="Cached retrieval JSONL with id and cands")
    ap.add_argument("--data-root",required=True,help="M2RAG data directory")
    ap.add_argument("--output",required=True)
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    dataset=read_jsonl(args.dataset)
    retrieval_rows=read_jsonl(args.retrieval)
    retrieved={str(r["id"]):r for r in retrieval_rows}
    data_root=Path(args.data_root).resolve()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    n=0; missing=[]
    with out.open("w",encoding="utf-8") as f:
        for row in dataset:
            qid=str(row["id"])
            ret=retrieved.get(qid)
            if ret is None or not ret.get("cands"):
                missing.append(qid); continue
            claim_image=(data_root/row["claim_image"]).resolve() if row.get("claim_image") else None
            if claim_image is not None and not claim_image.is_file():
                raise FileNotFoundError(f"claim image missing for {qid}: {claim_image}")
            evidence=[]
            for rank,item in enumerate(ret["cands"]):
                if isinstance(item,dict):
                    image=item.get("image") or item.get("image_path")
                    image=Path(image).resolve() if image else None
                    text=" ".join(str(item.get(k,"")) for k in ("text","evidence_text","caption","title","label","ocr_text") if item.get(k))
                    if image is not None and not image.is_file():
                        raise FileNotFoundError(f"candidate image missing for {qid}: {image}")
                    if not text.strip() and image is None:
                        continue
                    record={"id":f"{qid}_candidate_{rank+1}","text":text,"modality":"image" if image else "text","initial_rank":rank}
                    if image is not None: record["image"]=str(image)
                else:
                    record={"id":f"{qid}_candidate_{rank+1}","text":str(item),"modality":"text","initial_rank":rank}
                evidence.append(record)
            if not evidence:
                missing.append(qid); continue
            sample={"id":qid,"claim":row["claim"],"image":str(claim_image) if claim_image else None,
                    "task":"fact_verify","label":row.get("category"),"evidence":evidence}
            f.write(json.dumps(sample,ensure_ascii=False)+"\n"); n+=1
            if args.limit and n>=args.limit: break
    print(json.dumps({"queries_written":n,"missing_candidates":len(missing),"output":str(out)},ensure_ascii=False))
    if missing: print("missing candidate IDs (first 20):",missing[:20])


if __name__=="__main__": main()
