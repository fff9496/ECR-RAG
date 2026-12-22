#!/usr/bin/env python3
"""Run one query against an evidence corpus using real models or smoke backends."""
import argparse, json, sys
from pathlib import Path
from PIL import Image
from ecr_rag import ECRRAGConfig, ECRRAGPipeline, Evidence, PipelineInput
from ecr_rag.backends import HashingEncoder, SyntheticGrounder, ExtractiveGenerator
from ecr_rag.qea import QuestionEntityAnchor
from ecr_rag.adapters import VISTAEncoder, GroundingDINOAdapter, Qwen25VLGenerator

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def image_value(path, base_dir=None):
    if not path:
        return None
    path = Path(path)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return Image.open(path).convert("RGB")

def load_corpus_rows(rows, task, base_dir=None):
    out=[]
    for i,x in enumerate(rows):
        img=x.get("image") or x.get("image_path")
        fields = ("text", "evidence_text", "caption", "title", "label", "ocr_text")
        parts=[]
        for key in fields:
            value=x.get(key)
            if value and str(value).strip() and str(value).strip() not in parts:
                parts.append(str(value).strip())
        text="\n".join(parts)
        parsed=QuestionEntityAnchor().parse(text,task)
        entity=str(x.get("entity") or x.get("title") or x.get("label") or parsed.entity)
        context=str(x.get("context") or x.get("scene") or parsed.context)
        out.append(Evidence(evidence_id=str(x.get("id",f"e{i}")),text=text,
            modality=str(x.get("modality","image" if img else "text")),entity=entity,
            context=context,scene=str(x.get("scene",context)),
            vista_score=float(x.get("vista_score",x.get("score",0))),answer_hint=str(x.get("answer_hint","")),
            image=image_value(img, base_dir),initial_rank=(int(x["initial_rank"]) if x.get("initial_rank") is not None else None)))
    if not out:
        raise ValueError("evidence corpus must not be empty")
    if any(not item.text.strip() and item.image is None for item in out):
        raise ValueError("each evidence record must provide text or an image")
    return out

def load_corpus(path, task):
    corpus_path = Path(path).resolve()
    rows=[json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return load_corpus_rows(rows,task,corpus_path.parent)

def load_config(path):
    cfg_data=read_json(path)
    values={k:v for k,v in cfg_data.items() if k in ECRRAGConfig.__dataclass_fields__ and k!="gates"}
    values["gates"]={k:tuple(v) for k,v in cfg_data.get("gates",{}).items()} or ECRRAGConfig().gates
    return ECRRAGConfig(**values), cfg_data.get("task","mmqa")

def build_real_pipeline(args, cfg, task, no_generate=False):
    sys.path.insert(0,str(Path(args.v6_root).resolve()/"src"))
    from visual_bge.modeling import Visualized_BGE
    model=Visualized_BGE(model_name_bge=args.bge_model,model_weight=args.vista_weight).eval()
    encoder=VISTAEncoder(model)
    grounder=GroundingDINOAdapter(args.grounding_model,args.device,max_regions=cfg.max_regions)
    if no_generate:
        generator=ExtractiveGenerator()
    else:
        prompt_file=Path(__file__).resolve().parent/"prompts"/("fact_verify.txt" if task=="fact_verify" else "mmqa.txt")
        generator=Qwen25VLGenerator(args.mm_rait,max_new_tokens=args.max_new_tokens,
                                    prompt_template=prompt_file.read_text(encoding="utf-8"))
    return ECRRAGPipeline(cfg,encoder,grounder,generator)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--query",help="JSON: {question,image,task}")
    ap.add_argument("--corpus",help="JSONL evidence records")
    ap.add_argument("--config",default="configs/mmqa.json")
    ap.add_argument("--output",default="result.json")
    ap.add_argument("--backend",choices=("real","smoke"),default="real")
    ap.add_argument("--v6_root",default="..")
    ap.add_argument("--vista_weight",default="../pretrained_model/Visualized_base_en_v1.5.pth")
    ap.add_argument("--bge_model",default="../pretrained_model/bge-base-en-v1.5",
                    help="Local BGE directory or Hugging Face model ID")
    ap.add_argument("--grounding_model",default="/root/autodl-tmp/models/grounding-dino-tiny",
                    help="Local Grounding DINO checkpoint directory or model ID")
    ap.add_argument("--mm_rait",default="/root/autodl-tmp/MM-RAIT-Qwen2.5-VL")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--max_new_tokens",type=int,default=256)
    ap.add_argument("--no_generate",action="store_true",help="return selected evidence only")
    args=ap.parse_args()
    cfg, task=load_config(args.config)
    if args.backend=="smoke":
        from demo import synthetic_corpus
        request=PipelineInput("What color is the cup beside the laptop?",None,"mmqa")
        result=ECRRAGPipeline(cfg).run(request,synthetic_corpus())
    else:
        if not args.query or not args.corpus: ap.error("--query and --corpus are required for real backend")
        query_path=Path(args.query).resolve()
        query=read_json(query_path); task=query.get("task",task)
        image=image_value(query.get("image"), query_path.parent)
        request=PipelineInput(str(query.get("question",query.get("claim",""))),image,task)
        corpus=load_corpus(args.corpus,task)
        pipeline=build_real_pipeline(args,cfg,task,args.no_generate)
        result=pipeline.run(request,corpus)
    output_path=Path(args.output)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(),ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":args.output,"selected":result.to_dict()["selected_evidence"],"answer":result.answer},ensure_ascii=False))
if __name__=="__main__": main()
