#!/usr/bin/env python3
"""Recompute ECR-RAG Top-M from complete VISTA candidate embedding pools."""
import argparse,base64,json,pickle,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from ecr_rag.adapters import VISTAEncoder,GroundingDINOAdapter
from ecr_rag.qea import QuestionEntityAnchor
from ecr_rag.scoring import question_gate
from run_ecr_rag import load_config,image_value

def readj(p):
    with open(p,encoding="utf-8") as f:return [json.loads(x) for x in f if x.strip()]
def loadv(p):
    with open(p,"rb") as f: ids,x=pickle.load(f)
    x=np.asarray(x,dtype=np.float32); x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    return [str(i) for i in ids],x
def main():
    p=argparse.ArgumentParser()
    for k in ("task","dataset","data-root","text-corpus","text-embeddings","image-embeddings","output","config","v6-root","vista-weight","bge-model","grounding-model"):
        p.add_argument("--"+k,required=True,choices=("mmqa","fact_verify") if k=="task" else None)
    for k in ("image-map","image-metadata","image-lineidx","image-tsv"):p.add_argument("--"+k,default="")
    p.add_argument("--device",default="cuda");p.add_argument("--limit",type=int,default=0);p.add_argument("--skip",type=int,default=0)
    a=p.parse_args();root=Path(a.data_root).resolve();rows=readj(a.dataset)[a.skip:]
    if a.limit:rows=rows[:a.limit]
    cfg,_=load_config(a.config);texts={str(x["id"]):str(x.get("text","")) for x in readj(a.text_corpus)}
    tids,tv=loadv(a.text_embeddings);iids,iv=loadv(a.image_embeddings)
    if set(tids)-set(texts):raise ValueError("embedding/corpus ID mismatch")
    offsets={}
    if a.task=="fact_verify":meta={str(x["id"]):{**x,"path":str((root/x["image_path"]).resolve())} for x in readj(a.image_map)}
    else:
        meta={str(x["image_id"]):x for x in readj(a.image_metadata)}
        for line in open(a.image_lineidx,encoding="utf-8"):
            k,v=line.rstrip().split("\t")[:2];offsets[str(k)]=int(v)
    dev=torch.device(a.device if a.device=="cpu" or torch.cuda.is_available() else "cpu")
    tm=torch.from_numpy(tv).to(dev);im=torch.from_numpy(iv).to(dev);del tv,iv
    sys.path.insert(0,str(Path(a.v6_root).resolve()/"src"))
    from visual_bge.modeling import Visualized_BGE
    vm=Visualized_BGE(model_name_bge=a.bge_model,model_weight=a.vista_weight).eval()
    enc=VISTAEncoder(vm);gd=GroundingDINOAdapter(a.grounding_model,str(dev),cfg.max_regions);qea=QuestionEntityAnchor()
    out=Path(a.output).resolve();out.parent.mkdir(parents=True,exist_ok=True);imgdir=out.parent/"candidate_images"
    with out.open("w",encoding="utf-8") as dst:
        for n,row in enumerate(rows,1):
            q=row.get("query",row.get("question","")) if a.task=="mmqa" else row.get("claim","")
            rel=row.get("pos_image_path") if a.task=="mmqa" else row.get("claim_image")
            ip=(root/rel).resolve() if rel else None
            if ip and not ip.is_file():raise FileNotFoundError(ip)
            image=image_value(ip) if ip else None;anchor=qea.parse(q,a.task);gate,(lw,gw)=question_gate(q,cfg,a.task);regions=[]
            if image is not None:
                regions=gd.ground(image,anchor,cfg.box_threshold,cfg.text_threshold)
                regions=sorted([r for r in regions if r.confidence>=cfg.box_threshold],key=lambda r:-r.confidence)[:cfg.max_regions]
            g=torch.tensor(enc.encode_multimodal(image,q),device=dev);ts=torch.mv(tm,g);is_=torch.mv(im,g);lts=[];lis=[]
            for r in regions:
                rq="; ".join(x for x in (q,anchor.entity,anchor.attribute,anchor.relation,r.label,r.metadata) if x)
                v=torch.tensor(enc.encode_multimodal(r.crop,rq),device=dev);lts.append(r.confidence*lw*torch.mv(tm,v));lis.append(r.confidence*lw*torch.mv(im,v))
            if lts:ts=torch.stack(lts).max(0).values+gw*ts;is_=torch.stack(lis).max(0).values+gw*is_
            else:ts=gw*ts;is_=gw*is_
            m=cfg.candidate_pool_size;st,it=torch.topk(ts,min(m,len(tids)),sorted=True);si,ii=torch.topk(is_,min(m,len(iids)),sorted=True)
            pool=[(float(s),"text",tids[j]) for s,j in zip(st.tolist(),it.tolist())]+[(float(s),"image",iids[j]) for s,j in zip(si.tolist(),ii.tolist())]
            pool.sort(key=lambda z:(-z[0],z[2]));ev=[];seen=set()
            for score,mod,eid in pool:
                if eid in seen:continue
                seen.add(eid)
                if mod=="text":x={"id":eid,"text":texts[eid],"modality":"text"}
                else:
                    mta=meta.get(eid,{})
                    if a.task=="fact_verify":
                        path=Path(mta["path"])
                        if not path.is_file():raise FileNotFoundError(path)
                        text=""
                    else:
                        text=" ".join(str(mta.get(k,"")) for k in ("title","caption") if mta.get(k)) or f"Image evidence {eid}"
                        path=imgdir/f"{eid}.jpg"
                        if not path.exists():
                            off=offsets.get(eid)
                            if off is None:raise FileNotFoundError(f"missing TSV offset {eid}")
                            with open(a.image_tsv,"rb") as f:f.seek(off);parts=f.readline().rstrip(b"\r\n").split(b"\t",1)
                            if parts[0].decode()!=eid:raise ValueError(f"TSV ID mismatch {eid}")
                            imgdir.mkdir(parents=True,exist_ok=True);path.write_bytes(base64.b64decode(parts[1]))
                    x={"id":eid,"text":text,"image":str(path),"modality":"image"}
                x.update(initial_rank=len(ev),vista_score=score);ev.append(x)
                if len(ev)==m:break
            dst.write(json.dumps({"id":str(row["id"]),"question":q,"image":str(ip) if ip else None,"task":a.task,"answer":row.get("answer") if a.task=="mmqa" else None,"label":row.get("category") if a.task=="fact_verify" else None,"evidence":ev},ensure_ascii=False)+"\n")
            if n%10==0:print(f"prepared {n}/{len(rows)}",flush=True)
    print(json.dumps({"task":a.task,"queries":len(rows),"text_pool":len(tids),"image_pool":len(iids),"output":str(out)}),flush=True)
if __name__=="__main__":main()
