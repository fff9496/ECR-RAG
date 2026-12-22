import math
import os
import tempfile
from typing import Any, Callable, List, Optional
from .models import QueryAnchor, Region

def _vector(value: Any) -> List[float]:
    if hasattr(value, "detach"): value = value.detach()
    if hasattr(value, "cpu"): value = value.cpu()
    if hasattr(value, "tolist"): value = value.tolist()
    while isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    out = [float(x) for x in value]
    norm = math.sqrt(sum(x*x for x in out))
    if norm == 0: raise ValueError("VISTA returned a zero embedding")
    return [x / norm for x in out]

class VISTAEncoder:
    """Wrap Visualized_BGE.encode(image=path_or_PIL, text=...)."""
    def __init__(self, model: Any):
        import torch
        self.torch, self.model = torch, model.eval()
        for parameter in self.model.parameters(): parameter.requires_grad_(False)
    def _encode(self, image: Optional[Any], text: Optional[str]) -> List[float]:
        if image is not None and text is not None:
            from PIL import Image
            if isinstance(image, (str, os.PathLike)):
                with Image.open(image) as opened:
                    image_input = opened.convert("RGB")
            else:
                image_input = image.convert("RGB")
            image_tensor = self.model.preprocess_val(image_input).unsqueeze(0).to(self.model.device)
            visual = self.model.model_visual
            visual_positions = next(
                (module.pos_embed for module in visual.modules()
                 if getattr(module, "pos_embed", None) is not None), None
            )
            if visual_positions is not None:
                image_token_count = int(visual_positions.shape[1]) - 1
            else:
                patch_embed = next(
                    (module for module in visual.modules()
                     if hasattr(module, "num_patches")), None
                )
                if patch_embed is None:
                    raise ValueError("cannot determine VISTA image-token count")
                image_token_count = int(patch_embed.num_patches)
            position_capacity = int(self.model.bge_embeddings.position_embeddings.num_embeddings)
            text_capacity = position_capacity - image_token_count
            if text_capacity < 1:
                raise ValueError("VISTA image tokens exceed the BGE position-embedding capacity")
            tokens = self.model.tokenizer(
                text, return_tensors="pt", padding=True, truncation=True, max_length=text_capacity
            ).to(self.model.device)
            with self.torch.inference_mode():
                return _vector(self.model.encode_mm(image_tensor, tokens))
        temp = None
        if image is not None and not isinstance(image, (str, os.PathLike)):
            fd, temp = tempfile.mkstemp(suffix=".jpg")
            os.close(fd)
            image.save(temp, format="JPEG")
            image = temp
        try:
            with self.torch.inference_mode():
                return _vector(self.model.encode(image=image, text=text))
        finally:
            if temp and os.path.exists(temp): os.remove(temp)
    def encode_text(self, text: str) -> List[float]: return self._encode(None, text)
    def encode_image(self, image: Any) -> List[float]: return self._encode(image, None)
    def encode_multimodal(self, image: Any, text: str) -> List[float]: return self._encode(image, text)

class GroundingDINOAdapter:
    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-tiny", device: str = "cuda", max_regions: int = 2):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch, self.device, self.max_regions = torch, device, max_regions
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    def ground(self, image: Any, anchor: QueryAnchor, box_threshold: float, text_threshold: float) -> List[Region]:
        if image is None: raise ValueError("an image is required by Grounding DINO")
        prompt = ". ".join(x for x in (anchor.entity, anchor.attribute, anchor.relation, anchor.context) if x).strip()
        if not prompt.endswith("."): prompt += "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode(): outputs = self.model(**inputs)
        post = self.processor.post_process_grounded_object_detection
        import inspect
        kwargs = {"outputs": outputs, "input_ids": inputs.input_ids,
                  "text_threshold": text_threshold,
                  "target_sizes": self.torch.tensor([image.size[::-1]], device=self.device)}
        kwargs["box_threshold" if "box_threshold" in inspect.signature(post).parameters else "threshold"] = box_threshold
        result = post(**kwargs)[0]
        regions = []
        for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
            x1,y1,x2,y2 = [int(round(float(v))) for v in box.detach().cpu().tolist()]
            x1=max(0,min(image.width-1,x1)); y1=max(0,min(image.height-1,y1))
            x2=max(x1+1,min(image.width,x2)); y2=max(y1+1,min(image.height,y2))
            crop=image.crop((x1,y1,x2,y2))
            regions.append(Region((x1/image.width,y1/image.height,x2/image.width,y2/image.height),
                                  float(score.detach().cpu()),str(label),"",crop))
        return sorted(regions,key=lambda r:-r.confidence)[:self.max_regions]

class Qwen25VLGenerator:
    def __init__(self, model_path: str, device_map: str = "auto", max_new_tokens: int = 256, prompt_template: Optional[str] = None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch=torch; self.max_new_tokens=max_new_tokens
        self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path,torch_dtype=torch.bfloat16,
                   attn_implementation="sdpa",device_map=device_map).eval()
        self.processor=AutoProcessor.from_pretrained(model_path,padding_side="left",max_pixels=512*512)
        self.prompt_template=prompt_template or "Answer the question using the image and retrieved evidence. If evidence is insufficient, say so.\nQuestion: {question}\nEvidence:\n{evidence}"
    def generate(self, question: str, evidence: Any, image: Any = None, task: str = "mmqa") -> str:
        from qwen_vl_utils import process_vision_info
        evidence_text=" ".join(
            f"[{i+1}] {' '.join(e.text.split()[:400])}"
            for i,e in enumerate(evidence) if e.text.strip()
        ) or "null"
        prompt=self.prompt_template.format(
            question=question, claim_text=question, task=task,
            evidence=evidence_text, retrirval_text=evidence_text,
            retrirval_image_caption="null")
        if "<image>\n" in prompt:
            instruction, prompt_body = prompt.split("<image>\n", 1)
        else:
            instruction, prompt_body = "", prompt
        content=[]
        if instruction.strip(): content.append({"type":"text","text":instruction.strip()})
        if image is not None: content.append({"type":"image","image":image})
        for item in evidence:
            if item.image is not None: content.append({"type":"image","image":item.image})
        content.append({"type":"text","text":prompt_body})
        messages=[{"role":"user","content":content}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        image_inputs,video_inputs=process_vision_info(messages)
        inputs=self.processor(text=[text],images=image_inputs,videos=video_inputs,padding=True,return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode(): output=self.model.generate(**inputs,max_new_tokens=self.max_new_tokens)
        generated=[out[len(src):] for src,out in zip(inputs.input_ids,output)]
        return self.processor.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()
