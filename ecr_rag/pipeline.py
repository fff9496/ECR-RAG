"""ECR-RAG ECE -> CSR inference pipeline."""
from typing import List, Optional, Sequence, Tuple
from dataclasses import replace

from .backends import Encoder, ExtractiveGenerator, Generator, Grounder, HashingEncoder, SyntheticGrounder
from .config import ECRRAGConfig
from .models import ECECandidate, Evidence, PipelineInput, PipelineResult, QueryAnchor, Region, Vector
from .qea import QuestionEntityAnchor
from .scoring import cosine, csr_rerank, question_gate


class ECRRAGPipeline:
    def __init__(self, config: Optional[ECRRAGConfig] = None, encoder: Optional[Encoder] = None,
                 grounder: Optional[Grounder] = None, generator: Optional[Generator] = None):
        self.config = config or ECRRAGConfig()
        self.config.validate()
        self.encoder = encoder or HashingEncoder()
        self.grounder = grounder or SyntheticGrounder()
        self.generator = generator or ExtractiveGenerator()
        self.qea = QuestionEntityAnchor()

    @staticmethod
    def _anchor_text(anchor: QueryAnchor) -> str:
        return "; ".join(x for x in (anchor.entity, anchor.attribute, anchor.relation) if x)

    @staticmethod
    def _image_text(item: Evidence) -> str:
        return "; ".join(x for x in (item.text, item.entity, item.context) if x)

    def _regions(self, request: PipelineInput, anchor: QueryAnchor) -> List[Region]:
        if request.image is None and not isinstance(self.grounder, SyntheticGrounder):
            return []
        regions = self.grounder.ground(request.image, anchor, self.config.box_threshold, self.config.text_threshold)
        return sorted((r for r in regions if r.confidence >= self.config.box_threshold),
                      key=lambda r: -r.confidence)[:self.config.max_regions]

    def _ece(self, request: PipelineInput, anchor: QueryAnchor, regions: Sequence[Region],
             corpus: Sequence[Evidence], gate: Tuple[float, float]) -> List[ECECandidate]:
        local_query: List[Tuple[Region, Vector]] = []
        for region in regions:
            region_text = "; ".join(x for x in (request.question, anchor.entity, anchor.attribute,
                                                  anchor.relation, region.label, region.metadata) if x)
            prompt = region_text
            local_query.append((region, self.encoder.encode_multimodal(region.crop, prompt)))
        global_query = self.encoder.encode_multimodal(request.image, request.question)
        local_w, global_w = gate
        rows: List[ECECandidate] = []
        # Encode each corpus item once for this query, then reuse the same VISTA
        # vector for the global ECE score and initial CSR retrieval rank.
        evidence_vectors = [
            self.encoder.encode_multimodal(item.image, self._image_text(item))
            for item in corpus
        ]
        base_scores = [cosine(global_query, vector) for vector in evidence_vectors]
        base_rank = {idx: rank for rank, idx in enumerate(
            sorted(range(len(corpus)), key=lambda idx: (-base_scores[idx], corpus[idx].evidence_id))
        )}
        for idx, item in enumerate(corpus):
            evidence_vec = evidence_vectors[idx]
            local = max((r.confidence * local_w * cosine(query, evidence_vec)
                         for r, query in local_query), default=0.0)
            global_score = base_scores[idx]
            # CSR uses the initial VISTA score/rank, computed before ECE reranks candidates.
            ranked_item = replace(item, vista_score=global_score,
                                  initial_rank=item.initial_rank if item.initial_rank is not None else base_rank[idx])
            rows.append(ECECandidate(ranked_item, local, global_score, local + global_w * global_score))
        rows.sort(key=lambda row: (-row.ece_score, row.evidence.evidence_id))
        rows = rows[:self.config.candidate_pool_size]
        for rank, row in enumerate(rows):
            row.retrieval_rank = rank
        return rows

    def run(self, request: PipelineInput, corpus: Sequence[Evidence]) -> PipelineResult:
        if request.task not in {"mmqa", "fact_verify"}:
            raise ValueError("task must be 'mmqa' or 'fact_verify'")
        if not corpus:
            raise ValueError("the evidence corpus must not be empty")
        anchor = self.qea.parse(request.question, request.task)
        gate_type, gate = question_gate(request.question, self.config, request.task)
        regions = self._regions(request, anchor)
        candidates = self._ece(request, anchor, regions, corpus, gate)
        reranked = csr_rerank(request.question, anchor, request.task, candidates, self.encoder, self.config)
        selected = reranked[:self.config.final_evidence_size]
        answer = self.generator.generate(request.question, [row.evidence for row in selected], image=request.image, task=request.task)
        return PipelineResult(self.config.version, anchor, gate_type, gate, list(regions),
                              candidates, reranked, selected, answer)
