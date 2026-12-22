from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


Vector = Sequence[float]
Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class QueryAnchor:
    entity: str
    attribute: str
    relation: str
    context: str


@dataclass(frozen=True)
class Region:
    box: Box
    confidence: float
    label: str
    metadata: str = ""
    crop: Any = None


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    text: str
    modality: str
    entity: str
    context: str
    scene: str
    vista_score: float
    answer_hint: str = ""
    image: Any = None
    initial_rank: Optional[int] = None


@dataclass(frozen=True)
class PipelineInput:
    question: str
    image: Any = None
    task: str = "mmqa"
    image_context: str = ""


@dataclass
class ECECandidate:
    evidence: Evidence
    local_score: float
    global_score: float
    ece_score: float
    retrieval_rank: int = 0


@dataclass
class CSRScore:
    evidence: Evidence
    retrieval: float
    entity: float
    context: float
    modality: float
    wrong_entity_penalty: float
    wrong_context_penalty: float
    total: float
    mismatch_entity_ids: List[str] = field(default_factory=list)
    mismatch_context_ids: List[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    config_version: str
    anchor: QueryAnchor
    gate_type: str
    gate_weights: Tuple[float, float]
    regions: List[Region]
    candidates: List[ECECandidate]
    reranked: List[CSRScore]
    selected: List[CSRScore]
    answer: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_version": self.config_version,
            "anchor": vars(self.anchor),
            "gate": {
                "type": self.gate_type,
                "local": self.gate_weights[0],
                "global": self.gate_weights[1],
            },
            "regions": [
                {
                    "box": region.box,
                    "confidence": region.confidence,
                    "label": region.label,
                    "metadata": region.metadata,
                }
                for region in self.regions
            ],
            "ece_candidates": [
                {
                    "id": row.evidence.evidence_id,
                    "local": round(row.local_score, 6),
                    "global": round(row.global_score, 6),
                    "ece": round(row.ece_score, 6),
                }
                for row in self.candidates
            ],
            "csr_ranking": [
                {
                    "id": row.evidence.evidence_id,
                    "retrieval": round(row.retrieval, 6),
                    "entity": round(row.entity, 6),
                    "context": round(row.context, 6),
                    "modality": round(row.modality, 6),
                    "wrong_entity_penalty": round(row.wrong_entity_penalty, 6),
                    "wrong_context_penalty": round(row.wrong_context_penalty, 6),
                    "total": round(row.total, 6),
                    "wrong_entity_set": row.mismatch_entity_ids,
                    "wrong_context_set": row.mismatch_context_ids,
                }
                for row in self.reranked
            ],
            "selected_evidence": [row.evidence.evidence_id for row in self.selected],
            "answer": self.answer,
        }

