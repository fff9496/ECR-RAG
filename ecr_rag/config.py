from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ECRRAGConfig:
    """Configuration for the ECR-RAG evidence construction and reranking pipeline."""

    version: str = "ecr-rag"
    box_threshold: float = 0.10
    text_threshold: float = 0.10
    max_regions: int = 2
    candidate_pool_size: int = 5
    final_evidence_size: int = 3
    retrieval_weight: float = 0.65
    rank_prior_weight: float = 0.35
    rank_decay: float = 0.06
    gates: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "attribute": (0.60, 0.40),
            "relation": (0.30, 0.70),
            "mixed": (0.50, 0.50),
        }
    )
    mmqa_modality_prior: Dict[str, float] = field(
        default_factory=lambda: {"image": 0.08, "text": 0.04}
    )
    fact_modality_prior: Dict[str, float] = field(
        default_factory=lambda: {"image": 0.03, "text": 0.06}
    )

    def validate(self) -> None:
        if not 1 <= self.max_regions <= 2:
            raise ValueError("max_regions must be 1 or 2 (paper default: 2)")
        if self.candidate_pool_size < self.final_evidence_size:
            raise ValueError("candidate pool M must be at least final budget K")
        if abs(self.retrieval_weight + self.rank_prior_weight - 1.0) > 1e-9:
            raise ValueError("retrieval and rank-prior weights must sum to one")
        for name, weights in self.gates.items():
            if abs(sum(weights) - 1.0) > 1e-9:
                raise ValueError(f"gate weights for {name} must sum to one")

