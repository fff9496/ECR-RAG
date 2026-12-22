"""Paper-aligned ECE/CSR scoring equations."""
import re
from typing import List, Sequence, Tuple

from .backends import Encoder
from .config import ECRRAGConfig
from .models import CSRScore, ECECandidate, Evidence, QueryAnchor, Region, Vector


def cosine(left: Vector, right: Vector) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimensions differ")
    return sum(a * b for a, b in zip(left, right))


def minmax(values: Sequence[float]) -> List[float]:
    """Per-query min-max normalization; a constant range maps to zero."""
    if not values:
        return []
    low, high = min(values), max(values)
    if high == low:
        return [0.0] * len(values)
    return [(x - low) / (high - low) for x in values]


def question_gate(question: str, config: ECRRAGConfig, task: str = "mmqa") -> Tuple[str, Tuple[float, float]]:
    # Fact verification is a relation/verification query by task definition.
    if task == "fact_verify":
        return "relation_verification", config.gates["relation"]
    # The paper checks relation/verification cues before attribute/count cues.
    relation = r"\b(where|when|why|event|support|refute|insufficient|fake|true|false|claim|because|context)\b"
    attribute = r"\b(color|colour|number|count|how many|type|category|class)\b"
    if re.search(relation, question, re.I):
        return "relation_verification", config.gates["relation"]
    if re.search(attribute, question, re.I):
        return "attribute_count", config.gates["attribute"]
    return "mixed", config.gates["mixed"]


def modality_prior(item: Evidence, task: str, config: ECRRAGConfig) -> float:
    priors = config.mmqa_modality_prior if task == "mmqa" else config.fact_modality_prior
    key = "image" if item.image is not None or item.modality.lower() in {"image", "image-bearing", "multimodal"} else "text"
    return priors.get(key, 0.0)


def rank_prior(rank: int, config: ECRRAGConfig) -> float:
    return max(0.0, 1.0 - config.rank_decay * rank)


def _ranks(values):
    n = len(values)
    if n <= 1: return [0.0] * n
    order = sorted(range(n), key=lambda i: (-values[i], i))
    out = [0.0] * n
    for rank, i in enumerate(order): out[i] = rank / (n - 1)
    return out


def _pair_ranks(matrix, eligible=None):
    n = len(matrix)
    eligible = list(eligible) if eligible is not None else [True] * n
    out = [[1.0] * n for _ in range(n)]
    for i in range(n):
        js = [j for j in range(n) if j != i and eligible[i] and eligible[j]]
        if js:
            for j, rank in zip(js, _ranks([matrix[i][j] for j in js])): out[i][j] = rank
    return out


def csr_rerank(question: str, anchor: QueryAnchor, task: str,
               candidates: Sequence[ECECandidate], encoder: Encoder,
               config: ECRRAGConfig) -> List[CSRScore]:
    """Implement Eq. (12), with mismatch sets defined by normalized ranks."""
    if not candidates: return []
    items = [row.evidence for row in candidates]
    q_ent = encoder.encode_text(anchor.entity)
    q_ctx = encoder.encode_text("; ".join(x for x in (question, anchor.attribute, anchor.relation) if x))
    d_text = [encoder.encode_text(item.text) for item in items]
    d_entity = [encoder.encode_text(item.entity) for item in items]
    vista = minmax([item.vista_score for item in items])
    ent = minmax([cosine(q_ent, v) for v in d_text])
    ctx = minmax([cosine(q_ctx, v) for v in d_text])
    has_image = [item.image is not None for item in items]
    image_vec = [encoder.encode_image(item.image) if has_image[i] else None for i, item in enumerate(items)]
    scene = [[0.0] * len(items) for _ in items]
    ent_pair = [[0.0] * len(items) for _ in items]
    for i in range(len(items)):
        for j in range(len(items)):
            if i == j: continue
            if has_image[i] and has_image[j]: scene[i][j] = cosine(image_vec[i], image_vec[j])
            ent_pair[i][j] = cosine(d_entity[i], d_entity[j])
    # Algorithm 2 normalizes pairwise consistency scores before ranking and
    # using them in the hinge terms. Normalize scene only over image-image
    # pairs; normalize entity-pair scores over all eligible evidence pairs.
    scene_positions = [(i, j) for i in range(len(items)) for j in range(len(items))
                       if i != j and has_image[i] and has_image[j]]
    scene_norm = [[0.0] * len(items) for _ in items]
    for (i, j), value in zip(scene_positions, minmax([scene[i][j] for i, j in scene_positions])):
        scene_norm[i][j] = value
    pair_positions = [(i, j) for i in range(len(items)) for j in range(len(items)) if i != j]
    pair_norm = [[0.0] * len(items) for _ in items]
    for (i, j), value in zip(pair_positions, minmax([ent_pair[i][j] for i, j in pair_positions])):
        pair_norm[i][j] = value
    rho_ent, rho_ctx = _ranks(ent), _ranks(ctx)
    rho_scene = _pair_ranks(scene_norm, has_image)
    rho_pair = _pair_ranks(pair_norm)
    initial_order = sorted(range(len(items)), key=lambda i: (-items[i].vista_score, items[i].evidence_id))
    initial_rank = {i: rank for rank, i in enumerate(initial_order)}
    rows = []
    for i, item in enumerate(items):
        n_ent = [j for j in range(len(items)) if j != i and has_image[i] and has_image[j] and rho_ent[j] > rho_scene[i][j]]
        n_ctx = [j for j in range(len(items)) if j != i and rho_ctx[j] > rho_pair[i][j]]
        p_ent = max((max(0.0, scene_norm[i][j] + ent[j] - ent[i]) for j in n_ent), default=0.0)
        p_ctx = max((max(0.0, pair_norm[i][j] + ctx[j] - ctx[i]) for j in n_ctx), default=0.0)
        rank = item.initial_rank if item.initial_rank is not None else initial_rank[i]
        s_ret = config.retrieval_weight * vista[i] + config.rank_prior_weight * rank_prior(rank, config)
        s_mod = modality_prior(item, task, config)
        total = s_ret + ent[i] + ctx[i] + s_mod - p_ent - p_ctx
        rows.append(CSRScore(item, s_ret, ent[i], ctx[i], s_mod, p_ent, p_ctx, total,
                             [items[j].evidence_id for j in n_ent], [items[j].evidence_id for j in n_ctx]))
    return sorted(rows, key=lambda row: (-row.total, row.evidence.evidence_id))
