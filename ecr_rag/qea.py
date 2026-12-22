import re
from typing import List
from .models import QueryAnchor

STOP = set("what which who whom whose when where why how is are was were be been being do does did the a an and or of to in on for from with by at as that this these those it its their there then than into about under over after before between among using use based shown image picture photo text claim question retrieved evidence directly verify".split())
ATTR_PATTERNS = (
    ("color", r"\b(color|colour)\b"), ("count/number", r"\b(how many|number|total|count)\b"),
    ("location", r"\b(where|location|located|place)\b"), ("time/date", r"\b(when|date|year|time)\b"),
    ("identity/name", r"\b(who|whose|name|called|which)\b"), ("type/category", r"\b(kind|type|category|class)\b"),
    ("fact label", r"\b(support|refute|insufficient|fake|true|false|claim)\b"),
)
REL_RE = re.compile(r"\b(?:beside|near|next to|in front of|behind|under|over|above|below|inside|outside|with|holding|wearing|on|in|at|from|of)\s+([^?.,;:()\n]+)", re.I)
PROPER_RE = re.compile(r"\b(?:[A-Z][A-Za-z'.-]*|[A-Z]{2,})(?:\s+(?:[A-Z][A-Za-z'.-]*|[A-Z]{2,}|of|the|and|&))*")

def _norm(s: str, limit: int = 12) -> str:
    words = re.sub(r"[^A-Za-z0-9'&. -]+", " ", s or "").split()
    while words and words[0].lower() in STOP: words.pop(0)
    while words and words[-1].lower() in STOP: words.pop()
    return " ".join(words[:limit])

def _unique(values: List[str]) -> List[str]:
    out, seen = [], set()
    for value in values:
        value = _norm(value)
        key = value.lower()
        if value and key not in seen:
            seen.add(key); out.append(value)
    return out

class QuestionEntityAnchor:
    def parse(self, question: str, task: str) -> QueryAnchor:
        clean = re.sub(r"\s+", " ", question or "").strip()
        attrs = [name for name, pattern in ATTR_PATTERNS if re.search(pattern, clean, re.I)]
        props = [_norm(m.group(0)) for m in PROPER_RE.finditer(clean)]
        props = [p for p in props if p and p.lower() not in STOP and p.lower() not in {"what", "where", "when", "who", "how", "which", "why"}]
        rels = _unique([m.group(0) for m in REL_RE.finditer(clean)])
        content = [w for w in re.findall(r"[A-Za-z][A-Za-z'.-]*|[0-9]+", clean)
                   if len(w) >= 3 and w.lower() not in STOP]
        before_relation = clean[:REL_RE.search(clean).start()] if REL_RE.search(clean) else clean
        local_words = [w for w in re.findall(r"[A-Za-z][A-Za-z'.-]*|[0-9]+", before_relation)
                       if len(w) >= 3 and w.lower() not in STOP and w.lower() not in {"color", "colour", "number", "count", "many", "total", "type", "category"}]
        fallback = _norm(" ".join(content[:10]))
        head = local_words[-1] if local_words else ""
        candidates = _unique(props + ([head] if head else []) + rels + ([fallback] if fallback else []))
        entity = "; ".join(candidates[:4]) if task == "fact_verify" else (candidates[0] if candidates else "main entity")
        relation = "; ".join(rels[:3]) if rels else "none"
        context = "; ".join([p for p in candidates if p.lower() != entity.lower()][:3]) or "question context"
        attribute = "; ".join(attrs) if attrs else ("fact verification" if task == "fact_verify" else "answer attribute")
        return QueryAnchor(entity, attribute, relation, context)
