import hashlib
import math
import re
from typing import List, Protocol, Sequence

from .models import Evidence, QueryAnchor, Region, Vector


class Encoder(Protocol):
    def encode_text(self, text: str) -> Vector:
        """Encode text and return an L2-normalized representation."""

    def encode_image(self, image: object) -> Vector:
        """Encode an image and return an L2-normalized representation."""

    def encode_multimodal(self, image: object, text: str) -> Vector:
        """Encode an image-text pair and return an L2-normalized representation."""


class Grounder(Protocol):
    def ground(
        self,
        image: object,
        anchor: QueryAnchor,
        box_threshold: float,
        text_threshold: float,
    ) -> List[Region]:
        """Return regions sorted by descending confidence."""


class Generator(Protocol):
    def generate(self, question: str, evidence: Sequence[Evidence], image: object = None, task: str = "mmqa") -> str:
        """Generate an answer from the selected evidence."""


class HashingEncoder:
    """Deterministic smoke-test encoder; it does not encode visual pixels."""

    def __init__(self, dimensions: int = 192) -> None:
        self.dimensions = dimensions

    def _hash(self, text: str) -> Vector:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def encode_text(self, text: str) -> Vector:
        return self._hash(text)

    def encode_image(self, image: object) -> Vector:
        return self._hash(f"synthetic image reference {image}")

    def encode_multimodal(self, image: object, text: str) -> Vector:
        return self._hash(f"synthetic image reference {image} {text}")


class SyntheticGrounder:
    """Small deterministic grounder used only by the no-asset smoke test."""

    def ground(
        self,
        image: object,
        anchor: QueryAnchor,
        box_threshold: float,
        text_threshold: float,
    ) -> List[Region]:
        del image, box_threshold, text_threshold
        return [
            Region((0.12, 0.28, 0.42, 0.78), 0.91, anchor.entity, "synthetic primary target", anchor.entity),
            Region((0.50, 0.18, 0.84, 0.73), 0.76, anchor.entity, "synthetic alternate instance", f"alternate {anchor.entity}"),
            Region((0.02, 0.02, 0.98, 0.98), 0.07, anchor.entity, "synthetic below threshold", anchor.entity),
        ]


class ExtractiveGenerator:
    """Demo generator; a real run should inject the frozen MLLM adapter."""

    def generate(self, question: str, evidence: Sequence[Evidence], image: object = None, task: str = "mmqa") -> str:
        del question, image, task
        for item in evidence:
            if item.answer_hint:
                return item.answer_hint
        return evidence[0].text if evidence else "insufficient evidence"

