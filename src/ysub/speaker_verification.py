"""Speaker verification helpers for validating extracted streams.

This module keeps verification lightweight and deterministic for unit tests.
Heavy neural embedding extraction is delegated to scripts or Colab notebooks;
the core pipeline only needs normalized embeddings and traceable scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .io import read_json, utc_now_iso, write_json


def _embedding_from_value(value: Any) -> list[float]:
    if isinstance(value, dict):
        for key in ("embedding", "embeddings", "xvector", "vector", "speaker_embedding"):
            if key in value:
                return _embedding_from_value(value[key])
        raise ValueError("embedding JSON object must contain embedding/vector/xvector")
    if not isinstance(value, list):
        raise ValueError("embedding must be a list of numbers")
    embedding = []
    for item in value:
        if isinstance(item, bool):
            raise ValueError("embedding values must be numeric")
        try:
            embedding.append(float(item))
        except (TypeError, ValueError) as exc:
            raise ValueError("embedding values must be numeric") from exc
    if not embedding:
        raise ValueError("embedding must not be empty")
    return embedding


def load_embedding(path: str | Path) -> list[float]:
    """Load a normalized embedding JSON file.

    Supported shapes:
    - `[0.1, 0.2, ...]`
    - `{"embedding": [...]}`
    - `{"xvector": [...]}`
    """
    return _embedding_from_value(read_json(path))


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    a = [float(item) for item in left]
    b = [float(item) for item in right]
    if len(a) != len(b):
        raise ValueError(f"embedding dimensions differ: {len(a)} != {len(b)}")
    if not a:
        raise ValueError("embedding must not be empty")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("embedding norm must be non-zero")
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class VerificationResult:
    speaker_id: str
    candidate_id: str
    score: float
    threshold: float
    accepted: bool
    source: str = "cosine_embedding"
    enrollment_path: str | None = None
    candidate_path: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "candidate_id": self.candidate_id,
            "score": self.score,
            "threshold": self.threshold,
            "accepted": self.accepted,
            "source": self.source,
            "enrollment_path": self.enrollment_path,
            "candidate_path": self.candidate_path,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


def verify_embeddings(
    enrollment_embedding: Iterable[float],
    candidate_embedding: Iterable[float],
    *,
    speaker_id: str,
    candidate_id: str,
    threshold: float = 0.65,
    source: str = "cosine_embedding",
    metadata: dict[str, Any] | None = None,
) -> VerificationResult:
    score = cosine_similarity(enrollment_embedding, candidate_embedding)
    return VerificationResult(
        speaker_id=speaker_id,
        candidate_id=candidate_id,
        score=score,
        threshold=threshold,
        accepted=score >= threshold,
        source=source,
        metadata=dict(metadata or {}),
    )


def verify_embedding_files(
    *,
    enrollment_path: str | Path,
    candidate_path: str | Path,
    speaker_id: str,
    candidate_id: str,
    threshold: float = 0.65,
    out_path: str | Path | None = None,
) -> VerificationResult:
    result = verify_embeddings(
        load_embedding(enrollment_path),
        load_embedding(candidate_path),
        speaker_id=speaker_id,
        candidate_id=candidate_id,
        threshold=threshold,
        metadata={
            "embedding_source": "file",
        },
    )
    result = VerificationResult(
        speaker_id=result.speaker_id,
        candidate_id=result.candidate_id,
        score=result.score,
        threshold=result.threshold,
        accepted=result.accepted,
        source=result.source,
        enrollment_path=str(enrollment_path),
        candidate_path=str(candidate_path),
        created_at=result.created_at,
        metadata=result.metadata,
    )
    if out_path:
        write_json(out_path, result.to_dict())
    return result


def summarize_verification_results(results: list[VerificationResult]) -> dict[str, Any]:
    accepted = [item for item in results if item.accepted]
    rejected = [item for item in results if not item.accepted]
    scores = [item.score for item in results]
    return {
        "count": len(results),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "acceptance_rate": len(accepted) / len(results) if results else 0.0,
        "mean_score": sum(scores) / len(scores) if scores else None,
        "min_score": min(scores) if scores else None,
        "max_score": max(scores) if scores else None,
        "needs_review": bool(rejected),
    }
