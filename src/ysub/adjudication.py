"""Evidence-aware candidate adjudication utilities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .schemas import Candidate, Decision


@dataclass(frozen=True)
class AdjudicationPolicy:
    min_score: float = 0.0
    min_margin: float = 0.05
    prefer_local_for_overlap: bool = True
    review_on_service_local_conflict: bool = True


def group_candidates_by_type(candidates: Iterable[Candidate]) -> dict[str, list[Candidate]]:
    grouped: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[candidate.candidate_type].append(candidate)
    return dict(grouped)


def select_best_candidate(
    *,
    item_id: str,
    candidates: list[Candidate],
    policy: AdjudicationPolicy | None = None,
    evidence: dict | None = None,
) -> Decision:
    policy = policy or AdjudicationPolicy()
    evidence = evidence or {}
    if not candidates:
        return Decision(
            item_id=item_id,
            selected_candidate=None,
            needs_review=True,
            rationale="no candidates",
            evidence=evidence,
        )

    scored = sorted(
        candidates,
        key=lambda item: item.score if item.score is not None else 0.0,
        reverse=True,
    )
    best = scored[0]
    best_score = best.score if best.score is not None else 0.0
    second_score = scored[1].score if len(scored) > 1 and scored[1].score is not None else None
    if best_score < policy.min_score:
        return Decision(
            item_id=item_id,
            selected_candidate=best.candidate_id,
            needs_review=True,
            rationale=f"best score {best_score:.3f} below minimum {policy.min_score:.3f}",
            rejected_candidates=[item.candidate_id for item in scored[1:]],
            evidence=evidence | {"best_score": best_score},
        )
    if second_score is not None and best_score - second_score < policy.min_margin:
        return Decision(
            item_id=item_id,
            selected_candidate=best.candidate_id,
            needs_review=True,
            rationale="top candidates are too close",
            rejected_candidates=[item.candidate_id for item in scored[1:]],
            evidence=evidence | {"best_score": best_score, "second_score": second_score},
        )
    return Decision(
        item_id=item_id,
        selected_candidate=best.candidate_id,
        needs_review=False,
        rationale="highest confidence candidate selected",
        rejected_candidates=[item.candidate_id for item in scored[1:]],
        evidence=evidence | {"best_score": best_score, "candidate_count": len(scored)},
    )


def service_local_conflict(candidates: Iterable[Candidate]) -> bool:
    by_source_kind = defaultdict(list)
    for candidate in candidates:
        source_kind = "service" if candidate.candidate_type == "service" else "local"
        by_source_kind[source_kind].append(candidate)
    if not by_source_kind["service"] or not by_source_kind["local"]:
        return False
    best_service = max(by_source_kind["service"], key=lambda item: item.score or 0.0)
    best_local = max(by_source_kind["local"], key=lambda item: item.score or 0.0)
    return best_service.candidate_id != best_local.candidate_id
