"""Human review queue generation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .io import write_json
from .schemas import Decision, Utterance


def review_items_from_decisions(
    decisions: Iterable[Decision],
    *,
    default_action: str = "choose_best_candidate_or_edit",
) -> list[dict]:
    items = []
    for decision in decisions:
        if not decision.needs_review:
            continue
        items.append(
            {
                "item_id": decision.item_id,
                "reason": decision.rationale,
                "candidate": decision.selected_candidate,
                "rejected_candidates": decision.rejected_candidates,
                "evidence": decision.evidence,
                "suggested_action": default_action,
            }
        )
    return items


def review_items_from_utterances(utterances: Iterable[Utterance]) -> list[dict]:
    items = []
    for utterance in utterances:
        if not utterance.flags.get("needs_review"):
            continue
        items.append(
            {
                "item_id": utterance.utt_id,
                "reason": "utterance flagged as needs_review",
                "time_range": [utterance.start, utterance.end],
                "speaker_id": utterance.speaker_id,
                "text": utterance.raw_text,
                "suggested_action": "confirm_speaker_and_text",
            }
        )
    return items


def write_review_queue(path: str | Path, items: list[dict]) -> Path:
    return write_json(path, {"items": items, "count": len(items)})
