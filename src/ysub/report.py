"""Report generation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .io import ensure_dir
from .schemas import Decision, Utterance


def write_markdown_report(
    path: str | Path,
    *,
    title: str,
    sections: dict[str, str],
) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    lines = [f"# {title}", ""]
    for heading, body in sections.items():
        lines.extend([f"## {heading}", "", body.strip(), ""])
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def summarize_utterances(utterances: Iterable[Utterance]) -> dict:
    items = list(utterances)
    total_duration = sum(max(0.0, item.end - item.start) for item in items)
    needs_review = sum(1 for item in items if item.flags.get("needs_review"))
    speakers = sorted({item.speaker_id for item in items if item.speaker_id})
    return {
        "utterance_count": len(items),
        "total_speech_duration": total_duration,
        "needs_review_count": needs_review,
        "speaker_count": len(speakers),
        "speakers": speakers,
    }


def summarize_decisions(decisions: Iterable[Decision]) -> dict:
    items = list(decisions)
    review = sum(1 for item in items if item.needs_review)
    accepted = sum(1 for item in items if item.selected_candidate is not None and not item.needs_review)
    return {
        "decision_count": len(items),
        "accepted_count": accepted,
        "needs_review_count": review,
    }
