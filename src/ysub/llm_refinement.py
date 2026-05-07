"""LLM subtitle refinement with content-preservation checks.

The pipeline treats LLM output as a candidate, not as truth. This module
contains deterministic guardrails that can run locally before any real LLM is
connected in Colab.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any

from .io import ensure_dir, utc_now_iso, write_json
from .metrics import cer, wer
from .schemas import Candidate, Utterance


@dataclass(frozen=True)
class PreservationReport:
    raw_text: str
    revised_text: str
    wer_from_raw: float
    cer_from_raw: float
    length_ratio: float
    risk_flags: list[str] = field(default_factory=list)

    @property
    def low_risk(self) -> bool:
        return not self.risk_flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "revised_text": self.revised_text,
            "wer_from_raw": self.wer_from_raw,
            "cer_from_raw": self.cer_from_raw,
            "length_ratio": self.length_ratio,
            "risk_flags": self.risk_flags,
            "low_risk": self.low_risk,
        }


def make_refinement_prompt(utterance: Utterance) -> str:
    """Create a constrained prompt for subtitle formatting."""
    payload = {
        "utt_id": utterance.utt_id,
        "start": utterance.start,
        "end": utterance.end,
        "speaker_id": utterance.speaker_id,
        "raw_text": utterance.raw_text,
        "confidence": utterance.confidence,
        "flags": utterance.flags,
    }
    return (
        "You are refining ASR text into readable subtitles.\n"
        "Rules:\n"
        "- Do not add information that is not present in raw_text.\n"
        "- Do not change speaker or timestamps.\n"
        "- Preserve meaning; only fix punctuation, spacing, obvious ASR formatting.\n"
        "- If uncertain, return the raw text unchanged.\n"
        "Return JSON with keys: readable_text, subtitle_text, notes, risk_flags.\n"
        f"Input JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
    )


def assess_content_preservation(
    raw_text: str,
    revised_text: str,
    *,
    max_wer: float = 0.45,
    max_cer: float = 0.35,
    min_length_ratio: float = 0.5,
    max_length_ratio: float = 1.8,
) -> PreservationReport:
    raw = raw_text.strip()
    revised = revised_text.strip()
    raw_len = max(len(raw), 1)
    ratio = len(revised) / raw_len
    word_error = wer(raw, revised)
    char_error = cer(raw, revised)
    flags = []
    if not revised:
        flags.append("empty_revised_text")
    if word_error > max_wer:
        flags.append("high_word_difference")
    if char_error > max_cer:
        flags.append("high_char_difference")
    if ratio < min_length_ratio:
        flags.append("too_short")
    if ratio > max_length_ratio:
        flags.append("too_long")
    return PreservationReport(
        raw_text=raw,
        revised_text=revised,
        wer_from_raw=word_error,
        cer_from_raw=char_error,
        length_ratio=ratio,
        risk_flags=flags,
    )


def parse_llm_json_response(text: str) -> dict[str, Any]:
    """Parse a model response that should be JSON.

    This intentionally does not try too hard to salvage invalid JSON because
    invalid output should be visible in the experiment trace.
    """
    return json.loads(text)


def refine_utterances_dry_run(utterances: list[Utterance]) -> list[dict[str, Any]]:
    """Deterministic baseline refinement.

    This is a safe baseline for tests and smoke runs. Real LLM runs should be
    added as candidates and compared against this baseline.
    """
    rows = []
    for utterance in utterances:
        text = " ".join(utterance.raw_text.split())
        report = assess_content_preservation(utterance.raw_text, text)
        rows.append(
            {
                "utt_id": utterance.utt_id,
                "readable_text": text,
                "subtitle_text": text,
                "notes": "dry_run_whitespace_normalization",
                "risk_flags": report.risk_flags,
                "preservation": report.to_dict(),
            }
        )
    return rows


def run_external_llm_command(
    *,
    command: list[str],
    prompt: str,
    output_dir: str | Path,
    item_id: str,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Run an external LLM command with the prompt on stdin."""
    out_dir = ensure_dir(output_dir)
    rendered = [Template(part).safe_substitute({"item_id": item_id, "output_dir": str(out_dir)}) for part in command]
    started_at = utc_now_iso()
    result = subprocess.run(
        rendered,
        input=prompt,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    log = {
        "item_id": item_id,
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "command": rendered,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    write_json(out_dir / f"{item_id}_llm_command_log.json", log)
    if result.returncode != 0:
        return {
            "item_id": item_id,
            "error": "llm_command_failed",
            "risk_flags": ["llm_command_failed"],
            "log_path": str(out_dir / f"{item_id}_llm_command_log.json"),
        }
    try:
        parsed = parse_llm_json_response(result.stdout)
    except json.JSONDecodeError:
        return {
            "item_id": item_id,
            "error": "invalid_json_response",
            "risk_flags": ["invalid_json_response"],
            "raw_response_path": str(out_dir / f"{item_id}_llm_command_log.json"),
        }
    return parsed


def write_refinement_candidate(
    *,
    utterances: list[Utterance],
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    candidate_id: str,
    model_name: str,
    source: str,
) -> Candidate:
    out_dir = ensure_dir(output_dir)
    payload = {
        "candidate_id": candidate_id,
        "created_at": utc_now_iso(),
        "model_name": model_name,
        "source": source,
        "rows": rows,
        "utterance_count": len(utterances),
        "high_risk_count": sum(1 for row in rows if row.get("risk_flags")),
    }
    payload_path = out_dir / f"{candidate_id}_llm_refinement.json"
    write_json(payload_path, payload)
    score = 1.0 - (payload["high_risk_count"] / max(len(rows), 1))
    return Candidate(
        candidate_id=candidate_id,
        candidate_type="llm_refinement",
        source=source,
        model_name=model_name,
        payload_path=str(payload_path),
        score=score,
        metadata={
            "high_risk_count": payload["high_risk_count"],
            "utterance_count": len(utterances),
        },
    )
