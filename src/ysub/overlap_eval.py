"""Before/after evaluation focused on overlapping speech windows."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import read_json, utc_now_iso, write_json
from .metrics import before_after_delta, cer, wer


@dataclass(frozen=True)
class OverlapCase:
    case_id: str
    start: float
    end: float
    speaker_id: str
    ref_text: str
    before_text: str
    after_text: str
    method: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OverlapCase":
        return cls(
            case_id=str(data.get("case_id", data.get("id"))),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            speaker_id=str(data.get("speaker_id", data.get("speaker", "unknown"))),
            ref_text=str(data.get("ref_text", data.get("reference", ""))),
            before_text=str(data.get("before_text", data.get("mixture_text", ""))),
            after_text=str(data.get("after_text", data.get("separated_text", ""))),
            method=str(data.get("method", "unknown")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "start": self.start,
            "end": self.end,
            "speaker_id": self.speaker_id,
            "ref_text": self.ref_text,
            "before_text": self.before_text,
            "after_text": self.after_text,
            "method": self.method,
            "metadata": self.metadata,
        }


def evaluate_overlap_case(case: OverlapCase) -> dict[str, Any]:
    before_wer = wer(case.ref_text, case.before_text)
    after_wer = wer(case.ref_text, case.after_text)
    before_cer = cer(case.ref_text, case.before_text)
    after_cer = cer(case.ref_text, case.after_text)
    return {
        **case.to_dict(),
        "before_wer": before_wer,
        "after_wer": after_wer,
        "wer_delta": before_after_delta(before_wer, after_wer),
        "before_cer": before_cer,
        "after_cer": after_cer,
        "cer_delta": before_after_delta(before_cer, after_cer),
        "wer_improved": after_wer < before_wer,
        "cer_improved": after_cer < before_cer,
    }


def aggregate_overlap_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str) -> float | None:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return sum(values) / len(values) if values else None

    return {
        "case_count": len(rows),
        "created_at": utc_now_iso(),
        "mean_before_wer": mean("before_wer"),
        "mean_after_wer": mean("after_wer"),
        "mean_wer_delta": mean("wer_delta"),
        "mean_before_cer": mean("before_cer"),
        "mean_after_cer": mean("after_cer"),
        "mean_cer_delta": mean("cer_delta"),
        "wer_improved_count": sum(1 for row in rows if row.get("wer_improved")),
        "cer_improved_count": sum(1 for row in rows if row.get("cer_improved")),
    }


def load_overlap_cases(path: str | Path) -> list[OverlapCase]:
    data = read_json(path)
    if isinstance(data, dict):
        data = data.get("cases", [])
    if not isinstance(data, list):
        raise ValueError("overlap cases must be a list or an object with cases")
    return [OverlapCase.from_dict(item) for item in data]


def evaluate_overlap_file(cases_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    cases = load_overlap_cases(cases_path)
    rows = [evaluate_overlap_case(case) for case in cases]
    result = {
        "created_at": utc_now_iso(),
        "source_cases_path": str(cases_path),
        "summary": aggregate_overlap_metrics(rows),
        "rows": rows,
    }
    write_json(out_path, result)
    return result
