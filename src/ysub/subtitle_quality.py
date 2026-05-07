"""Subtitle readability and selective-subtitle evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import read_json, utc_now_iso, write_json
from .schemas import Utterance
from .subtitles import subtitle_text_for_utterance, wrap_subtitle_text


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    label: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Interval":
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            label=data.get("label"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "label": self.label,
            "metadata": self.metadata,
        }


def load_intervals(path: str | Path) -> list[Interval]:
    data = read_json(path)
    if isinstance(data, dict):
        data = data.get("intervals", data.get("highlights", data.get("rows", [])))
    if not isinstance(data, list):
        raise ValueError("interval file must be a list or object with intervals/highlights/rows")
    return [Interval.from_dict(item) for item in data]


def utterances_to_intervals(utterances: list[Utterance]) -> list[Interval]:
    return [
        Interval(
            start=utterance.start,
            end=utterance.end,
            label=utterance.utt_id,
            metadata={
                "speaker_id": utterance.speaker_id,
                "text": subtitle_text_for_utterance(utterance),
            },
        )
        for utterance in utterances
    ]


def _interval_grid(intervals: list[Interval], *, step_seconds: float = 0.1) -> set[int]:
    if step_seconds <= 0:
        raise ValueError("step_seconds must be > 0")
    cells = set()
    for interval in intervals:
        start_idx = int(interval.start / step_seconds)
        end_idx = max(start_idx + 1, int(interval.end / step_seconds + 0.999999))
        for idx in range(start_idx, end_idx):
            midpoint = (idx + 0.5) * step_seconds
            if interval.start <= midpoint < interval.end:
                cells.add(idx)
    return cells


def evaluate_highlight_intervals(
    reference: list[Interval],
    prediction: list[Interval],
    *,
    step_seconds: float = 0.1,
) -> dict[str, Any]:
    ref = _interval_grid(reference, step_seconds=step_seconds)
    pred = _interval_grid(prediction, step_seconds=step_seconds)
    tp = len(ref & pred)
    fp = len(pred - ref)
    fn = len(ref - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "created_at": utc_now_iso(),
        "step_seconds": step_seconds,
        "reference_cells": len(ref),
        "prediction_cells": len(pred),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_highlight_files(
    reference_path: str | Path,
    prediction_path: str | Path,
    out_path: str | Path,
    *,
    step_seconds: float = 0.1,
) -> dict[str, Any]:
    result = evaluate_highlight_intervals(
        load_intervals(reference_path),
        load_intervals(prediction_path),
        step_seconds=step_seconds,
    )
    result["reference_path"] = str(reference_path)
    result["prediction_path"] = str(prediction_path)
    write_json(out_path, result)
    return result


def cue_quality_row(
    utterance: Utterance,
    *,
    include_speaker: bool = True,
    line_width: int = 34,
    max_lines: int = 2,
    max_cps: float = 17.0,
    min_duration: float = 0.7,
    max_duration: float = 7.0,
) -> dict[str, Any]:
    text = subtitle_text_for_utterance(utterance, include_speaker=include_speaker)
    wrapped = wrap_subtitle_text(text, width=line_width, max_lines=max_lines)
    lines = wrapped.splitlines() or [""]
    duration = max(utterance.end - utterance.start, 0.0)
    cps = len(text) / duration if duration > 0 else float("inf")
    flags = []
    if duration < min_duration:
        flags.append("too_short_duration")
    if duration > max_duration:
        flags.append("too_long_duration")
    if cps > max_cps:
        flags.append("too_fast_cps")
    if len(lines) > max_lines:
        flags.append("too_many_lines")
    if any(len(line) > line_width for line in lines):
        flags.append("line_too_long")
    return {
        "utt_id": utterance.utt_id,
        "start": utterance.start,
        "end": utterance.end,
        "speaker_id": utterance.speaker_id,
        "duration": duration,
        "chars": len(text),
        "cps": cps,
        "line_count": len(lines),
        "max_line_length": max(len(line) for line in lines),
        "text": text,
        "flags": flags,
    }


def evaluate_subtitle_quality(
    utterances: list[Utterance],
    *,
    include_speaker: bool = True,
    line_width: int = 34,
    max_lines: int = 2,
    max_cps: float = 17.0,
    min_duration: float = 0.7,
    max_duration: float = 7.0,
    min_gap: float = 0.04,
) -> dict[str, Any]:
    rows = [
        cue_quality_row(
            utterance,
            include_speaker=include_speaker,
            line_width=line_width,
            max_lines=max_lines,
            max_cps=max_cps,
            min_duration=min_duration,
            max_duration=max_duration,
        )
        for utterance in utterances
    ]
    sorted_utts = sorted(utterances, key=lambda item: (item.start, item.end))
    gap_flags = []
    for prev, cur in zip(sorted_utts, sorted_utts[1:]):
        gap = cur.start - prev.end
        if gap < 0:
            gap_flags.append({"utt_id": cur.utt_id, "previous_utt_id": prev.utt_id, "flag": "overlap", "gap": gap})
        elif gap < min_gap:
            gap_flags.append({"utt_id": cur.utt_id, "previous_utt_id": prev.utt_id, "flag": "tiny_gap", "gap": gap})
    violation_count = sum(1 for row in rows if row["flags"]) + len(gap_flags)
    cps_values = [row["cps"] for row in rows if row["cps"] != float("inf")]
    flag_counts: dict[str, int] = {}
    for row in rows:
        for flag in row["flags"]:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    for gap_flag in gap_flags:
        flag = gap_flag["flag"]
        flag_counts[flag] = flag_counts.get(flag, 0) + 1
    return {
        "created_at": utc_now_iso(),
        "summary": {
            "cue_count": len(rows),
            "violation_count": violation_count,
            "violation_rate": violation_count / max(len(rows), 1),
            "mean_cps": sum(cps_values) / len(cps_values) if cps_values else None,
            "max_cps": max(cps_values) if cps_values else None,
            "gap_violation_count": len(gap_flags),
            "flag_counts": flag_counts,
        },
        "settings": {
            "include_speaker": include_speaker,
            "line_width": line_width,
            "max_lines": max_lines,
            "max_cps": max_cps,
            "min_duration": min_duration,
            "max_duration": max_duration,
            "min_gap": min_gap,
        },
        "rows": rows,
        "gap_flags": gap_flags,
    }


def evaluate_subtitle_quality_file(
    utterances_path: str | Path,
    out_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    utterances = [Utterance.from_dict(item) for item in read_json(utterances_path)]
    result = evaluate_subtitle_quality(utterances, **kwargs)
    result["utterances_path"] = str(utterances_path)
    write_json(out_path, result)
    return result


def _fmt_float(value: Any, digits: int = 2) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _short_text(text: str, max_chars: int = 100) -> str:
    clean = " ".join(str(text).split()).replace("|", "\\|")
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1] + "..."


def subtitle_quality_to_markdown(result: dict[str, Any], *, max_rows: int = 30) -> str:
    summary = result.get("summary", {})
    settings = result.get("settings", {})
    rows = result.get("rows", [])
    gap_flags = result.get("gap_flags", [])
    flag_counts = summary.get("flag_counts", {})

    lines = [
        "# Subtitle Quality Report",
        "",
        "## Summary",
        "",
        f"- cue_count: {summary.get('cue_count')}",
        f"- violation_count: {summary.get('violation_count')}",
        f"- violation_rate: {_fmt_float(summary.get('violation_rate'), 3)}",
        f"- mean_cps: {_fmt_float(summary.get('mean_cps'))}",
        f"- max_cps: {_fmt_float(summary.get('max_cps'))}",
        f"- gap_violation_count: {summary.get('gap_violation_count')}",
        "",
        "## Settings",
        "",
        f"- max_cps: {settings.get('max_cps')}",
        f"- min_duration: {settings.get('min_duration')}",
        f"- max_duration: {settings.get('max_duration')}",
        f"- line_width: {settings.get('line_width')}",
        f"- max_lines: {settings.get('max_lines')}",
        f"- include_speaker: {settings.get('include_speaker')}",
        "",
        "## Flag Counts",
        "",
        "| flag | count |",
        "|---|---:|",
    ]
    for flag, count in sorted(flag_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {flag} | {count} |")
    if not flag_counts:
        lines.append("| none | 0 |")

    flagged_rows = [row for row in rows if row.get("flags")]
    flagged_rows.sort(key=lambda row: (float(row.get("cps") or 0), -float(row.get("duration") or 0)), reverse=True)
    lines.extend(
        [
            "",
            f"## Worst Cue Rows Top {min(max_rows, len(flagged_rows))}",
            "",
            "| utt_id | start | end | speaker | duration | cps | flags | text |",
            "|---|---:|---:|---|---:|---:|---|---|",
        ]
    )
    for row in flagged_rows[:max_rows]:
        flags = ", ".join(row.get("flags", []))
        lines.append(
            "| "
            f"{row.get('utt_id')} | "
            f"{_fmt_float(row.get('start'), 3)} | "
            f"{_fmt_float(row.get('end'), 3)} | "
            f"{row.get('speaker_id') or ''} | "
            f"{_fmt_float(row.get('duration'))} | "
            f"{_fmt_float(row.get('cps'))} | "
            f"{flags} | "
            f"{_short_text(row.get('text', ''))} |"
        )

    lines.extend(
        [
            "",
            f"## Gap Issues Top {min(max_rows, len(gap_flags))}",
            "",
            "| previous_utt_id | utt_id | flag | gap |",
            "|---|---|---|---:|",
        ]
    )
    for row in gap_flags[:max_rows]:
        lines.append(
            f"| {row.get('previous_utt_id')} | {row.get('utt_id')} | {row.get('flag')} | {_fmt_float(row.get('gap'), 3)} |"
        )
    if not gap_flags:
        lines.append("| none | none | none |  |")

    return "\n".join(lines) + "\n"


def write_subtitle_quality_markdown(result: dict[str, Any], out_path: str | Path, *, max_rows: int = 30) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(subtitle_quality_to_markdown(result, max_rows=max_rows), encoding="utf-8")
    return out
