"""Active-speaker evidence normalization and utterance attachment."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fusion import time_overlap
from .io import read_json, write_json
from .schemas import SpeakerCandidate, Utterance


@dataclass(frozen=True)
class ActiveSpeakerSegment:
    track_id: str
    start: float
    end: float
    score: float
    speaker_id: str | None = None
    source: str = "active_speaker"
    bbox: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "active_speaker") -> "ActiveSpeakerSegment":
        track_id = str(
            data.get(
                "track_id",
                data.get("face_track_id", data.get("face_id", data.get("person_id", "unknown_track"))),
            )
        )
        score = data.get("score", data.get("active_score", data.get("confidence", data.get("probability", 0.0))))
        start = data.get("start", data.get("start_time", data.get("timestamp", 0.0)))
        end = data.get("end", data.get("end_time", data.get("timestamp", start)))
        if end == start:
            end = float(start) + float(data.get("duration", 0.0))
        return cls(
            track_id=track_id,
            start=float(start),
            end=float(end),
            score=float(score),
            speaker_id=data.get("speaker_id"),
            source=str(data.get("source", source)),
            bbox=list(data["bbox"]) if isinstance(data.get("bbox"), list) else None,
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "speaker_id": self.speaker_id,
            "start": self.start,
            "end": self.end,
            "score": self.score,
            "source": self.source,
            "bbox": self.bbox,
            "metadata": self.metadata,
        }


def _segment_rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        raise ValueError("active speaker input must be a list or object")
    for key in ("segments", "active_speakers", "active_speaker", "tracks", "predictions", "rows"):
        value = data.get(key)
        if isinstance(value, list):
            return value
    raise ValueError("active speaker object must contain a segment list")


def normalize_active_speaker_data(data: Any, *, source: str = "active_speaker") -> list[ActiveSpeakerSegment]:
    segments = [ActiveSpeakerSegment.from_dict(row, source=source) for row in _segment_rows(data)]
    return sorted(segments, key=lambda item: (item.start, item.end, item.track_id))


def normalize_active_speaker_file(
    input_path: str | Path,
    out_path: str | Path,
    *,
    source: str = "active_speaker",
) -> list[ActiveSpeakerSegment]:
    segments = normalize_active_speaker_data(read_json(input_path), source=source)
    write_json(out_path, [segment.to_dict() for segment in segments])
    return segments


def load_active_speaker_segments(path: str | Path) -> list[ActiveSpeakerSegment]:
    return normalize_active_speaker_data(read_json(path))


def active_speaker_candidates_for_utterance(
    utterance: Utterance,
    segments: list[ActiveSpeakerSegment],
    *,
    track_to_speaker: dict[str, str] | None = None,
    min_overlap: float = 0.001,
) -> list[SpeakerCandidate]:
    duration = max(utterance.end - utterance.start, min_overlap)
    scores: dict[str, float] = defaultdict(float)
    for segment in segments:
        overlap = time_overlap(utterance.start, utterance.end, segment.start, segment.end)
        if overlap < min_overlap:
            continue
        speaker_key = (
            segment.speaker_id
            or (track_to_speaker or {}).get(segment.track_id)
            or f"track:{segment.track_id}"
        )
        scores[speaker_key] += (overlap / duration) * segment.score
    candidates = [
        SpeakerCandidate(speaker_id=speaker_id, score=score, source="active_speaker_overlap")
        for speaker_id, score in scores.items()
    ]
    return sorted(candidates, key=lambda item: item.score, reverse=True)


def attach_active_speaker_evidence(
    utterances: list[Utterance],
    segments: list[ActiveSpeakerSegment],
    *,
    track_to_speaker: dict[str, str] | None = None,
    assignment_threshold: float = 0.45,
) -> list[Utterance]:
    attached = []
    for utterance in utterances:
        candidates = active_speaker_candidates_for_utterance(
            utterance,
            segments,
            track_to_speaker=track_to_speaker,
        )
        confidence = dict(utterance.confidence)
        flags = dict(utterance.flags)
        selected_speaker = utterance.speaker_id
        if candidates:
            top = candidates[0]
            confidence["active_speaker"] = top.score
            flags["active_speaker_top"] = top.speaker_id
            flags["active_speaker_candidates"] = [candidate.to_dict() for candidate in candidates]
            if top.score >= assignment_threshold and not top.speaker_id.startswith("track:"):
                if selected_speaker and selected_speaker != top.speaker_id:
                    flags["active_speaker_conflict"] = True
                if not selected_speaker:
                    selected_speaker = top.speaker_id
        else:
            flags["active_speaker_missing"] = True
        attached.append(
            Utterance(
                utt_id=utterance.utt_id,
                start=utterance.start,
                end=utterance.end,
                raw_text=utterance.raw_text,
                speaker_id=selected_speaker,
                speaker_name=utterance.speaker_name,
                readable_text=utterance.readable_text,
                subtitle_text=utterance.subtitle_text,
                confidence=confidence,
                flags=flags,
                words=utterance.words,
            )
        )
    return attached


def attach_active_speaker_file(
    *,
    utterances_path: str | Path,
    segments_path: str | Path,
    out_path: str | Path,
    track_map_path: str | Path | None = None,
    assignment_threshold: float = 0.45,
) -> list[Utterance]:
    utterances = [Utterance.from_dict(item) for item in read_json(utterances_path)]
    segments = load_active_speaker_segments(segments_path)
    track_to_speaker = read_json(track_map_path) if track_map_path else None
    attached = attach_active_speaker_evidence(
        utterances,
        segments,
        track_to_speaker=track_to_speaker,
        assignment_threshold=assignment_threshold,
    )
    write_json(out_path, [utterance.to_dict() for utterance in attached])
    return attached


def _active_speaker_grid(
    segments: list[ActiveSpeakerSegment],
    *,
    track_to_speaker: dict[str, str] | None = None,
    step_seconds: float = 0.1,
    threshold: float = 0.5,
) -> set[tuple[int, str]]:
    if step_seconds <= 0:
        raise ValueError("step_seconds must be > 0")
    cells: set[tuple[int, str]] = set()
    for segment in segments:
        if segment.score < threshold:
            continue
        speaker = segment.speaker_id or (track_to_speaker or {}).get(segment.track_id) or f"track:{segment.track_id}"
        start_idx = int(segment.start / step_seconds)
        end_idx = max(start_idx + 1, int(segment.end / step_seconds + 0.999999))
        for idx in range(start_idx, end_idx):
            midpoint = (idx + 0.5) * step_seconds
            if segment.start <= midpoint < segment.end:
                cells.add((idx, speaker))
    return cells


def evaluate_active_speaker_segments(
    reference_segments: list[ActiveSpeakerSegment],
    hypothesis_segments: list[ActiveSpeakerSegment],
    *,
    track_to_speaker: dict[str, str] | None = None,
    step_seconds: float = 0.1,
    threshold: float = 0.5,
) -> dict[str, Any]:
    ref = _active_speaker_grid(
        reference_segments,
        track_to_speaker=track_to_speaker,
        step_seconds=step_seconds,
        threshold=threshold,
    )
    hyp = _active_speaker_grid(
        hypothesis_segments,
        track_to_speaker=track_to_speaker,
        step_seconds=step_seconds,
        threshold=threshold,
    )
    tp = len(ref & hyp)
    fp = len(hyp - ref)
    fn = len(ref - hyp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "step_seconds": step_seconds,
        "threshold": threshold,
        "reference_cells": len(ref),
        "hypothesis_cells": len(hyp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_active_speaker_file(
    *,
    reference_path: str | Path,
    hypothesis_path: str | Path,
    out_path: str | Path,
    track_map_path: str | Path | None = None,
    step_seconds: float = 0.1,
    threshold: float = 0.5,
) -> dict[str, Any]:
    track_to_speaker = read_json(track_map_path) if track_map_path else None
    result = evaluate_active_speaker_segments(
        load_active_speaker_segments(reference_path),
        load_active_speaker_segments(hypothesis_path),
        track_to_speaker=track_to_speaker,
        step_seconds=step_seconds,
        threshold=threshold,
    )
    result["reference_path"] = str(reference_path)
    result["hypothesis_path"] = str(hypothesis_path)
    write_json(out_path, result)
    return result
