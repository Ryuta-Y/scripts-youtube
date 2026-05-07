"""Typed JSON schemas used across the research pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .exceptions import SchemaError


JsonDict = dict[str, Any]


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise SchemaError(f"{name} must be a number, got bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{name} must be a number") from exc
    return result


def _as_str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise SchemaError(f"{name} must be a string")
    if not allow_empty and not value:
        raise SchemaError(f"{name} must not be empty")
    return value


def _validate_time_range(start: float, end: float, label: str) -> None:
    if start < 0:
        raise SchemaError(f"{label}.start must be >= 0")
    if end < start:
        raise SchemaError(f"{label}.end must be >= start")


@dataclass(frozen=True)
class SpeakerCandidate:
    speaker_id: str
    score: float
    source: str = "unknown"

    @classmethod
    def from_dict(cls, data: JsonDict) -> "SpeakerCandidate":
        score = _as_float(data.get("score", 0.0), "speaker_candidate.score")
        return cls(
            speaker_id=_as_str(data.get("speaker_id"), "speaker_candidate.speaker_id"),
            score=score,
            source=_as_str(data.get("source", "unknown"), "speaker_candidate.source"),
        )

    def to_dict(self) -> JsonDict:
        return {"speaker_id": self.speaker_id, "score": self.score, "source": self.source}


@dataclass(frozen=True)
class WordToken:
    word: str
    start: float
    end: float
    asr_confidence: float | None = None
    speaker_candidates: list[SpeakerCandidate] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: JsonDict) -> "WordToken":
        word = data.get("word", data.get("text"))
        start = _as_float(data.get("start"), "word.start")
        end = _as_float(data.get("end"), "word.end")
        _validate_time_range(start, end, "word")
        conf = data.get("asr_confidence", data.get("confidence"))
        candidates = [
            SpeakerCandidate.from_dict(item)
            for item in data.get("speaker_candidates", [])
        ]
        return cls(
            word=_as_str(word, "word.word"),
            start=start,
            end=end,
            asr_confidence=None if conf is None else _as_float(conf, "word.asr_confidence"),
            speaker_candidates=candidates,
        )

    def to_dict(self) -> JsonDict:
        return {
            "word": self.word,
            "start": self.start,
            "end": self.end,
            "asr_confidence": self.asr_confidence,
            "speaker_candidates": [item.to_dict() for item in self.speaker_candidates],
        }


@dataclass(frozen=True)
class SpeakerTurn:
    speaker_id: str
    start: float
    end: float
    confidence: float | None = None
    overlap: bool = False
    source: str = "diarization"

    @classmethod
    def from_dict(cls, data: JsonDict) -> "SpeakerTurn":
        start = _as_float(data.get("start"), "speaker_turn.start")
        end = _as_float(data.get("end"), "speaker_turn.end")
        _validate_time_range(start, end, "speaker_turn")
        conf = data.get("confidence")
        return cls(
            speaker_id=_as_str(data.get("speaker_id", data.get("speaker")), "speaker_turn.speaker_id"),
            start=start,
            end=end,
            confidence=None if conf is None else _as_float(conf, "speaker_turn.confidence"),
            overlap=bool(data.get("overlap", False)),
            source=_as_str(data.get("source", "diarization"), "speaker_turn.source"),
        )

    def to_dict(self) -> JsonDict:
        return {
            "speaker_id": self.speaker_id,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "overlap": self.overlap,
            "source": self.source,
        }


@dataclass(frozen=True)
class SpeakerProfile:
    speaker_id: str
    display_name: str
    language: str | None = None
    enrollment_audio: list[str] = field(default_factory=list)
    embedding_path: str | None = None
    metadata: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: JsonDict) -> "SpeakerProfile":
        return cls(
            speaker_id=_as_str(data.get("speaker_id"), "speaker_profile.speaker_id"),
            display_name=_as_str(data.get("display_name", data.get("name")), "speaker_profile.display_name"),
            language=data.get("language"),
            enrollment_audio=[str(item) for item in data.get("enrollment_audio", [])],
            embedding_path=data.get("embedding_path"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> JsonDict:
        return {
            "speaker_id": self.speaker_id,
            "display_name": self.display_name,
            "language": self.language,
            "enrollment_audio": self.enrollment_audio,
            "embedding_path": self.embedding_path,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class VideoItem:
    video_id: str
    source_path: str
    language: str | None = None
    duration: float | None = None
    sha256: str | None = None
    metadata: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: JsonDict) -> "VideoItem":
        duration = data.get("duration")
        return cls(
            video_id=_as_str(data.get("video_id"), "video.video_id"),
            source_path=_as_str(data.get("source_path", data.get("path")), "video.source_path"),
            language=data.get("language"),
            duration=None if duration is None else _as_float(duration, "video.duration"),
            sha256=data.get("sha256"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> JsonDict:
        return {
            "video_id": self.video_id,
            "source_path": self.source_path,
            "language": self.language,
            "duration": self.duration,
            "sha256": self.sha256,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class Utterance:
    utt_id: str
    start: float
    end: float
    raw_text: str
    speaker_id: str | None = None
    speaker_name: str | None = None
    readable_text: str | None = None
    subtitle_text: str | None = None
    confidence: JsonDict = field(default_factory=dict)
    flags: JsonDict = field(default_factory=dict)
    words: list[WordToken] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: JsonDict) -> "Utterance":
        start = _as_float(data.get("start"), "utterance.start")
        end = _as_float(data.get("end"), "utterance.end")
        _validate_time_range(start, end, "utterance")
        return cls(
            utt_id=_as_str(data.get("utt_id"), "utterance.utt_id"),
            start=start,
            end=end,
            raw_text=_as_str(data.get("raw_text", data.get("text", "")), "utterance.raw_text", allow_empty=True),
            speaker_id=data.get("speaker_id"),
            speaker_name=data.get("speaker_name"),
            readable_text=data.get("readable_text"),
            subtitle_text=data.get("subtitle_text"),
            confidence=dict(data.get("confidence", {})),
            flags=dict(data.get("flags", {})),
            words=[WordToken.from_dict(item) for item in data.get("words", [])],
        )

    def to_dict(self) -> JsonDict:
        return {
            "utt_id": self.utt_id,
            "start": self.start,
            "end": self.end,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "raw_text": self.raw_text,
            "readable_text": self.readable_text,
            "subtitle_text": self.subtitle_text,
            "confidence": self.confidence,
            "flags": self.flags,
            "words": [word.to_dict() for word in self.words],
        }


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    candidate_type: str
    source: str
    model_name: str
    payload_path: str
    score: float | None = None
    run_id: str | None = None
    metadata: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: JsonDict) -> "Candidate":
        score = data.get("score")
        return cls(
            candidate_id=_as_str(data.get("candidate_id"), "candidate.candidate_id"),
            candidate_type=_as_str(data.get("candidate_type", data.get("type")), "candidate.candidate_type"),
            source=_as_str(data.get("source"), "candidate.source"),
            model_name=_as_str(data.get("model_name"), "candidate.model_name"),
            payload_path=_as_str(data.get("payload_path"), "candidate.payload_path"),
            score=None if score is None else _as_float(score, "candidate.score"),
            run_id=data.get("run_id"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> JsonDict:
        return {
            "candidate_id": self.candidate_id,
            "candidate_type": self.candidate_type,
            "source": self.source,
            "model_name": self.model_name,
            "payload_path": self.payload_path,
            "score": self.score,
            "run_id": self.run_id,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class Decision:
    item_id: str
    selected_candidate: str | None
    needs_review: bool
    rationale: str
    rejected_candidates: list[str] = field(default_factory=list)
    evidence: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: JsonDict) -> "Decision":
        return cls(
            item_id=_as_str(data.get("item_id"), "decision.item_id"),
            selected_candidate=data.get("selected_candidate"),
            needs_review=bool(data.get("needs_review", False)),
            rationale=_as_str(data.get("rationale", ""), "decision.rationale", allow_empty=True),
            rejected_candidates=[str(item) for item in data.get("rejected_candidates", [])],
            evidence=dict(data.get("evidence", {})),
        )

    def to_dict(self) -> JsonDict:
        return {
            "item_id": self.item_id,
            "selected_candidate": self.selected_candidate,
            "needs_review": self.needs_review,
            "rationale": self.rationale,
            "rejected_candidates": self.rejected_candidates,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class ServiceUsage:
    service_name: str
    model_name: str
    api_region: str | None = None
    free_quota_status: str | None = None
    estimated_cost_usd: float | None = None
    terms_checked_at: str | None = None
    privacy_allowed: bool = False
    metadata: JsonDict = field(default_factory=dict)

    def to_dict(self) -> JsonDict:
        return {
            "service_name": self.service_name,
            "model_name": self.model_name,
            "api_region": self.api_region,
            "free_quota_status": self.free_quota_status,
            "estimated_cost_usd": self.estimated_cost_usd,
            "terms_checked_at": self.terms_checked_at,
            "privacy_allowed": self.privacy_allowed,
            "metadata": self.metadata,
        }


def load_words(data: list[JsonDict]) -> list[WordToken]:
    return [WordToken.from_dict(item) for item in data]


def load_turns(data: list[JsonDict]) -> list[SpeakerTurn]:
    return [SpeakerTurn.from_dict(item) for item in data]


def relative_payload_path(path: str | Path, root: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(Path(root)))
    except ValueError:
        return str(p)
