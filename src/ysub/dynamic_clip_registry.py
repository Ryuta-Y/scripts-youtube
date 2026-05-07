"""Common clip registry for heterogeneous dynamic-video datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .exceptions import SchemaError
from .io import read_json, utc_now_iso, write_json


@dataclass(frozen=True)
class DynamicClipRecord:
    clip_id: str
    dataset_id: str
    language: str | None = None
    video_path: str | None = None
    audio_path: str | None = None
    reference_utterances_path: str | None = None
    reference_subtitle_path: str | None = None
    reference_transcript_path: str | None = None
    speaker_labels_path: str | None = None
    active_speaker_path: str | None = None
    enrollment_dir: str | None = None
    clean_sources_dir: str | None = None
    difficulty: str | None = None
    domain: str | None = None
    license: str | None = None
    source_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DynamicClipRecord":
        if not data.get("clip_id"):
            raise SchemaError("dynamic clip requires clip_id")
        if not data.get("dataset_id"):
            raise SchemaError("dynamic clip requires dataset_id")
        return cls(
            clip_id=str(data["clip_id"]),
            dataset_id=str(data["dataset_id"]),
            language=data.get("language"),
            video_path=data.get("video_path"),
            audio_path=data.get("audio_path"),
            reference_utterances_path=data.get("reference_utterances_path"),
            reference_subtitle_path=data.get("reference_subtitle_path"),
            reference_transcript_path=data.get("reference_transcript_path"),
            speaker_labels_path=data.get("speaker_labels_path"),
            active_speaker_path=data.get("active_speaker_path"),
            enrollment_dir=data.get("enrollment_dir"),
            clean_sources_dir=data.get("clean_sources_dir"),
            difficulty=data.get("difficulty"),
            domain=data.get("domain"),
            license=data.get("license"),
            source_url=data.get("source_url"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "dataset_id": self.dataset_id,
            "language": self.language,
            "video_path": self.video_path,
            "audio_path": self.audio_path,
            "reference_utterances_path": self.reference_utterances_path,
            "reference_subtitle_path": self.reference_subtitle_path,
            "reference_transcript_path": self.reference_transcript_path,
            "speaker_labels_path": self.speaker_labels_path,
            "active_speaker_path": self.active_speaker_path,
            "enrollment_dir": self.enrollment_dir,
            "clean_sources_dir": self.clean_sources_dir,
            "difficulty": self.difficulty,
            "domain": self.domain,
            "license": self.license,
            "source_url": self.source_url,
            "metadata": self.metadata,
        }


def empty_clip_registry(*, project_id: str = "dynamic_video_pilot", metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "project_id": project_id,
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "clips": [],
        "metadata": dict(metadata or {}),
    }


def validate_clip_registry(data: dict[str, Any], *, check_files: bool = False) -> list[DynamicClipRecord]:
    if data.get("schema_version") != "1.0":
        raise SchemaError("clip registry schema_version must be '1.0'")
    clips = [DynamicClipRecord.from_dict(item) for item in data.get("clips", [])]
    ids = [clip.clip_id for clip in clips]
    if len(ids) != len(set(ids)):
        raise SchemaError("clip_id values must be unique")
    if check_files:
        for clip in clips:
            for label, value in clip.to_dict().items():
                if label.endswith("_path") and value and not Path(value).exists():
                    raise FileNotFoundError(f"{label} does not exist for {clip.clip_id}: {value}")
                if label.endswith("_dir") and value and not Path(value).exists():
                    raise FileNotFoundError(f"{label} does not exist for {clip.clip_id}: {value}")
    return clips


def load_clip_registry(path: str | Path, *, project_id: str = "dynamic_video_pilot") -> dict[str, Any]:
    registry_path = Path(path)
    if not registry_path.exists():
        return empty_clip_registry(project_id=project_id)
    data = read_json(registry_path)
    validate_clip_registry(data, check_files=False)
    return data


def save_clip_registry(path: str | Path, registry: dict[str, Any], *, check_files: bool = False) -> Path:
    validate_clip_registry(registry, check_files=check_files)
    registry["updated_at"] = utc_now_iso()
    return write_json(path, registry)


def add_clip_record(registry: dict[str, Any], record: DynamicClipRecord, *, replace: bool = True) -> dict[str, Any]:
    validate_clip_registry(registry, check_files=False)
    existing = [item for item in registry.get("clips", []) if item.get("clip_id") == record.clip_id]
    if existing and not replace:
        raise ValueError(f"duplicate clip_id: {record.clip_id}")
    registry["clips"] = [
        item for item in registry.get("clips", []) if item.get("clip_id") != record.clip_id
    ] + [record.to_dict()]
    registry["updated_at"] = utc_now_iso()
    return registry


def summarize_clip_registry(registry: dict[str, Any]) -> dict[str, Any]:
    clips = validate_clip_registry(registry, check_files=False)
    by_dataset: dict[str, int] = {}
    by_language: dict[str, int] = {}
    by_domain: dict[str, int] = {}
    readiness = {
        "has_video": 0,
        "has_audio": 0,
        "has_reference": 0,
        "has_speaker_labels": 0,
        "has_active_speaker": 0,
        "has_clean_sources": 0,
        "has_enrollment": 0,
    }
    for clip in clips:
        by_dataset[clip.dataset_id] = by_dataset.get(clip.dataset_id, 0) + 1
        if clip.language:
            by_language[clip.language] = by_language.get(clip.language, 0) + 1
        if clip.domain:
            by_domain[clip.domain] = by_domain.get(clip.domain, 0) + 1
        if clip.video_path:
            readiness["has_video"] += 1
        if clip.audio_path:
            readiness["has_audio"] += 1
        if clip.reference_utterances_path or clip.reference_subtitle_path or clip.reference_transcript_path:
            readiness["has_reference"] += 1
        if clip.speaker_labels_path:
            readiness["has_speaker_labels"] += 1
        if clip.active_speaker_path:
            readiness["has_active_speaker"] += 1
        if clip.clean_sources_dir:
            readiness["has_clean_sources"] += 1
        if clip.enrollment_dir:
            readiness["has_enrollment"] += 1
    return {
        "project_id": registry.get("project_id"),
        "clip_count": len(clips),
        "counts_by_dataset": by_dataset,
        "counts_by_language": by_language,
        "counts_by_domain": by_domain,
        "readiness": readiness,
    }


def clip_registry_to_markdown(registry: dict[str, Any]) -> str:
    summary = summarize_clip_registry(registry)
    lines = [
        f"# Dynamic Clip Registry: {summary['project_id']}",
        "",
        f"- clip_count: {summary['clip_count']}",
        "",
        "## Readiness",
        "",
    ]
    for key, value in sorted(summary["readiness"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Clips",
            "",
            "| clip | dataset | lang | domain | video | audio | reference | speaker | active | clean |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for clip in validate_clip_registry(registry, check_files=False):
        has_reference = bool(clip.reference_utterances_path or clip.reference_subtitle_path or clip.reference_transcript_path)
        lines.append(
            "| "
            + " | ".join(
                [
                    clip.clip_id,
                    clip.dataset_id,
                    clip.language or "",
                    clip.domain or "",
                    "yes" if clip.video_path else "no",
                    "yes" if clip.audio_path else "no",
                    "yes" if has_reference else "no",
                    "yes" if clip.speaker_labels_path else "no",
                    "yes" if clip.active_speaker_path else "no",
                    "yes" if clip.clean_sources_dir else "no",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
