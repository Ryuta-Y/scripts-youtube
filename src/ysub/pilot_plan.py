"""Build a small-data pilot plan from an asset manifest."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .data_registry import AssetRecord, validate_asset_manifest
from .io import utc_now_iso, write_json


REFERENCE_ROLES = {"reference_transcript", "reference_subtitle", "gold_transcript", "gold_subtitle"}
VIDEO_ROLES = {"raw_video", "source_video"}
AUDIO_ROLES = {"primary_audio", "mixed_audio", "extracted_audio", "source_audio"}
ENROLLMENT_AUDIO_ROLES = {"enrollment_audio", "speaker_enrollment"}
ENROLLMENT_EMBEDDING_ROLES = {"enrollment_embedding", "speaker_embedding"}
HIGHLIGHT_ROLES = {"highlight_reference", "selective_subtitle_reference"}
ACTIVE_SPEAKER_REFERENCE_ROLES = {"active_speaker_reference", "visual_speaker_reference"}
TRACK_MAP_ROLES = {"track_map", "face_track_to_speaker"}


@dataclass(frozen=True)
class PilotSpeakerPlan:
    speaker_id: str
    enrollment_audio: list[str] = field(default_factory=list)
    enrollment_embeddings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "enrollment_audio": self.enrollment_audio,
            "enrollment_embeddings": self.enrollment_embeddings,
        }


@dataclass(frozen=True)
class PilotClipPlan:
    video_id: str
    video_assets: list[str] = field(default_factory=list)
    audio_assets: list[str] = field(default_factory=list)
    reference_assets: list[str] = field(default_factory=list)
    highlight_assets: list[str] = field(default_factory=list)
    active_speaker_reference_assets: list[str] = field(default_factory=list)
    track_map_assets: list[str] = field(default_factory=list)
    speakers: list[PilotSpeakerPlan] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "ready": self.ready,
            "video_assets": self.video_assets,
            "audio_assets": self.audio_assets,
            "reference_assets": self.reference_assets,
            "highlight_assets": self.highlight_assets,
            "active_speaker_reference_assets": self.active_speaker_reference_assets,
            "track_map_assets": self.track_map_assets,
            "speakers": [speaker.to_dict() for speaker in self.speakers],
            "issues": self.issues,
        }


def _records(manifest: dict[str, Any]) -> list[AssetRecord]:
    validate_asset_manifest(manifest, check_files=False)
    return [AssetRecord.from_dict(item) for item in manifest.get("assets", [])]


def _role(record: AssetRecord) -> str:
    return record.role or record.asset_type


def _asset_ids(records: list[AssetRecord], roles: set[str] | None = None, types: set[str] | None = None) -> list[str]:
    result = []
    for record in records:
        if roles and _role(record) not in roles:
            continue
        if types and record.asset_type not in types:
            continue
        result.append(record.asset_id)
    return sorted(result)


def _speaker_plans(records: list[AssetRecord]) -> list[PilotSpeakerPlan]:
    by_speaker: dict[str, dict[str, list[str]]] = {}
    for record in records:
        if not record.speaker_id:
            continue
        slot = by_speaker.setdefault(record.speaker_id, {"audio": [], "embedding": []})
        if _role(record) in ENROLLMENT_AUDIO_ROLES or record.asset_type == "audio":
            slot["audio"].append(record.asset_id)
        if _role(record) in ENROLLMENT_EMBEDDING_ROLES or record.asset_type == "embedding":
            slot["embedding"].append(record.asset_id)
    return [
        PilotSpeakerPlan(
            speaker_id=speaker_id,
            enrollment_audio=sorted(values["audio"]),
            enrollment_embeddings=sorted(values["embedding"]),
        )
        for speaker_id, values in sorted(by_speaker.items())
    ]


def build_pilot_plan(
    manifest: dict[str, Any],
    *,
    require_reference: bool = True,
    require_enrollment: bool = True,
    require_visual_assets: bool = False,
    max_clips: int | None = None,
) -> dict[str, Any]:
    records = _records(manifest)
    video_ids = sorted({record.video_id for record in records if record.video_id})
    if max_clips is not None:
        video_ids = video_ids[:max_clips]

    clips = []
    global_speakers = _speaker_plans([record for record in records if not record.video_id])
    for video_id in video_ids:
        clip_records = [record for record in records if record.video_id == video_id]
        combined_for_speakers = clip_records + [record for record in records if not record.video_id]
        speakers = _speaker_plans(combined_for_speakers)
        issues = []
        video_assets = _asset_ids(clip_records, VIDEO_ROLES, {"video"})
        audio_assets = _asset_ids(clip_records, AUDIO_ROLES, {"audio"})
        reference_assets = _asset_ids(clip_records, REFERENCE_ROLES, {"transcript", "subtitle"})
        highlight_assets = _asset_ids(clip_records, HIGHLIGHT_ROLES, {"annotation", "subtitle"})
        active_refs = _asset_ids(clip_records, ACTIVE_SPEAKER_REFERENCE_ROLES, {"active_speaker"})
        track_maps = _asset_ids(clip_records, TRACK_MAP_ROLES, {"track_map"})
        if not video_assets and not audio_assets:
            issues.append("missing_video_or_audio")
        if require_reference and not reference_assets:
            issues.append("missing_reference_transcript_or_subtitle")
        if require_enrollment:
            if not speakers:
                issues.append("missing_speaker_profiles")
            for speaker in speakers:
                if not speaker.enrollment_audio and not speaker.enrollment_embeddings:
                    issues.append(f"missing_enrollment_for_{speaker.speaker_id}")
        if require_visual_assets and not active_refs:
            issues.append("missing_active_speaker_reference")
        if require_visual_assets and not track_maps:
            issues.append("missing_track_map")
        clips.append(
            PilotClipPlan(
                video_id=video_id,
                video_assets=video_assets,
                audio_assets=audio_assets,
                reference_assets=reference_assets,
                highlight_assets=highlight_assets,
                active_speaker_reference_assets=active_refs,
                track_map_assets=track_maps,
                speakers=speakers,
                issues=sorted(set(issues)),
            )
        )
    return {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset_id": manifest.get("dataset_id"),
        "settings": {
            "require_reference": require_reference,
            "require_enrollment": require_enrollment,
            "require_visual_assets": require_visual_assets,
            "max_clips": max_clips,
        },
        "global_speakers": [speaker.to_dict() for speaker in global_speakers],
        "clip_count": len(clips),
        "ready_clip_count": sum(1 for clip in clips if clip.ready),
        "clips": [clip.to_dict() for clip in clips],
    }


def write_pilot_plan(
    manifest: dict[str, Any],
    out_path: str | Path,
    *,
    markdown_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    plan = build_pilot_plan(manifest, **kwargs)
    write_json(out_path, plan)
    if markdown_path:
        Path(markdown_path).write_text(pilot_plan_to_markdown(plan), encoding="utf-8")
    return plan


def pilot_plan_to_markdown(plan: dict[str, Any]) -> str:
    lines = [
        f"# Pilot Plan: {plan.get('dataset_id')}",
        "",
        f"- clip_count: {plan.get('clip_count', 0)}",
        f"- ready_clip_count: {plan.get('ready_clip_count', 0)}",
        "",
        "| video_id | ready | videos | audio | references | speakers | issues |",
        "|---|---|---|---|---|---|---|",
    ]
    for clip in plan.get("clips", []):
        speakers = ",".join(speaker["speaker_id"] for speaker in clip.get("speakers", []))
        lines.append(
            "| "
            + " | ".join(
                [
                    clip.get("video_id", ""),
                    str(clip.get("ready", False)),
                    ",".join(clip.get("video_assets", [])),
                    ",".join(clip.get("audio_assets", [])),
                    ",".join(clip.get("reference_assets", [])),
                    speakers,
                    ",".join(clip.get("issues", [])),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
