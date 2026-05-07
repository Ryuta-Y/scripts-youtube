"""Input manifest creation and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .exceptions import SchemaError
from .io import sha256_file, utc_now_iso, write_json
from .schemas import SpeakerProfile, VideoItem


def build_manifest(
    *,
    videos: list[str | Path],
    speakers: list[SpeakerProfile] | None = None,
    language: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    items = []
    for idx, video_path in enumerate(videos, start=1):
        path = Path(video_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        video_id = path.stem or f"video_{idx:03d}"
        items.append(
            VideoItem(
                video_id=video_id,
                source_path=str(path),
                language=language,
                sha256=sha256_file(path),
            ).to_dict()
        )
    return {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "videos": items,
        "speakers": [speaker.to_dict() for speaker in (speakers or [])],
        "metadata": metadata or {},
    }


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema_version") != "1.0":
        raise SchemaError("manifest.schema_version must be '1.0'")
    videos = manifest.get("videos")
    if not isinstance(videos, list) or not videos:
        raise SchemaError("manifest.videos must be a non-empty list")
    for item in videos:
        video = VideoItem.from_dict(item)
        path = Path(video.source_path)
        if not path.exists():
            raise SchemaError(f"video source does not exist: {video.source_path}")
    for speaker in manifest.get("speakers", []):
        profile = SpeakerProfile.from_dict(speaker)
        for audio in profile.enrollment_audio:
            if not Path(audio).exists():
                raise SchemaError(f"enrollment audio does not exist: {audio}")


def save_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    validate_manifest(manifest)
    return write_json(path, manifest)
