"""Asset registry for small and medium research datasets.

The registry references files in Google Drive or local storage without copying
them. It is meant to make pre-large-data experiments reproducible: every video,
enrollment sample, reference transcript, model output, and sidecar label file
gets a stable JSON record.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import read_json, sha256_file, utc_now_iso, write_json


ASSET_TYPES = {
    "video",
    "audio",
    "transcript",
    "subtitle",
    "embedding",
    "active_speaker",
    "track_map",
    "annotation",
    "model_output",
    "other",
}


def _safe_id(value: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")
    return safe or "asset"


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    asset_type: str
    path: str
    role: str | None = None
    video_id: str | None = None
    speaker_id: str | None = None
    language: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    exists: bool = True
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssetRecord":
        return cls(
            asset_id=str(data["asset_id"]),
            asset_type=str(data["asset_type"]),
            path=str(data["path"]),
            role=data.get("role"),
            video_id=data.get("video_id"),
            speaker_id=data.get("speaker_id"),
            language=data.get("language"),
            sha256=data.get("sha256"),
            size_bytes=data.get("size_bytes"),
            exists=bool(data.get("exists", True)),
            created_at=str(data.get("created_at", utc_now_iso())),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "asset_type": self.asset_type,
            "path": self.path,
            "role": self.role,
            "video_id": self.video_id,
            "speaker_id": self.speaker_id,
            "language": self.language,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "exists": self.exists,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


def register_asset(
    path: str | Path,
    *,
    asset_type: str,
    asset_id: str | None = None,
    role: str | None = None,
    video_id: str | None = None,
    speaker_id: str | None = None,
    language: str | None = None,
    metadata: dict[str, Any] | None = None,
    hash_file: bool = True,
    require_exists: bool = True,
) -> AssetRecord:
    if asset_type not in ASSET_TYPES:
        raise ValueError(f"unsupported asset_type: {asset_type}")
    resolved = Path(path).expanduser().resolve()
    exists = resolved.exists()
    if require_exists and not exists:
        raise FileNotFoundError(resolved)
    digest = sha256_file(resolved) if hash_file and exists and resolved.is_file() else None
    size = resolved.stat().st_size if exists and resolved.is_file() else None
    inferred_id = f"{asset_type}_{_safe_id(resolved.stem)}"
    return AssetRecord(
        asset_id=asset_id or inferred_id,
        asset_type=asset_type,
        path=str(resolved),
        role=role,
        video_id=video_id,
        speaker_id=speaker_id,
        language=language,
        sha256=digest,
        size_bytes=size,
        exists=exists,
        metadata=dict(metadata or {}),
    )


def empty_asset_manifest(*, dataset_id: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "dataset_id": dataset_id,
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "assets": [],
        "metadata": dict(metadata or {}),
    }


def load_asset_manifest(path: str | Path, *, dataset_id: str | None = None) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return empty_asset_manifest(dataset_id=dataset_id or manifest_path.stem)
    data = read_json(manifest_path)
    validate_asset_manifest(data, check_files=False)
    return data


def save_asset_manifest(path: str | Path, manifest: dict[str, Any], *, check_files: bool = False) -> Path:
    validate_asset_manifest(manifest, check_files=check_files)
    manifest["updated_at"] = utc_now_iso()
    return write_json(path, manifest)


def add_asset_record(manifest: dict[str, Any], record: AssetRecord, *, replace: bool = True) -> dict[str, Any]:
    validate_asset_manifest(manifest, check_files=False)
    existing = [item for item in manifest.get("assets", []) if item.get("asset_id") == record.asset_id]
    if existing and not replace:
        raise ValueError(f"duplicate asset_id: {record.asset_id}")
    manifest["assets"] = [
        item for item in manifest.get("assets", []) if item.get("asset_id") != record.asset_id
    ] + [record.to_dict()]
    manifest["updated_at"] = utc_now_iso()
    return manifest


def validate_asset_manifest(manifest: dict[str, Any], *, check_files: bool = True) -> None:
    if manifest.get("schema_version") != "1.0":
        raise ValueError("asset manifest schema_version must be '1.0'")
    if not manifest.get("dataset_id"):
        raise ValueError("asset manifest dataset_id is required")
    seen = set()
    for raw in manifest.get("assets", []):
        record = AssetRecord.from_dict(raw)
        if record.asset_id in seen:
            raise ValueError(f"duplicate asset_id: {record.asset_id}")
        seen.add(record.asset_id)
        if record.asset_type not in ASSET_TYPES:
            raise ValueError(f"unsupported asset_type: {record.asset_type}")
        if check_files and not Path(record.path).exists():
            raise FileNotFoundError(record.path)


def summarize_asset_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    validate_asset_manifest(manifest, check_files=False)
    counts: dict[str, int] = {}
    by_role: dict[str, int] = {}
    by_video: dict[str, int] = {}
    by_speaker: dict[str, int] = {}
    missing = []
    for raw in manifest.get("assets", []):
        record = AssetRecord.from_dict(raw)
        counts[record.asset_type] = counts.get(record.asset_type, 0) + 1
        if record.role:
            by_role[record.role] = by_role.get(record.role, 0) + 1
        if record.video_id:
            by_video[record.video_id] = by_video.get(record.video_id, 0) + 1
        if record.speaker_id:
            by_speaker[record.speaker_id] = by_speaker.get(record.speaker_id, 0) + 1
        if not record.exists or not Path(record.path).exists():
            missing.append(record.asset_id)
    return {
        "dataset_id": manifest["dataset_id"],
        "asset_count": len(manifest.get("assets", [])),
        "counts_by_type": counts,
        "counts_by_role": by_role,
        "counts_by_video": by_video,
        "counts_by_speaker": by_speaker,
        "missing_asset_ids": missing,
    }


def asset_manifest_to_markdown(manifest: dict[str, Any]) -> str:
    summary = summarize_asset_manifest(manifest)
    lines = [
        f"# Asset Manifest: {summary['dataset_id']}",
        "",
        f"- asset_count: {summary['asset_count']}",
        f"- missing_asset_ids: {', '.join(summary['missing_asset_ids']) if summary['missing_asset_ids'] else 'none'}",
        "",
        "## Counts By Type",
        "",
    ]
    for key, value in sorted(summary["counts_by_type"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Assets", "", "| asset_id | type | role | video | speaker | exists | path |", "|---|---|---|---|---|---|---|"])
    for raw in manifest.get("assets", []):
        record = AssetRecord.from_dict(raw)
        lines.append(
            "| "
            + " | ".join(
                [
                    record.asset_id,
                    record.asset_type,
                    record.role or "",
                    record.video_id or "",
                    record.speaker_id or "",
                    str(record.exists and Path(record.path).exists()),
                    f"`{record.path}`",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
