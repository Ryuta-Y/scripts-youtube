"""Create a traceable result pack index for reports and handoff."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import ensure_dir, read_json, sha256_file, utc_now_iso, write_json


@dataclass(frozen=True)
class ArtifactEntry:
    label: str
    path: str
    kind: str = "artifact"
    required: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_arg(cls, value: str) -> "ArtifactEntry":
        if "=" in value:
            label, path = value.split("=", 1)
        else:
            p = Path(value)
            label, path = p.stem, value
        return cls(label=label, path=path)

    def to_index(self, *, hash_file: bool = True) -> dict[str, Any]:
        path = Path(self.path).expanduser().resolve()
        exists = path.exists()
        entry = {
            "label": self.label,
            "kind": self.kind,
            "path": str(path),
            "exists": exists,
            "required": self.required,
            "metadata": self.metadata,
        }
        if exists and path.is_file():
            entry["size_bytes"] = path.stat().st_size
            if hash_file:
                entry["sha256"] = sha256_file(path)
        return entry


def build_result_pack(
    *,
    pack_name: str,
    artifacts: list[ArtifactEntry],
    out_dir: str | Path,
    asset_manifest_path: str | Path | None = None,
    quality_gate_path: str | Path | None = None,
    notes: str = "",
    hash_files: bool = True,
) -> dict[str, Any]:
    out = ensure_dir(out_dir)
    entries = [artifact.to_index(hash_file=hash_files) for artifact in artifacts]
    missing_required = [entry["label"] for entry in entries if entry["required"] and not entry["exists"]]
    pack = {
        "schema_version": "1.0",
        "pack_name": pack_name,
        "created_at": utc_now_iso(),
        "out_dir": str(out),
        "notes": notes,
        "artifacts": entries,
        "missing_required": missing_required,
    }
    if asset_manifest_path:
        pack["asset_manifest_path"] = str(Path(asset_manifest_path).expanduser().resolve())
    if quality_gate_path:
        pack["quality_gate_path"] = str(Path(quality_gate_path).expanduser().resolve())
        if Path(quality_gate_path).exists():
            gate = read_json(quality_gate_path)
            pack["quality_gate_passed"] = gate.get("passed")
            pack["quality_gate_required_failure_count"] = gate.get("required_failure_count")
    return pack


def write_result_pack(
    *,
    pack_name: str,
    artifacts: list[ArtifactEntry],
    out_dir: str | Path,
    asset_manifest_path: str | Path | None = None,
    quality_gate_path: str | Path | None = None,
    notes: str = "",
    hash_files: bool = True,
) -> dict[str, Any]:
    pack = build_result_pack(
        pack_name=pack_name,
        artifacts=artifacts,
        out_dir=out_dir,
        asset_manifest_path=asset_manifest_path,
        quality_gate_path=quality_gate_path,
        notes=notes,
        hash_files=hash_files,
    )
    out = ensure_dir(out_dir)
    write_json(out / "result_pack_index.json", pack)
    (out / "result_pack_index.md").write_text(result_pack_to_markdown(pack), encoding="utf-8")
    return pack


def result_pack_to_markdown(pack: dict[str, Any]) -> str:
    lines = [
        f"# Result Pack: {pack.get('pack_name')}",
        "",
        f"- created_at: {pack.get('created_at')}",
        f"- missing_required: {', '.join(pack.get('missing_required', [])) if pack.get('missing_required') else 'none'}",
    ]
    if "quality_gate_passed" in pack:
        lines.append(f"- quality_gate_passed: {pack.get('quality_gate_passed')}")
    if pack.get("notes"):
        lines.extend(["", "## Notes", "", str(pack["notes"])])
    lines.extend(["", "## Artifacts", "", "| label | kind | exists | required | path | sha256 |", "|---|---|---|---|---|---|"])
    for entry in pack.get("artifacts", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(entry.get("label", "")),
                    str(entry.get("kind", "")),
                    str(entry.get("exists", False)),
                    str(entry.get("required", True)),
                    f"`{entry.get('path', '')}`",
                    str(entry.get("sha256", "")),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
