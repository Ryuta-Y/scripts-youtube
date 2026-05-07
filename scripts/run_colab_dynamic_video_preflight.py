"""Preflight for the dynamic-video Colab research stage.

This script intentionally does not download large datasets or run heavy models.
It verifies the Drive layout, writes research status files, initializes the
dynamic clip registry if needed, and records which later stages are ready or
still intentionally unimplemented.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def ensure_dirs(project_root: Path, dynamic_root: Path) -> None:
    for path in [
        dynamic_root / "raw",
        dynamic_root / "references",
        dynamic_root / "annotations",
        dynamic_root / "enrollment",
        dynamic_root / "manifests",
        project_root / "02_work",
        project_root / "03_runs",
        project_root / "05_results" / "dynamic_video_pilot",
        project_root / "06_reports" / "dynamic_video_pilot",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def import_ysub(code_root: Path) -> None:
    src_path = code_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))


def write_dynamic_preflight(
    *,
    project_root: Path,
    code_root: Path,
    dynamic_root: Path,
    registry_path: Path,
    hf_token_env: str,
) -> dict[str, Any]:
    ensure_dirs(project_root, dynamic_root)
    status_path = project_root / "05_results" / "dynamic_video_pilot" / "dynamic_video_preflight_status.json"
    initial_checks = {
        "project_root_exists": project_root.exists(),
        "code_root_exists": code_root.exists(),
        "ysub_cli_exists": (code_root / "src" / "ysub" / "cli.py").exists(),
        "dynamic_root_exists": dynamic_root.exists(),
        "registry_exists": registry_path.exists(),
        "hf_token_present": bool(os.environ.get(hf_token_env)),
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
    }
    if not initial_checks["ysub_cli_exists"]:
        status = {
            "success": False,
            "stage": "dynamic_video_preflight",
            "message": "blocking issues found",
            "project_root": str(project_root),
            "code_root": str(code_root),
            "dynamic_root": str(dynamic_root),
            "registry": str(registry_path),
            "checks": initial_checks,
            "blocking_issues": ["CODE_ROOT is wrong or code is missing."],
            "status_path": str(status_path),
        }
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return status

    import_ysub(code_root)

    from ysub.dataset_inventory import inventory_to_markdown, load_inventory, write_default_inventory
    from ysub.dynamic_clip_registry import (
        clip_registry_to_markdown,
        load_clip_registry,
        save_clip_registry,
        summarize_clip_registry,
    )
    from ysub.io import write_json

    inventory_json = project_root / "06_reports" / "dynamic_video_pilot" / "dataset_inventory.json"
    inventory_md = project_root / "06_reports" / "dynamic_video_pilot" / "dataset_inventory.md"
    write_default_inventory(inventory_json)
    inventory_md.write_text(inventory_to_markdown(load_inventory(inventory_json)), encoding="utf-8")

    registry = load_clip_registry(registry_path, project_id="dynamic_video_pilot")
    save_clip_registry(registry_path, registry, check_files=False)
    summary = summarize_clip_registry(registry)
    summary_path = dynamic_root / "manifests" / "dynamic_clip_summary.json"
    registry_md = dynamic_root / "manifests" / "dynamic_clip_registry.md"
    write_json(summary_path, summary)
    registry_md.write_text(clip_registry_to_markdown(registry), encoding="utf-8")

    checks = {
        "project_root_exists": project_root.exists(),
        "code_root_exists": code_root.exists(),
        "ysub_cli_exists": (code_root / "src" / "ysub" / "cli.py").exists(),
        "dynamic_root_exists": dynamic_root.exists(),
        "registry_exists": registry_path.exists(),
        "hf_token_present": bool(os.environ.get(hf_token_env)),
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
    }
    blocking_issues = []
    if not checks["ysub_cli_exists"]:
        blocking_issues.append("CODE_ROOT is wrong or code is missing.")

    status = {
        "success": not blocking_issues,
        "stage": "dynamic_video_preflight",
        "message": "dynamic-video preflight completed" if not blocking_issues else "blocking issues found",
        "project_root": str(project_root),
        "code_root": str(code_root),
        "dynamic_root": str(dynamic_root),
        "registry": str(registry_path),
        "registry_summary": str(summary_path),
        "registry_markdown": str(registry_md),
        "dataset_inventory": str(inventory_json),
        "dataset_inventory_markdown": str(inventory_md),
        "checks": checks,
        "blocking_issues": blocking_issues,
        "implemented_now": [
            "dynamic clip registry",
            "SRT/VTT reference subtitle import",
            "VLM video-window planning and ffmpeg extraction",
            "dataset inventory and research status outputs",
            "small-pilot download orchestration for supported public datasets",
            "dynamic B0-B7 experiment orchestration is handled by notebook 05",
        ],
        "not_yet_integrated": [
            "access-specific downloaders for restricted corpora without public URLs",
            "locked WeSep recipe command for every Colab environment",
            "strong cross-clip leaderboard beyond the current small pilot",
        ],
        "security_notes": [
            f"{hf_token_env} is checked only for presence and is never written to logs.",
        ],
    }
    write_json(status_path, status)
    status["status_path"] = str(status_path)
    write_json(status_path, status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/content/drive/MyDrive/research/youtube_speaker_subtitle")
    parser.add_argument("--code-root")
    parser.add_argument("--dynamic-root")
    parser.add_argument("--registry")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--soft-fail", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    code_root = Path(args.code_root) if args.code_root else project_root / "code" / "youtube_subtitle_pipeline"
    dynamic_root = Path(args.dynamic_root) if args.dynamic_root else project_root / "01_data" / "dynamic_video_pilot"
    registry_path = Path(args.registry) if args.registry else dynamic_root / "manifests" / "dynamic_clip_registry.json"

    try:
        status = write_dynamic_preflight(
            project_root=project_root,
            code_root=code_root,
            dynamic_root=dynamic_root,
            registry_path=registry_path,
            hf_token_env=args.hf_token_env,
        )
    except Exception as exc:
        status = {
            "success": False,
            "stage": "dynamic_video_preflight",
            "message": str(exc),
            "error_type": type(exc).__name__,
        }
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0 if args.soft_fail else 1

    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if status["success"] or args.soft_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
