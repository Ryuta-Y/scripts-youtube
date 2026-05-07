"""Run the AMI small pilot end-to-end in Colab.

This script is the orchestration layer used by the all-cells Colab notebook.
It keeps every output in the same research layout used by the rest of the
project: asset manifest, pilot plan, work files, metrics, subtitles, quality
gate, and result pack.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path


class PilotRunError(RuntimeError):
    """Raised when one pilot stage fails with a logged command."""

    def __init__(self, stage: str, message: str):
        super().__init__(f"[{stage}] {message}")
        self.stage = stage


def append_log(log_path: Path, text: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(text)
        if not text.endswith("\n"):
            fh.write("\n")


def run_command(
    command: list[str],
    *,
    env: dict[str, str],
    log_path: Path,
    stage: str,
    cwd: str | Path | None = None,
) -> None:
    header = "\n" + "=" * 80 + f"\nSTAGE: {stage}\n$ " + " ".join(command) + "\n"
    print(header, flush=True)
    append_log(log_path, header)
    process = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if process.stdout:
        print(process.stdout, flush=True)
        append_log(log_path, process.stdout)
    append_log(log_path, f"RETURN_CODE: {process.returncode}\n")
    if process.returncode != 0:
        raise PilotRunError(stage, f"command failed with return code {process.returncode}. Full log: {log_path}")


def gpu_name() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return names[0] if names else None


def choose_whisperx_model(requested: str, detected_gpu: str | None) -> str:
    if requested != "auto":
        return requested
    name = (detected_gpu or "").lower()
    if "a100" in name or "l4" in name or "v100" in name:
        return "large-v3"
    return "medium"


def ensure_dirs(project_root: Path) -> None:
    for rel in [
        "01_data/small_pilot",
        "02_work",
        "03_runs",
        "05_results",
        "06_reports",
    ]:
        (project_root / rel).mkdir(parents=True, exist_ok=True)


def require_file(path: str | Path, label: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def check_import(module_name: str) -> bool:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def read_json_if_exists(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def preflight_report(
    *,
    project_root: Path,
    code_root: Path,
    data_root: Path,
    result_root: Path,
    log_path: Path,
    args: argparse.Namespace,
    env: dict[str, str],
    detected_gpu: str | None,
    model: str,
) -> dict:
    checks = {
        "project_root_exists": project_root.exists(),
        "code_root_exists": code_root.exists(),
        "ysub_cli_exists": (code_root / "src" / "ysub" / "cli.py").exists(),
        "data_root_exists": data_root.exists(),
        "result_root_exists": result_root.exists(),
        "gpu_detected": detected_gpu is not None,
        "hf_token_present": bool(env.get(args.hf_token_env)),
        "whisperx_importable": check_import("whisperx") if not args.skip_asr else True,
        "pyannote_importable": check_import("pyannote.audio") if not args.skip_diarization else True,
        "ffmpeg_available": shutil.which("ffmpeg") is not None if not args.skip_fuse else True,
    }
    blocking = []
    if not checks["ysub_cli_exists"]:
        blocking.append("CODE_ROOT is wrong or code is missing.")
    if not checks["gpu_detected"] and not args.allow_cpu_asr and not args.skip_asr:
        blocking.append("GPU runtime is required for ASR.")
    if not checks["hf_token_present"] and not args.skip_diarization:
        blocking.append(f"{args.hf_token_env} is required for pyannote diarization.")
    if not checks["whisperx_importable"] and not args.skip_asr:
        blocking.append("whisperx is not importable. Dependency installation likely failed.")
    if not checks["pyannote_importable"] and not args.skip_diarization:
        blocking.append("pyannote.audio is not importable. Dependency installation likely failed.")
    if not checks["ffmpeg_available"] and not args.skip_fuse:
        blocking.append("ffmpeg is required to create the subtitle preview video.")
    report = {
        "project_root": str(project_root),
        "code_root": str(code_root),
        "data_root": str(data_root),
        "result_root": str(result_root),
        "log_path": str(log_path),
        "detected_gpu": detected_gpu,
        "whisperx_model": model,
        "checks": checks,
        "blocking_issues": blocking,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/content/drive/MyDrive/research/youtube_speaker_subtitle")
    parser.add_argument("--code-root")
    parser.add_argument("--meeting-id", default="ES2002a")
    parser.add_argument("--dataset-id", default="ami_small_pilot")
    parser.add_argument("--stream", default="Mix-Headset")
    parser.add_argument("--whisperx-model", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--pyannote-model", default="pyannote/speaker-diarization-community-1")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--skip-diarization", action="store_true")
    parser.add_argument("--skip-fuse", action="store_true")
    parser.add_argument("--allow-cpu-asr", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--soft-fail", action="store_true", help="Write failure status but exit 0 for all-cells notebooks.")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    code_root = Path(args.code_root) if args.code_root else project_root / "code" / "youtube_subtitle_pipeline"
    data_root = project_root / "01_data" / "small_pilot"
    work_root = project_root / "02_work" / f"ami_{args.meeting_id}"
    result_root = project_root / "05_results"
    ami_root = data_root / f"ami_{args.meeting_id}"
    audio = ami_root / "downloads" / f"{args.meeting_id}.{args.stream}.wav"
    asset_manifest = data_root / "asset_manifest.json"
    reference_words = ami_root / "reference" / f"{args.meeting_id}_reference_words.json"
    reference_utterances = ami_root / "reference" / f"{args.meeting_id}_reference_utterances.json"
    asr_dir = work_root / "asr_whisperx"
    diar_dir = work_root / "diar_pyannote"
    fused = work_root / "fused_utterances.json"
    readable_fused = work_root / "fused_utterances_readable.json"
    asr_eval = result_root / f"ami_{args.meeting_id}_asr_eval.json"
    asr_eval_report = result_root / f"ami_{args.meeting_id}_asr_eval_report.md"
    raw_subtitle_path = result_root / f"ami_{args.meeting_id}_raw_complete.srt"
    subtitle_path = result_root / f"ami_{args.meeting_id}_complete.srt"
    subtitle_script = result_root / f"ami_{args.meeting_id}_subtitle_script.md"
    subtitle_preview_video = result_root / f"ami_{args.meeting_id}_subtitle_preview.mp4"
    subtitle_quality = result_root / f"ami_{args.meeting_id}_subtitle_quality.json"
    subtitle_quality_report = result_root / f"ami_{args.meeting_id}_subtitle_quality_report.md"
    quality_gate_spec = result_root / f"ami_{args.meeting_id}_quality_gate_spec.json"
    quality_gate_report = result_root / f"ami_{args.meeting_id}_quality_gate_report.json"
    result_pack_dir = result_root / f"ami_{args.meeting_id}_result_pack"
    log_path = result_root / f"ami_{args.meeting_id}_pilot_run.log"
    preflight_path = result_root / f"ami_{args.meeting_id}_preflight.json"
    error_path = result_root / f"ami_{args.meeting_id}_last_error.json"
    status_path = result_root / f"ami_{args.meeting_id}_pilot_status.json"

    ensure_dirs(project_root)
    if error_path.exists():
        error_path.unlink()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(code_root / "src")

    detected_gpu = gpu_name()
    model = choose_whisperx_model(args.whisperx_model, detected_gpu)
    report = preflight_report(
        project_root=project_root,
        code_root=code_root,
        data_root=data_root,
        result_root=result_root,
        log_path=log_path,
        args=args,
        env=env,
        detected_gpu=detected_gpu,
        model=model,
    )
    preflight_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"project_root={project_root}")
    print(f"code_root={code_root}")
    print(f"detected_gpu={detected_gpu}")
    print(f"whisperx_model={model}")
    print(f"preflight_report={preflight_path}")
    print(f"run_log={log_path}")
    if report["blocking_issues"]:
        print("\nBLOCKING PREFLIGHT ISSUES:")
        for issue in report["blocking_issues"]:
            print(f"- {issue}")
        status = {
            "success": False,
            "stage": "preflight",
            "message": "blocking preflight issues found",
            "blocking_issues": report["blocking_issues"],
            "preflight_path": str(preflight_path),
            "log_path": str(log_path),
            "error_path": str(error_path),
        }
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        error_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"status_path={status_path}")
        if args.soft_fail or args.preflight_only:
            return 0
        raise PilotRunError("preflight", f"blocking issues found. See {preflight_path}")
    if args.preflight_only:
        print("Preflight passed.")
        if error_path.exists():
            error_path.unlink()
        status_path.write_text(
            json.dumps(
                {
                    "success": True,
                    "stage": "preflight",
                    "message": "preflight passed",
                    "preflight_path": str(preflight_path),
                    "log_path": str(log_path),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 0

    try:
        if not args.skip_tests:
            run_command(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                env=env,
                cwd=code_root,
                log_path=log_path,
                stage="unit_tests",
            )

        if not args.skip_download:
            run_command(
                [
                    sys.executable,
                    str(code_root / "scripts" / "download_small_pilot_data.py"),
                    "--dataset",
                    "ami",
                    "--out-dir",
                    str(ami_root),
                    "--asset-manifest",
                    str(asset_manifest),
                    "--dataset-id",
                    args.dataset_id,
                    "--meeting-id",
                    args.meeting_id,
                    "--stream",
                    args.stream,
                    "--summary-out",
                    str(ami_root / "download_summary.json"),
                ],
                env=env,
                log_path=log_path,
                stage="download_ami",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "asset-summary",
                    "--manifest",
                    str(asset_manifest),
                    "--out",
                    str(data_root / "asset_summary.json"),
                    "--markdown-out",
                    str(data_root / "asset_manifest.md"),
                ],
                env=env,
                log_path=log_path,
                stage="asset_summary",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "pilot-plan",
                    "--asset-manifest",
                    str(asset_manifest),
                    "--out",
                    str(data_root / "pilot_plan.json"),
                    "--markdown-out",
                    str(data_root / "pilot_plan.md"),
                    "--no-require-enrollment",
                ],
                env=env,
                log_path=log_path,
                stage="pilot_plan",
            )

        require_file(audio, "AMI audio")

        if not args.skip_asr:
            run_command(
                [
                    sys.executable,
                    str(code_root / "scripts" / "run_whisperx.py"),
                    "--audio",
                    str(audio),
                    "--out-dir",
                    str(asr_dir),
                    "--model",
                    model,
                    "--language",
                    "en",
                    "--device",
                    "cuda" if detected_gpu else "cpu",
                    "--compute-type",
                    args.compute_type if detected_gpu else "int8",
                    "--batch-size",
                    str(args.batch_size),
                    "--align",
                ],
                env=env,
                log_path=log_path,
                stage="whisperx_asr",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "normalize-whisperx",
                    "--input",
                    str(asr_dir / "whisperx_raw.json"),
                    "--out",
                    str(asr_dir / "words.json"),
                ],
                env=env,
                log_path=log_path,
                stage="normalize_whisperx",
            )

        if (asr_dir / "words.json").exists() and reference_words.exists():
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "eval-asr",
                    "--reference-words",
                    str(reference_words),
                    "--reference-utterances",
                    str(reference_utterances),
                    "--hypothesis-words",
                    str(asr_dir / "words.json"),
                    "--out",
                    str(asr_eval),
                    "--markdown-out",
                    str(asr_eval_report),
                ],
                env=env,
                log_path=log_path,
                stage="eval_asr",
            )

        if not args.skip_diarization:
            run_command(
                [
                    sys.executable,
                    str(code_root / "scripts" / "run_pyannote.py"),
                    "--audio",
                    str(audio),
                    "--out-dir",
                    str(diar_dir),
                    "--model",
                    args.pyannote_model,
                ],
                env=env,
                log_path=log_path,
                stage="pyannote_diarization",
            )

        if not args.skip_fuse:
            require_file(asr_dir / "words.json", "normalized WhisperX words")
            require_file(diar_dir / "speaker_turns.json", "pyannote speaker turns")
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "fuse",
                    "--words",
                    str(asr_dir / "words.json"),
                    "--turns",
                    str(diar_dir / "speaker_turns.json"),
                    "--video-id",
                    args.meeting_id,
                    "--out",
                    str(fused),
                ],
                env=env,
                log_path=log_path,
                stage="fuse_words_turns",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "export-subtitles",
                    "--utterances",
                    str(fused),
                    "--format",
                    "srt",
                    "--out",
                    str(raw_subtitle_path),
                ],
                env=env,
                log_path=log_path,
                stage="export_raw_subtitles",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "postprocess-subtitles",
                    "--utterances",
                    str(fused),
                    "--out",
                    str(readable_fused),
                    "--merge-gap",
                    "0.45",
                    "--target-cps",
                    "17.0",
                    "--min-duration",
                    "1.0",
                    "--max-duration",
                    "7.0",
                    "--min-gap",
                    "0.04",
                ],
                env=env,
                log_path=log_path,
                stage="postprocess_subtitles",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "export-subtitles",
                    "--utterances",
                    str(readable_fused),
                    "--format",
                    "srt",
                    "--out",
                    str(subtitle_path),
                ],
                env=env,
                log_path=log_path,
                stage="export_readable_subtitles",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "export-subtitle-script",
                    "--utterances",
                    str(readable_fused),
                    "--out",
                    str(subtitle_script),
                    "--title",
                    f"AMI {args.meeting_id} Generated Subtitle Script",
                ],
                env=env,
                log_path=log_path,
                stage="export_subtitle_script",
            )
            run_command(
                [
                    sys.executable,
                    str(code_root / "scripts" / "create_subtitle_preview.py"),
                    "--utterances",
                    str(readable_fused),
                    "--subtitle",
                    str(subtitle_path),
                    "--audio",
                    str(audio),
                    "--out-video",
                    str(subtitle_preview_video),
                    "--script-out",
                    str(subtitle_script),
                    "--title",
                    f"AMI {args.meeting_id} Generated Subtitle Script",
                ],
                env=env,
                log_path=log_path,
                stage="create_subtitle_preview",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "subtitle-quality",
                    "--utterances",
                    str(readable_fused),
                    "--out",
                    str(subtitle_quality),
                    "--markdown-out",
                    str(subtitle_quality_report),
                ],
                env=env,
                log_path=log_path,
                stage="subtitle_quality",
            )
            quality_spec_command = [
                sys.executable,
                "-m",
                "ysub.cli",
                "default-quality-gate",
                "--metric",
                f"subtitle_quality={subtitle_quality}",
            ]
            if asr_eval.exists():
                quality_spec_command.extend(["--metric", f"text={asr_eval}"])
            quality_spec_command.extend(["--out", str(quality_gate_spec)])
            run_command(
                quality_spec_command,
                env=env,
                log_path=log_path,
                stage="default_quality_gate",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "quality-gate",
                    "--spec",
                    str(quality_gate_spec),
                    "--out",
                    str(quality_gate_report),
                ],
                env=env,
                log_path=log_path,
                stage="quality_gate",
            )
            run_command(
                [
                    sys.executable,
                    "-m",
                    "ysub.cli",
                    "result-pack",
                    "--name",
                    f"ami_{args.meeting_id}_pilot",
                    "--artifact",
                    f"fused={fused}",
                    "--artifact",
                    f"readable_fused={readable_fused}",
                    "--artifact",
                    f"raw_subtitles={raw_subtitle_path}",
                    "--artifact",
                    f"subtitles={subtitle_path}",
                    "--artifact",
                    f"subtitle_script={subtitle_script}",
                    "--artifact",
                    f"subtitle_preview_video={subtitle_preview_video}",
                    "--artifact",
                    f"subtitle_quality={subtitle_quality}",
                    "--artifact",
                    f"subtitle_quality_report={subtitle_quality_report}",
                    "--artifact",
                    f"asr_eval={asr_eval}",
                    "--artifact",
                    f"asr_eval_report={asr_eval_report}",
                    "--artifact",
                    f"quality_gate={quality_gate_report}",
                    "--out-dir",
                    str(result_pack_dir),
                    "--asset-manifest",
                    str(asset_manifest),
                    "--quality-gate",
                    str(quality_gate_report),
                ],
                env=env,
                log_path=log_path,
                stage="result_pack",
            )
    except Exception as exc:
        error = {
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "log_path": str(log_path),
            "preflight_path": str(preflight_path),
        }
        error_path.write_text(json.dumps(error, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\nPILOT RUN FAILED")
        print(f"error_type={error['error_type']}")
        print(f"message={error['message']}")
        print(f"full_log={log_path}")
        print(f"preflight_report={preflight_path}")
        print(f"error_report={error_path}")
        status_path.write_text(
            json.dumps(
                {
                    "success": False,
                    "stage": getattr(exc, "stage", "unknown"),
                    "message": str(exc),
                    "preflight_path": str(preflight_path),
                    "log_path": str(log_path),
                    "error_path": str(error_path),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"status_path={status_path}")
        return 0 if args.soft_fail else 1

    print("\nDONE")
    print(f"asset_manifest={asset_manifest}")
    print(f"pilot_plan={data_root / 'pilot_plan.md'}")
    print(f"raw_subtitle={raw_subtitle_path}")
    print(f"subtitle={subtitle_path}")
    print(f"subtitle_script={subtitle_script}")
    print(f"subtitle_preview_video={subtitle_preview_video}")
    print(f"result_pack={result_pack_dir / 'result_pack_index.md'}")
    quality_gate_data = read_json_if_exists(quality_gate_report)
    subtitle_quality_data = read_json_if_exists(subtitle_quality)
    quality_gate_passed = quality_gate_data.get("passed") if quality_gate_data else None
    status_message = "pilot completed"
    if quality_gate_passed is False:
        status_message = "pilot completed; quality gate failed"
    if error_path.exists():
        error_path.unlink()
    status_path.write_text(
        json.dumps(
            {
                "success": True,
                "stage": "done",
                "message": status_message,
                "asset_manifest": str(asset_manifest),
                "pilot_plan": str(data_root / "pilot_plan.md"),
                "raw_subtitle": str(raw_subtitle_path) if raw_subtitle_path.exists() else None,
                "subtitle": str(subtitle_path),
                "readable_fused": str(readable_fused) if readable_fused.exists() else None,
                "subtitle_script": str(subtitle_script) if subtitle_script.exists() else None,
                "subtitle_preview_video": str(subtitle_preview_video) if subtitle_preview_video.exists() else None,
                "result_pack": str(result_pack_dir / "result_pack_index.md"),
                "asr_eval": str(asr_eval) if asr_eval.exists() else None,
                "asr_eval_report": str(asr_eval_report) if asr_eval_report.exists() else None,
                "quality_gate": str(quality_gate_report) if quality_gate_report.exists() else None,
                "quality_gate_passed": quality_gate_passed,
                "quality_gate_required_failure_count": (
                    quality_gate_data.get("required_failure_count") if quality_gate_data else None
                ),
                "subtitle_quality": str(subtitle_quality) if subtitle_quality.exists() else None,
                "subtitle_quality_report": str(subtitle_quality_report) if subtitle_quality_report.exists() else None,
                "subtitle_quality_summary": subtitle_quality_data.get("summary") if subtitle_quality_data else None,
                "preflight_path": str(preflight_path),
                "log_path": str(log_path),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"status_path={status_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
