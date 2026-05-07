"""Run B0-B7 dynamic-video experiments from the common clip registry.

The script is Colab-oriented and intentionally writes every intermediate file:
raw ASR, normalized words, speaker turns, fused utterances, subtitle files,
preview videos, quality reports, experiment rows, charts, and a dashboard.
Unavailable heavy stages are recorded as skipped/failed rows instead of
silently disappearing from the research trace.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import traceback
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

from ysub.active_speaker import attach_active_speaker_evidence, load_active_speaker_segments
from ysub.adapters.asr import normalize_whisperx_json
from ysub.asr_eval import asr_eval_to_markdown, evaluate_asr_files
from ysub.dynamic_clip_registry import DynamicClipRecord, load_clip_registry
from ysub.dynamic_experiments import new_experiment_row, summarize_experiment_rows, write_research_report_bundle
from ysub.fusion import fuse_words_and_turns, words_to_utterances
from ysub.io import ensure_dir, read_json, utc_now_iso, write_json
from ysub.llm_refinement import (
    assess_content_preservation,
    make_refinement_prompt,
    refine_utterances_dry_run,
    run_external_llm_command,
)
from ysub.media_preview import create_subtitle_preview_video
from ysub.schemas import SpeakerTurn, Utterance, WordToken
from ysub.small_data_download import ava_active_speaker_csv_to_segments
from ysub.subtitle_postprocess import postprocess_subtitle_utterances
from ysub.subtitle_quality import evaluate_subtitle_quality, subtitle_quality_to_markdown
from ysub.subtitles import write_ass, write_script_markdown, write_srt
from ysub.vlm_windows import extract_vlm_windows, plan_vlm_windows, write_vlm_window_plan


class DynamicRunError(RuntimeError):
    def __init__(self, stage: str, message: str):
        super().__init__(f"[{stage}] {message}")
        self.stage = stage


def append_log(log_path: Path, text: str) -> None:
    ensure_dir(log_path.parent)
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
) -> subprocess.CompletedProcess[str]:
    header = "\n" + "=" * 80 + f"\nSTAGE: {stage}\n$ " + " ".join(command) + "\n"
    print(header, flush=True)
    append_log(log_path, header)
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    output_parts: list[str] = []
    if process.stdout is not None:
        for line in process.stdout:
            output_parts.append(line)
            print(line, end="", flush=True)
            append_log(log_path, line)
    returncode = process.wait()
    append_log(log_path, f"RETURN_CODE: {returncode}\n")
    if returncode != 0:
        raise DynamicRunError(stage, f"command failed with return code {returncode}. Full log: {log_path}")
    return subprocess.CompletedProcess(command, returncode, "".join(output_parts), None)


def write_progress_snapshot(
    *,
    rows: list[dict[str, Any]],
    result_root: Path,
    work_root: Path,
    status_path: Path,
    run_name: str,
    stage: str,
    current_clip: str | None = None,
) -> None:
    partial_rows = result_root / "experiment_rows_partial.json"
    partial_summary = result_root / "experiment_summary_partial.json"
    write_json(partial_rows, rows)
    summary = summarize_experiment_rows(rows)
    write_json(partial_summary, summary)
    write_json(
        status_path,
        {
            "success": None,
            "stage": stage,
            "message": "dynamic B0-B7 run is still running",
            "run_name": run_name,
            "current_clip": current_clip,
            "row_count": len(rows),
            "summary": summary,
            "result_root": str(result_root),
            "work_root": str(work_root),
            "partial_rows": str(partial_rows),
            "partial_summary": str(partial_summary),
            "status_path": str(status_path),
        },
    )


def add_progress_row(
    rows: list[dict[str, Any]],
    row: dict[str, Any],
    *,
    result_root: Path,
    work_root: Path,
    status_path: Path,
    run_name: str,
    current_clip: str | None = None,
) -> None:
    rows.append(row)
    write_progress_snapshot(
        rows=rows,
        result_root=result_root,
        work_root=work_root,
        status_path=status_path,
        run_name=run_name,
        stage=f"{row.get('clip_id')}:{row.get('experiment_id')}:{row.get('status')}",
        current_clip=current_clip,
    )


def read_json_if_exists(path: str | Path) -> Any | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def check_import(module_name: str) -> bool:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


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


def normalize_experiment_ids(values: list[str] | None) -> set[str]:
    if not values:
        return {"B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7"}
    ids: set[str] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip().upper()
            if part:
                ids.add(part)
    return ids


def normalize_optional_experiment_ids(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    return normalize_experiment_ids(values)


def parse_command_json(value: str | None, *, option_name: str) -> list[str] | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise DynamicRunError("argument_parse", f"{option_name} must be a JSON list of command tokens") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) and item for item in parsed):
        raise DynamicRunError("argument_parse", f"{option_name} must be a JSON list of non-empty strings")
    return parsed


def preview_enabled(args: argparse.Namespace, experiment_id: str) -> bool:
    if not args.create_previews:
        return False
    preview_ids = normalize_optional_experiment_ids(args.preview_experiment)
    return preview_ids is None or experiment_id.upper() in preview_ids


def positive_float_or_none(value: float | None) -> float | None:
    return value if value is not None and value > 0 else None


def media_source(clip: DynamicClipRecord) -> Path | None:
    for value in [clip.audio_path, clip.video_path]:
        if value and Path(value).exists():
            return Path(value)
    return None


def video_source(clip: DynamicClipRecord) -> Path | None:
    return Path(clip.video_path) if clip.video_path and Path(clip.video_path).exists() else None


def asr_language(clip: DynamicClipRecord) -> str | None:
    language = (clip.language or "").strip().lower()
    if not language or language in {"multi", "unknown", "mixed"}:
        return None
    if len(language) == 2 and language.isalpha():
        return language
    return None


def prepare_audio(
    *,
    clip: DynamicClipRecord,
    out_dir: Path,
    env: dict[str, str],
    log_path: Path,
    overwrite: bool,
    max_duration_seconds: float | None = None,
) -> Path | None:
    max_duration = max_duration_seconds
    if clip.audio_path and Path(clip.audio_path).exists() and not max_duration:
        return Path(clip.audio_path)
    source = Path(clip.audio_path) if clip.audio_path and Path(clip.audio_path).exists() else None
    if source is None and clip.video_path and Path(clip.video_path).exists():
        source = Path(clip.video_path)
    if source is None:
        return None
    audio_name = f"{clip.clip_id}_{int(max_duration)}s.wav" if max_duration and max_duration > 0 else f"{clip.clip_id}.wav"
    audio = out_dir / "media" / audio_name
    if audio.exists() and not overwrite:
        return audio
    ensure_dir(audio.parent)
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    if max_duration and max_duration > 0:
        command.extend(["-t", str(max_duration)])
    command.append(str(audio))
    run_command(
        command,
        env=env,
        log_path=log_path,
        stage=f"{clip.clip_id}:extract_audio",
    )
    return audio


def write_utterance_json(path: str | Path, utterances: list[Utterance]) -> Path:
    return write_json(path, [utterance.to_dict() for utterance in utterances])


def load_utterances(path: str | Path) -> list[Utterance]:
    return [Utterance.from_dict(item) for item in read_json(path)]


def load_words(path: str | Path) -> list[WordToken]:
    return [WordToken.from_dict(item) for item in read_json(path)]


def load_turns(path: str | Path) -> list[SpeakerTurn]:
    return [SpeakerTurn.from_dict(item) for item in read_json(path)]


def write_text_eval(
    *,
    reference_utterances: str | Path | None,
    hypothesis_words: str | Path | None = None,
    hypothesis_utterances: str | Path | None = None,
    out_dir: Path,
) -> dict[str, Any] | None:
    if not reference_utterances or not Path(reference_utterances).exists():
        return None
    result = evaluate_asr_files(
        reference_utterances=reference_utterances,
        hypothesis_words=hypothesis_words,
        hypothesis_utterances=hypothesis_utterances,
    )
    write_json(out_dir / "asr_eval.json", result)
    (out_dir / "asr_eval_report.md").write_text(asr_eval_to_markdown(result), encoding="utf-8")
    return result


def run_whisperx_to_words(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    audio_path: Path,
    asr_dir: Path,
    env: dict[str, str],
    log_path: Path,
    model: str,
    stage: str,
) -> Path:
    raw = asr_dir / "whisperx_raw.json"
    words_path = asr_dir / "words.json"
    if words_path.exists() and not args.overwrite:
        return words_path
    command = [
        sys.executable,
        str(Path(args.code_root) / "scripts" / "run_whisperx.py"),
        "--audio",
        str(audio_path),
        "--out-dir",
        str(asr_dir),
        "--model",
        model,
        "--device",
        args.asr_device,
        "--compute-type",
        args.compute_type,
        "--batch-size",
        str(args.batch_size),
        "--align",
    ]
    language = asr_language(clip)
    if language:
        command.extend(["--language", language])
    run_command(command, env=env, log_path=log_path, stage=stage)
    normalize_whisperx_json(raw, words_path)
    return words_path


def component_applicability(args: argparse.Namespace, clip: DynamicClipRecord, audio_path: Path | None = None) -> dict[str, bool]:
    has_audio = bool(audio_path and Path(audio_path).exists()) or media_source(clip) is not None
    has_video = video_source(clip) is not None
    has_active_speaker = bool(clip.active_speaker_path and Path(clip.active_speaker_path).exists())
    has_clean_sources = bool(clip.clean_sources_dir and Path(clip.clean_sources_dir).exists())
    has_enrollment = bool(clip.enrollment_dir and Path(clip.enrollment_dir).exists())
    return {
        "B0": has_audio,
        "B1": has_audio,
        "B2": has_active_speaker,
        "B3": has_audio and (has_clean_sources or bool(args.separate_all_media)),
        "B4": has_audio and has_enrollment,
        "B5": has_video,
        "B6": has_audio,
    }


def component_availability(args: argparse.Namespace, clip_work: Path, clip_result: Path) -> dict[str, bool]:
    b5_dir = clip_work / "B5_vlm_video_windows"
    b5_has_windows = b5_dir.exists() and (b5_dir / "vlm_window_targets.json").exists()
    b5_has_responses = (clip_result / "B5_vlm_video_windows" / "vlm_responses.json").exists()
    return {
        "B0": (clip_work / "B0_mixed_asr" / "utterances.json").exists(),
        "B1": (clip_work / "B1_asr_diarization" / "utterances.json").exists(),
        "B2": (clip_work / "B2_visual_active_speaker" / "utterances.json").exists(),
        "B3": (clip_work / "B3_speech_separation" / "separated_utterances.json").exists()
        or any((clip_work / "B3_speech_separation" / "speechbrain_sepformer").glob("separated_source_*.wav")),
        "B4": any((clip_work / "B4_registered_tse").glob("*_tse.wav")),
        "B5": b5_has_responses if (args.vlm_command or args.vlm_batch_command) else b5_has_windows,
        "B6": (clip_work / "B6_llm_refinement" / "utterances.json").exists(),
    }


def write_subtitle_bundle(
    *,
    clip: DynamicClipRecord,
    experiment_id: str,
    utterances_path: Path,
    out_dir: Path,
    audio_path: Path | None,
    include_preview: bool,
    preview_max_duration_seconds: float | None = None,
) -> dict[str, Any]:
    artifacts: dict[str, Any] = {"utterances": str(utterances_path)}
    utterances = load_utterances(utterances_path)
    readable = postprocess_subtitle_utterances(utterances, merge_gap=0.45, target_cps=17.0)
    readable_path = out_dir / "utterances_readable.json"
    write_utterance_json(readable_path, readable)
    artifacts["readable_utterances"] = str(readable_path)

    raw_srt = out_dir / "raw_complete.srt"
    srt = out_dir / "complete.srt"
    ass = out_dir / "complete.ass"
    script = out_dir / "subtitle_script.md"
    write_srt(raw_srt, utterances)
    write_srt(srt, readable)
    write_ass(ass, readable)
    write_script_markdown(script, readable, title=f"{clip.clip_id} {experiment_id} Subtitle Script")
    artifacts.update({"raw_srt": str(raw_srt), "srt": str(srt), "ass": str(ass), "script": str(script)})

    quality = evaluate_subtitle_quality(readable)
    quality_path = out_dir / "subtitle_quality.json"
    quality_report = out_dir / "subtitle_quality_report.md"
    write_json(quality_path, quality)
    quality_report.write_text(subtitle_quality_to_markdown(quality), encoding="utf-8")
    artifacts.update({"subtitle_quality": str(quality_path), "subtitle_quality_report": str(quality_report)})

    video = video_source(clip)
    if include_preview and (video or audio_path):
        preview = out_dir / "subtitle_preview.mp4"
        try:
            create_subtitle_preview_video(
                subtitle_path=srt,
                out_video_path=preview,
                audio_path=audio_path if audio_path and not video else None,
                video_path=video,
                max_duration_seconds=preview_max_duration_seconds,
            )
            artifacts["preview_video"] = str(preview)
        except Exception as exc:
            artifacts["preview_error"] = {"error_type": type(exc).__name__, "message": str(exc)}
    return {"artifacts": artifacts, "subtitle_quality": quality}


def apply_llm_rows(utterances: list[Utterance], rows: list[dict[str, Any]]) -> list[Utterance]:
    by_id = {row.get("utt_id"): row for row in rows}
    refined = []
    for utterance in utterances:
        row = by_id.get(utterance.utt_id, {})
        readable = row.get("readable_text") or utterance.readable_text or utterance.raw_text
        subtitle = row.get("subtitle_text") or readable
        flags = dict(utterance.flags)
        if row.get("risk_flags"):
            flags["llm_risk_flags"] = row.get("risk_flags")
        refined.append(replace(utterance, readable_text=readable, subtitle_text=subtitle, flags=flags))
    return refined


def normalize_batch_llm_rows(response: Any, utterances: list[Utterance]) -> list[dict[str, Any]]:
    if isinstance(response, dict):
        payload_rows = response.get("rows") or response.get("utterances") or response.get("results") or []
    else:
        payload_rows = response
    if not isinstance(payload_rows, list):
        payload_rows = []

    by_id = {str(row.get("utt_id")): row for row in payload_rows if isinstance(row, dict) and row.get("utt_id") is not None}
    rows: list[dict[str, Any]] = []
    for utterance in utterances:
        row = by_id.get(utterance.utt_id, {})
        readable = str(row.get("readable_text") or row.get("text") or utterance.raw_text)
        subtitle = str(row.get("subtitle_text") or readable)
        report = assess_content_preservation(utterance.raw_text, subtitle)
        risk_flags = sorted(set(list(row.get("risk_flags") or []) + report.risk_flags))
        if not row:
            risk_flags = sorted(set(risk_flags + ["missing_llm_row"]))
        rows.append(
            {
                "utt_id": utterance.utt_id,
                "readable_text": readable,
                "subtitle_text": subtitle,
                "notes": row.get("notes", "batch_llm_refinement") if isinstance(row, dict) else "batch_llm_refinement",
                "risk_flags": risk_flags,
                "preservation": report.to_dict(),
            }
        )
    return rows


def wav_samples(path: str | Path, *, max_samples: int | None = None) -> list[float]:
    try:
        import soundfile as sf  # type: ignore

        data, _sample_rate = sf.read(str(path), always_2d=True, dtype="float32")
        if max_samples is not None:
            data = data[:max_samples]
        return [float(sum(row) / len(row)) for row in data]
    except Exception:
        pass

    with wave.open(str(path), "rb") as fh:
        channels = fh.getnchannels()
        sample_width = fh.getsampwidth()
        frame_count = fh.getnframes()
        if max_samples is not None:
            frame_count = min(frame_count, max_samples)
        raw = fh.readframes(frame_count)
    if sample_width == 2:
        fmt = "<" + "h" * (len(raw) // 2)
        scale = 32768.0
    elif sample_width == 4:
        fmt = "<" + "i" * (len(raw) // 4)
        scale = 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sample_width}")
    values = struct.unpack(fmt, raw)
    if channels <= 1:
        return [value / scale for value in values]
    mono = []
    for idx in range(0, len(values), channels):
        mono.append(sum(values[idx : idx + channels]) / (channels * scale))
    return mono


def si_sdr(reference: list[float], estimate: list[float]) -> float:
    n = min(len(reference), len(estimate))
    if n == 0:
        return float("-inf")
    ref = reference[:n]
    est = estimate[:n]
    ref_mean = sum(ref) / n
    est_mean = sum(est) / n
    ref_z = [x - ref_mean for x in ref]
    est_z = [x - est_mean for x in est]
    ref_energy = sum(x * x for x in ref_z)
    if ref_energy <= 1e-12:
        return float("-inf")
    scale = sum(r * e for r, e in zip(ref_z, est_z)) / ref_energy
    target = [scale * r for r in ref_z]
    noise = [e - t for e, t in zip(est_z, target)]
    target_energy = sum(x * x for x in target)
    noise_energy = sum(x * x for x in noise)
    if noise_energy <= 1e-12:
        return 99.0
    return 10.0 * math.log10(max(target_energy, 1e-12) / noise_energy)


def evaluate_separation(estimates_dir: Path, clean_sources_dir: str | Path | None, out_dir: Path) -> dict[str, Any] | None:
    if not clean_sources_dir or not Path(clean_sources_dir).exists():
        return None
    estimate_paths = sorted(estimates_dir.glob("separated_source_*.wav"))
    source_paths = sorted(Path(clean_sources_dir).glob("*.wav"))
    if not estimate_paths or not source_paths:
        return None
    refs = {path.name: wav_samples(path, max_samples=16000 * 60) for path in source_paths}
    rows = []
    used_estimates: set[str] = set()
    for ref_name, ref_samples in refs.items():
        best: tuple[str, float] | None = None
        for estimate_path in estimate_paths:
            if estimate_path.name in used_estimates:
                continue
            score = si_sdr(ref_samples, wav_samples(estimate_path, max_samples=len(ref_samples)))
            if best is None or score > best[1]:
                best = (estimate_path.name, score)
        if best:
            used_estimates.add(best[0])
            rows.append({"reference": ref_name, "estimate": best[0], "si_sdr": best[1]})
    result = {
        "created_at": utc_now_iso(),
        "estimate_dir": str(estimates_dir),
        "clean_sources_dir": str(clean_sources_dir),
        "source_count": len(source_paths),
        "estimate_count": len(estimate_paths),
        "mean_si_sdr": sum(row["si_sdr"] for row in rows) / len(rows) if rows else None,
        "rows": rows,
    }
    write_json(out_dir / "separation_eval.json", result)
    return result


def select_vlm_targets(utterances_path: Path, out_path: Path, *, max_windows: int) -> Path:
    utterances = load_utterances(utterances_path)
    ranked = sorted(
        utterances,
        key=lambda utt: (
            not bool(utt.flags.get("needs_review")),
            float(utt.confidence.get("speaker") or 0.0),
            float(utt.confidence.get("asr") or 0.0),
            utt.start,
        ),
    )
    selected = ranked[:max_windows]
    write_utterance_json(out_path, selected)
    return out_path


def row_from_exception(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    experiment_id: str,
    exc: Exception,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id=experiment_id,
        status="failed",
        artifacts=artifacts,
        notes=[type(exc).__name__, str(exc)],
    )


def full_run_completeness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    problem_statuses = {"failed", "skipped", "ready", "partial"}
    problems = [
        {
            "clip_id": row.get("clip_id"),
            "experiment_id": row.get("experiment_id"),
            "status": row.get("status"),
            "notes": row.get("notes", []),
        }
        for row in rows
        if row.get("status") in problem_statuses
    ]
    return {
        "passed": not problems,
        "problem_count": len(problems),
        "problem_rows": problems,
    }


def run_b0(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
    audio_path: Path,
    env: dict[str, str],
    log_path: Path,
    model: str,
) -> dict[str, Any]:
    exp_dir = ensure_dir(clip_work / "B0_mixed_asr")
    result_dir = ensure_dir(clip_result / "B0_mixed_asr")
    asr_dir = ensure_dir(exp_dir / "asr_whisperx")
    words_path = run_whisperx_to_words(
        args=args,
        clip=clip,
        audio_path=audio_path,
        asr_dir=asr_dir,
        env=env,
        log_path=log_path,
        model=model,
        stage=f"{clip.clip_id}:B0_whisperx",
    )
    words = load_words(words_path)
    utterances = words_to_utterances(words, video_id=clip.clip_id, split_on_speaker_change=False)
    utterances_path = exp_dir / "utterances.json"
    write_utterance_json(utterances_path, utterances)
    bundle = write_subtitle_bundle(
        clip=clip,
        experiment_id="B0",
        utterances_path=utterances_path,
        out_dir=result_dir,
        audio_path=audio_path,
        include_preview=preview_enabled(args, "B0"),
        preview_max_duration_seconds=positive_float_or_none(args.max_preview_duration_seconds),
    )
    asr_eval = write_text_eval(
        reference_utterances=clip.reference_utterances_path,
        hypothesis_words=words_path,
        out_dir=result_dir,
    )
    metrics: dict[str, Any] = {"word_count": len(words), "utterance_count": len(utterances)}
    if asr_eval:
        metrics["asr"] = asr_eval
    metrics["subtitle_quality"] = bundle["subtitle_quality"]
    artifacts = {"audio": str(audio_path), "words": str(words_path), **bundle["artifacts"]}
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B0",
        status="completed",
        metrics=metrics,
        artifacts=artifacts,
    )


def run_b1(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
    audio_path: Path,
    env: dict[str, str],
    log_path: Path,
) -> dict[str, Any]:
    b0_words = clip_work / "B0_mixed_asr" / "asr_whisperx" / "words.json"
    if not b0_words.exists():
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B1",
            status="skipped",
            notes=["B0 words are missing"],
        )
    exp_dir = ensure_dir(clip_work / "B1_asr_diarization")
    result_dir = ensure_dir(clip_result / "B1_asr_diarization")
    diar_dir = ensure_dir(exp_dir / "diar_pyannote")
    turns_path = diar_dir / "speaker_turns.json"
    if not turns_path.exists() or args.overwrite:
        run_command(
            [
                sys.executable,
                str(Path(args.code_root) / "scripts" / "run_pyannote.py"),
                "--audio",
                str(audio_path),
                "--out-dir",
                str(diar_dir),
                "--model",
                args.pyannote_model,
            ],
            env=env,
            log_path=log_path,
            stage=f"{clip.clip_id}:B1_pyannote",
        )
    utterances = fuse_words_and_turns(load_words(b0_words), load_turns(turns_path), video_id=clip.clip_id)
    utterances_path = exp_dir / "utterances.json"
    write_utterance_json(utterances_path, utterances)
    bundle = write_subtitle_bundle(
        clip=clip,
        experiment_id="B1",
        utterances_path=utterances_path,
        out_dir=result_dir,
        audio_path=audio_path,
        include_preview=preview_enabled(args, "B1"),
        preview_max_duration_seconds=positive_float_or_none(args.max_preview_duration_seconds),
    )
    asr_eval = write_text_eval(
        reference_utterances=clip.reference_utterances_path,
        hypothesis_utterances=utterances_path,
        out_dir=result_dir,
    )
    metrics: dict[str, Any] = {
        "speaker_turn_count": len(load_turns(turns_path)),
        "utterance_count": len(utterances),
        "subtitle_quality": bundle["subtitle_quality"],
    }
    if asr_eval:
        metrics["asr"] = asr_eval
    artifacts = {"speaker_turns": str(turns_path), **bundle["artifacts"]}
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B1",
        status="completed",
        metrics=metrics,
        artifacts=artifacts,
    )


def run_b2(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
    audio_path: Path | None,
) -> dict[str, Any]:
    b1_utterances = clip_work / "B1_asr_diarization" / "utterances.json"
    if not b1_utterances.exists():
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B2",
            status="skipped",
            notes=["B1 utterances are missing"],
        )
    if not clip.active_speaker_path or not Path(clip.active_speaker_path).exists():
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B2",
            status="not_applicable",
            notes=["active speaker labels are not registered for this clip"],
        )
    exp_dir = ensure_dir(clip_work / "B2_visual_active_speaker")
    result_dir = ensure_dir(clip_result / "B2_visual_active_speaker")
    active_json = exp_dir / "active_speaker_segments.json"
    if Path(clip.active_speaker_path).suffix.lower() == ".csv":
        ava_active_speaker_csv_to_segments(clip.active_speaker_path, active_json)
    else:
        write_json(active_json, read_json(clip.active_speaker_path))
    normalized_segments = load_active_speaker_segments(active_json)
    utterances = attach_active_speaker_evidence(load_utterances(b1_utterances), normalized_segments)
    utterances_path = exp_dir / "utterances.json"
    write_utterance_json(utterances_path, utterances)
    bundle = write_subtitle_bundle(
        clip=clip,
        experiment_id="B2",
        utterances_path=utterances_path,
        out_dir=result_dir,
        audio_path=audio_path,
        include_preview=preview_enabled(args, "B2"),
        preview_max_duration_seconds=positive_float_or_none(args.max_preview_duration_seconds),
    )
    summary = {
        "segment_count": len(normalized_segments),
        "utterance_count": len(utterances),
        "utterances_with_visual_candidates": sum(1 for utt in utterances if "active_speaker_candidates" in utt.flags),
        "utterances_missing_visual": sum(1 for utt in utterances if utt.flags.get("active_speaker_missing")),
    }
    write_json(result_dir / "active_speaker_summary.json", summary)
    metrics = {"active_speaker": summary, "subtitle_quality": bundle["subtitle_quality"]}
    artifacts = {
        "active_speaker_segments": str(active_json),
        "active_speaker_summary": str(result_dir / "active_speaker_summary.json"),
        **bundle["artifacts"],
    }
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B2",
        status="completed",
        metrics=metrics,
        artifacts=artifacts,
        notes=["visual evidence attached; AVA face tracks are not mapped to pyannote speaker IDs by default"],
    )


def run_b3(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
    audio_path: Path | None,
    env: dict[str, str],
    log_path: Path,
    model: str,
) -> dict[str, Any]:
    if not audio_path or not Path(audio_path).exists():
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B3",
            status="skipped",
            notes=["audio is missing"],
        )
    exp_dir = ensure_dir(clip_work / "B3_speech_separation")
    result_dir = ensure_dir(clip_result / "B3_speech_separation")
    estimates_dir = ensure_dir(exp_dir / "speechbrain_sepformer")
    artifacts: dict[str, Any] = {"audio": str(audio_path), "estimates_dir": str(estimates_dir)}
    notes = []
    status = "ready"
    if args.run_speechbrain_separation and (clip.clean_sources_dir or args.separate_all_media):
        run_command(
            [
                sys.executable,
                str(Path(args.code_root) / "scripts" / "run_speechbrain_separation.py"),
                "--mixed-audio",
                str(audio_path),
                "--out-dir",
                str(estimates_dir),
                "--model",
                args.speechbrain_model,
                "--savedir",
                str(Path(args.project_root) / "02_work" / "pretrained_models" / "sepformer"),
            ],
            env=env,
            log_path=log_path,
            stage=f"{clip.clip_id}:B3_speechbrain",
        )
        status = "completed"
    else:
        if not args.run_speechbrain_separation:
            notes.append("speechbrain execution disabled; set RUN_SPEECHBRAIN_SEPARATION=True in notebook")
        else:
            notes.append("speechbrain separation is not applicable: no clean sources and --separate-all-media is false")
            status = "not_applicable"

    estimate_paths = sorted(estimates_dir.glob("separated_source_*.wav"))
    if estimate_paths:
        artifacts["separated_sources"] = [str(path) for path in estimate_paths]
        status = "completed"
    separation_eval = evaluate_separation(estimates_dir, clip.clean_sources_dir, result_dir)
    metrics: dict[str, Any] = {"estimate_count": len(estimate_paths)}
    if separation_eval:
        metrics["separation"] = separation_eval
        metrics["separation"]["mean_si_sdr"] = separation_eval.get("mean_si_sdr")
        artifacts["separation_eval"] = str(result_dir / "separation_eval.json")
    elif clip.clean_sources_dir:
        notes.append("clean sources are registered; separation metrics will appear after estimates are generated")
    separated_utterances: list[Utterance] = []
    asr_failures: list[dict[str, str]] = []
    if estimate_paths and args.separated_asr:
        source_asr_root = ensure_dir(exp_dir / "separated_asr_whisperx")
        for idx, estimate_path in enumerate(estimate_paths):
            speaker_id = estimate_path.stem
            asr_dir = ensure_dir(source_asr_root / speaker_id)
            try:
                words_path = run_whisperx_to_words(
                    args=args,
                    clip=clip,
                    audio_path=estimate_path,
                    asr_dir=asr_dir,
                    env=env,
                    log_path=log_path,
                    model=model,
                    stage=f"{clip.clip_id}:B3_separated_asr_{idx}",
                )
            except Exception as exc:
                asr_failures.append({"source": str(estimate_path), "error_type": type(exc).__name__, "message": str(exc)})
                continue
            source_utts = words_to_utterances(
                load_words(words_path),
                video_id=f"{clip.clip_id}_{speaker_id}",
                split_on_speaker_change=False,
            )
            separated_utterances.extend(
                replace(utterance, speaker_id=speaker_id, flags={**utterance.flags, "separated_source": speaker_id})
                for utterance in source_utts
            )
        if asr_failures:
            write_json(result_dir / "separated_asr_failures.json", asr_failures)
            artifacts["separated_asr_failures"] = str(result_dir / "separated_asr_failures.json")
            notes.append(f"separated ASR failed for {len(asr_failures)} source(s)")
            if status == "completed":
                status = "partial"
        if separated_utterances:
            separated_utterances = sorted(separated_utterances, key=lambda item: (item.start, item.end, item.speaker_id or ""))
            separated_utterances_path = exp_dir / "separated_utterances.json"
            write_utterance_json(separated_utterances_path, separated_utterances)
            bundle = write_subtitle_bundle(
                clip=clip,
                experiment_id="B3",
                utterances_path=separated_utterances_path,
                out_dir=result_dir,
                audio_path=audio_path,
                include_preview=preview_enabled(args, "B3"),
                preview_max_duration_seconds=positive_float_or_none(args.max_preview_duration_seconds),
            )
            artifacts.update(bundle["artifacts"])
            metrics["separated_asr"] = {
                "source_count": len(estimate_paths),
                "successful_source_count": len({utt.speaker_id for utt in separated_utterances if utt.speaker_id}),
                "utterance_count": len(separated_utterances),
            }
            metrics["subtitle_quality"] = bundle["subtitle_quality"]
    elif estimate_paths:
        notes.append("separated ASR disabled; set SEPARATED_ASR=True in notebook")
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B3",
        status=status,
        metrics=metrics,
        artifacts=artifacts,
        notes=notes,
    )


def run_b4(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
    audio_path: Path | None,
    env: dict[str, str],
    log_path: Path,
) -> dict[str, Any]:
    if not audio_path:
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B4",
            status="skipped",
            notes=["audio is missing"],
        )
    if not clip.enrollment_dir or not Path(clip.enrollment_dir).exists():
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B4",
            status="not_applicable",
            notes=["registered speaker enrollment audio is not available for this clip"],
        )
    if not args.wesep_command:
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B4",
            status="ready",
            artifacts={"audio": str(audio_path), "enrollment_dir": clip.enrollment_dir},
            notes=["enrollment exists but no WeSep command was provided"],
        )
    exp_dir = ensure_dir(clip_work / "B4_registered_tse")
    result_dir = ensure_dir(clip_result / "B4_registered_tse")
    enrollment_files = sorted(Path(clip.enrollment_dir).glob("*.wav"))
    artifacts = {"audio": str(audio_path), "enrollment_dir": clip.enrollment_dir, "outputs": []}
    for enrollment in enrollment_files:
        speaker_id = enrollment.stem
        output_wav = exp_dir / f"{speaker_id}_tse.wav"
        run_command(
            [
                sys.executable,
                str(Path(args.code_root) / "scripts" / "run_wesep_tse.py"),
                "--mixed-audio",
                str(audio_path),
                "--enrollment-audio",
                str(enrollment),
                "--speaker-id",
                speaker_id,
                "--output-wav",
                str(output_wav),
                "--metadata-out",
                str(result_dir / f"{speaker_id}_tse_metadata.json"),
                "--command",
                *args.wesep_command,
            ],
            env=env,
            log_path=log_path,
            stage=f"{clip.clip_id}:B4_wesep_{speaker_id}",
        )
        artifacts["outputs"].append(str(output_wav))
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B4",
        status="completed",
        artifacts=artifacts,
        metrics={"tse_output_count": len(artifacts["outputs"])},
    )


def run_b5(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
) -> dict[str, Any]:
    video = video_source(clip)
    if not video:
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B5",
            status="not_applicable",
            notes=["video is missing"],
        )
    candidates = [
        clip_work / "B2_visual_active_speaker" / "utterances.json",
        clip_work / "B1_asr_diarization" / "utterances.json",
        clip_work / "B0_mixed_asr" / "utterances.json",
    ]
    source_utterances = next((path for path in candidates if path.exists()), None)
    if not source_utterances:
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B5",
            status="skipped",
            notes=["no utterances are available for VLM windowing"],
        )
    exp_dir = ensure_dir(clip_work / "B5_vlm_video_windows")
    result_dir = ensure_dir(clip_result / "B5_vlm_video_windows")
    target_utterances = select_vlm_targets(source_utterances, exp_dir / "vlm_window_targets.json", max_windows=args.max_vlm_windows)
    windows = plan_vlm_windows(
        load_utterances(target_utterances),
        video_path=video,
        out_dir=exp_dir / "windows",
        clip_id=clip.clip_id,
        pre_roll=args.vlm_pre_roll,
        post_roll=args.vlm_post_roll,
        max_duration=args.vlm_max_duration,
    )
    write_vlm_window_plan(windows, result_dir / "vlm_window_plan.json")
    window_results = extract_vlm_windows(windows, dry_run=args.vlm_dry_run)
    write_json(result_dir / "vlm_window_results.json", window_results)
    vlm_responses = []
    if args.vlm_batch_command:
        response = run_external_llm_command(
            command=args.vlm_batch_command,
            prompt=json.dumps(
                {
                    "task": "video_language_subtitle_context_batch",
                    "clip_id": clip.clip_id,
                    "windows": window_results,
                    "instructions": [
                        "Inspect each video window as short video, not a still-only image.",
                        "Return JSON with key responses: list of objects containing window_id, visible_context, active_speaker_hint, subtitle_hint, highlight_hint, confidence.",
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            output_dir=result_dir / "vlm_logs",
            item_id="vlm_batch",
            timeout_seconds=args.vlm_timeout_seconds,
        )
        if isinstance(response, dict) and isinstance(response.get("responses"), list):
            vlm_responses = response["responses"]
        elif isinstance(response, list):
            vlm_responses = response
        else:
            vlm_responses = [{"window_id": None, "response": response, "risk_flags": ["unexpected_vlm_batch_shape"]}]
        write_json(result_dir / "vlm_responses.json", vlm_responses)
    elif args.vlm_command:
        for window in window_results:
            response = run_external_llm_command(
                command=args.vlm_command,
                prompt=json.dumps(
                    {
                        "task": "video_language_subtitle_context",
                        "clip_id": clip.clip_id,
                        "window": window,
                        "instructions": [
                            "Describe visible speaker/activity evidence.",
                            "State whether video context supports or conflicts with the subtitle text.",
                            "Return JSON with visible_context, active_speaker_hint, subtitle_hint, highlight_hint, confidence.",
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                output_dir=result_dir / "vlm_logs",
                item_id=str(window.get("window_id")),
                timeout_seconds=args.vlm_timeout_seconds,
            )
            vlm_responses.append({"window_id": window.get("window_id"), "response": response})
        write_json(result_dir / "vlm_responses.json", vlm_responses)
    prompt_bundle = {
        "clip_id": clip.clip_id,
        "experiment_id": "B5",
        "source_utterances": str(source_utterances),
        "window_results": window_results,
        "vlm_command": args.vlm_command,
        "vlm_batch_command": args.vlm_batch_command,
        "prompt": (
            "For each video window, inspect who appears to be speaking, visible context, "
            "screen/action evidence, and whether the subtitle should be highlighted."
        ),
    }
    write_json(result_dir / "vlm_prompt_bundle.json", prompt_bundle)
    vlm_error_count = sum(
        1
        for item in vlm_responses
        if isinstance(item, dict) and (item.get("error") or item.get("risk_flags") or item.get("returncode") not in {None, 0})
    )
    if (args.vlm_command or args.vlm_batch_command) and vlm_responses:
        vlm_status = "partial" if vlm_error_count else "completed"
    else:
        vlm_status = "ready"
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B5",
        status=vlm_status,
        metrics={"window_count": len(window_results), "vlm_response_count": len(vlm_responses), "vlm_error_count": vlm_error_count},
        artifacts={
            "target_utterances": str(target_utterances),
            "window_plan": str(result_dir / "vlm_window_plan.json"),
            "window_results": str(result_dir / "vlm_window_results.json"),
            "prompt_bundle": str(result_dir / "vlm_prompt_bundle.json"),
            "vlm_responses": str(result_dir / "vlm_responses.json") if vlm_responses else None,
            "windows_dir": str(exp_dir / "windows"),
        },
        notes=[
            "actual video windows are prepared",
            "VLM command executed" if (args.vlm_command or args.vlm_batch_command) else "set VLM command in notebook to run an actual VLM model/API",
        ],
    )


def run_b6(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
    audio_path: Path | None,
) -> dict[str, Any]:
    candidates = [
        clip_work / "B1_asr_diarization" / "utterances.json",
        clip_work / "B0_mixed_asr" / "utterances.json",
    ]
    source_utterances = next((path for path in candidates if path.exists()), None)
    if not source_utterances:
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B6",
            status="skipped",
            notes=["no B1/B0 utterances are available"],
        )
    exp_dir = ensure_dir(clip_work / "B6_llm_refinement")
    result_dir = ensure_dir(clip_result / "B6_llm_refinement")
    utterances = load_utterances(source_utterances)
    if args.llm_batch_command:
        response = run_external_llm_command(
            command=args.llm_batch_command,
            prompt=json.dumps(
                {
                    "task": "subtitle_refinement_batch",
                    "clip_id": clip.clip_id,
                    "instructions": [
                        "Refine ASR text into readable subtitles.",
                        "Do not add information not present in raw_text.",
                        "Do not change timestamps or speaker IDs.",
                        "Return JSON with key rows: list of objects containing utt_id, readable_text, subtitle_text, notes, risk_flags.",
                    ],
                    "utterances": [utterance.to_dict() for utterance in utterances],
                },
                ensure_ascii=False,
                indent=2,
            ),
            output_dir=result_dir / "llm_logs",
            item_id="llm_batch",
            timeout_seconds=args.llm_timeout_seconds,
        )
        rows = normalize_batch_llm_rows(response, utterances)
    elif args.llm_command:
        rows = []
        for utterance in utterances:
            response = run_external_llm_command(
                command=args.llm_command,
                prompt=make_refinement_prompt(utterance),
                output_dir=result_dir / "llm_logs",
                item_id=utterance.utt_id,
                timeout_seconds=args.llm_timeout_seconds,
            )
            readable = response.get("readable_text", utterance.raw_text)
            subtitle = response.get("subtitle_text", readable)
            report = assess_content_preservation(utterance.raw_text, subtitle)
            rows.append(
                {
                    "utt_id": utterance.utt_id,
                    "readable_text": readable,
                    "subtitle_text": subtitle,
                    "notes": response.get("notes", ""),
                    "risk_flags": sorted(set(response.get("risk_flags", []) + report.risk_flags)),
                    "preservation": report.to_dict(),
                }
            )
    else:
        rows = refine_utterances_dry_run(utterances)
    write_json(result_dir / "llm_refinement_rows.json", rows)
    refined = apply_llm_rows(utterances, rows)
    refined_path = exp_dir / "utterances.json"
    write_utterance_json(refined_path, refined)
    bundle = write_subtitle_bundle(
        clip=clip,
        experiment_id="B6",
        utterances_path=refined_path,
        out_dir=result_dir,
        audio_path=audio_path,
        include_preview=preview_enabled(args, "B6"),
        preview_max_duration_seconds=positive_float_or_none(args.max_preview_duration_seconds),
    )
    high_risk_count = sum(1 for row in rows if row.get("risk_flags"))
    asr_eval = write_text_eval(
        reference_utterances=clip.reference_utterances_path,
        hypothesis_utterances=refined_path,
        out_dir=result_dir,
    )
    metrics: dict[str, Any] = {
        "llm": {"row_count": len(rows), "high_risk_count": high_risk_count},
        "subtitle_quality": bundle["subtitle_quality"],
    }
    if asr_eval:
        metrics["asr"] = asr_eval
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B6",
        status="partial" if high_risk_count else "completed",
        metrics=metrics,
        artifacts={"llm_rows": str(result_dir / "llm_refinement_rows.json"), **bundle["artifacts"]},
        notes=["dry-run whitespace normalization" if not (args.llm_command or args.llm_batch_command) else "external LLM command used"],
    )


def run_b7(
    *,
    args: argparse.Namespace,
    clip: DynamicClipRecord,
    clip_work: Path,
    clip_result: Path,
    audio_path: Path | None,
) -> dict[str, Any]:
    candidates = [
        ("B6", clip_work / "B6_llm_refinement" / "utterances.json"),
        ("B2", clip_work / "B2_visual_active_speaker" / "utterances.json"),
        ("B1", clip_work / "B1_asr_diarization" / "utterances.json"),
        ("B0", clip_work / "B0_mixed_asr" / "utterances.json"),
    ]
    source_label, source_path = next(((label, path) for label, path in candidates if path.exists()), (None, None))
    if source_path is None:
        return new_experiment_row(
            run_name=args.run_name,
            clip_id=clip.clip_id,
            dataset_id=clip.dataset_id,
            language=clip.language,
            domain=clip.domain,
            experiment_id="B7",
            status="skipped",
            notes=["no candidate utterances are available"],
        )
    exp_dir = ensure_dir(clip_work / "B7_full_ensemble")
    result_dir = ensure_dir(clip_result / "B7_full_ensemble")
    applicable = component_applicability(args, clip, audio_path=audio_path)
    components = component_availability(args, clip_work, clip_result)
    missing_required = [key for key, is_applicable in applicable.items() if is_applicable and not components.get(key)]
    utterances = []
    for utterance in load_utterances(source_path):
        flags = dict(utterance.flags)
        flags["ensemble_source"] = source_label
        flags["ensemble_components"] = components
        flags["ensemble_applicable_components"] = applicable
        flags["ensemble_missing_required_components"] = missing_required
        utterances.append(replace(utterance, flags=flags))
    final_path = exp_dir / "utterances.json"
    write_utterance_json(final_path, utterances)
    write_json(
        result_dir / "ensemble_audit.json",
        {
            "source": source_label,
            "components": components,
            "applicable_components": applicable,
            "missing_required_components": missing_required,
        },
    )
    bundle = write_subtitle_bundle(
        clip=clip,
        experiment_id="B7",
        utterances_path=final_path,
        out_dir=result_dir,
        audio_path=audio_path,
        include_preview=preview_enabled(args, "B7"),
        preview_max_duration_seconds=positive_float_or_none(args.max_preview_duration_seconds),
    )
    asr_eval = write_text_eval(
        reference_utterances=clip.reference_utterances_path,
        hypothesis_utterances=final_path,
        out_dir=result_dir,
    )
    metrics: dict[str, Any] = {
        "components": components,
        "applicable_components": applicable,
        "missing_required_components": missing_required,
        "subtitle_quality": bundle["subtitle_quality"],
    }
    if asr_eval:
        metrics["asr"] = asr_eval
    return new_experiment_row(
        run_name=args.run_name,
        clip_id=clip.clip_id,
        dataset_id=clip.dataset_id,
        language=clip.language,
        domain=clip.domain,
        experiment_id="B7",
        status="partial" if missing_required else "completed",
        metrics=metrics,
        artifacts={"ensemble_audit": str(result_dir / "ensemble_audit.json"), **bundle["artifacts"]},
        notes=["full ensemble uses best available completed components; missing required applicable components are recorded in ensemble_audit"],
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/content/drive/MyDrive/research/youtube_speaker_subtitle")
    parser.add_argument("--code-root")
    parser.add_argument("--dynamic-root")
    parser.add_argument("--registry")
    parser.add_argument("--run-name")
    parser.add_argument("--experiment", action="append", help="Experiment IDs, e.g. B0,B1 or repeated values.")
    parser.add_argument("--clip-id", action="append", help="Restrict to one or more clip IDs.")
    parser.add_argument("--max-media-clips", type=int, default=4)
    parser.add_argument("--max-separation-clips", type=int, default=3)
    parser.add_argument("--max-audio-duration-seconds", type=float)
    parser.add_argument("--whisperx-model", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--asr-device", default="cuda")
    parser.add_argument("--pyannote-model", default="pyannote/speaker-diarization-community-1")
    parser.add_argument("--run-speechbrain-separation", action="store_true")
    parser.add_argument("--separate-all-media", action="store_true")
    parser.add_argument("--separated-asr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speechbrain-model", default="speechbrain/sepformer-wsj02mix")
    parser.add_argument("--wesep-command", nargs="+")
    parser.add_argument("--llm-command", nargs="+")
    parser.add_argument("--llm-batch-command-json")
    parser.add_argument("--llm-timeout-seconds", type=int)
    parser.add_argument("--vlm-command", nargs="+")
    parser.add_argument("--vlm-batch-command-json")
    parser.add_argument("--vlm-timeout-seconds", type=int)
    parser.add_argument("--max-vlm-windows", type=int, default=8)
    parser.add_argument("--vlm-pre-roll", type=float, default=3.0)
    parser.add_argument("--vlm-post-roll", type=float, default=3.0)
    parser.add_argument("--vlm-max-duration", type=float, default=12.0)
    parser.add_argument("--vlm-dry-run", action="store_true")
    parser.add_argument("--create-previews", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preview-experiment", action="append", help="Restrict preview MP4 rendering to selected experiments.")
    parser.add_argument("--max-preview-duration-seconds", type=float)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-cpu-asr", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--soft-fail", action="store_true")
    parser.add_argument("--full-run", action="store_true", help="Require real B1/B3/B5/B6/B7 execution instead of pilot fallbacks.")
    args = parser.parse_args()
    args.llm_batch_command = parse_command_json(args.llm_batch_command_json, option_name="--llm-batch-command-json")
    args.vlm_batch_command = parse_command_json(args.vlm_batch_command_json, option_name="--vlm-batch-command-json")

    project_root = Path(args.project_root)
    args.code_root = str(Path(args.code_root) if args.code_root else project_root / "code" / "youtube_subtitle_pipeline")
    dynamic_root = Path(args.dynamic_root) if args.dynamic_root else project_root / "01_data" / "dynamic_video_pilot"
    registry_path = Path(args.registry) if args.registry else dynamic_root / "manifests" / "dynamic_clip_registry.json"
    args.run_name = args.run_name or f"dynamic_b0_b7_{utc_now_iso().replace(':', '').replace('+0000', 'Z')}"
    work_root = ensure_dir(project_root / "02_work" / "dynamic_video_pilot" / args.run_name)
    result_root = ensure_dir(project_root / "05_results" / "dynamic_video_pilot" / args.run_name)
    log_path = result_root / "run.log"
    status_path = result_root / "status.json"
    error_path = result_root / "last_error.json"
    if error_path.exists():
        error_path.unlink()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(args.code_root) / "src")
    detected_gpu = gpu_name()
    model = choose_whisperx_model(args.whisperx_model, detected_gpu)
    experiment_ids = normalize_experiment_ids(args.experiment)

    checks = {
        "project_root_exists": project_root.exists(),
        "code_root_exists": Path(args.code_root).exists(),
        "registry_exists": registry_path.exists(),
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "gpu_detected": detected_gpu is not None,
        "hf_token_present": bool(env.get("HF_TOKEN")),
        "whisperx_importable": check_import("whisperx")
        if "B0" in experiment_ids or ("B3" in experiment_ids and args.run_speechbrain_separation and args.separated_asr)
        else True,
        "pyannote_importable": check_import("pyannote.audio") if "B1" in experiment_ids else True,
        "speechbrain_importable": check_import("speechbrain") if args.run_speechbrain_separation else True,
        "torchaudio_importable": check_import("torchaudio") if args.run_speechbrain_separation else True,
    }
    blocking = []
    if not checks["code_root_exists"]:
        blocking.append("CODE_ROOT is missing.")
    if not checks["registry_exists"]:
        blocking.append("dynamic clip registry is missing. Run notebook 04 first.")
    if not checks["ffmpeg_available"]:
        blocking.append("ffmpeg is required.")
    if not checks["gpu_detected"] and not args.allow_cpu_asr and ("B0" in experiment_ids or "B1" in experiment_ids):
        blocking.append("GPU runtime is recommended/required for ASR. Use --allow-cpu-asr only intentionally.")
    if "B1" in experiment_ids and not checks["hf_token_present"]:
        blocking.append("HF_TOKEN is required for pyannote diarization.")
    if ("B0" in experiment_ids or ("B3" in experiment_ids and args.run_speechbrain_separation and args.separated_asr)) and not checks["whisperx_importable"]:
        blocking.append("whisperx is not importable.")
    if "B1" in experiment_ids and not checks["pyannote_importable"]:
        blocking.append("pyannote.audio is not importable.")
    if args.run_speechbrain_separation and not checks["speechbrain_importable"]:
        blocking.append("speechbrain is not importable but separation execution was requested.")
    if args.run_speechbrain_separation and not checks["torchaudio_importable"]:
        blocking.append("torchaudio is not importable but separation execution was requested.")
    if args.full_run:
        if "B3" in experiment_ids and not args.run_speechbrain_separation:
            blocking.append("FULL_RUN requires RUN_SPEECHBRAIN_SEPARATION=True for B3.")
        if "B3" in experiment_ids and not args.separated_asr:
            blocking.append("FULL_RUN requires SEPARATED_ASR=True so separated sources are transcribed.")
        if "B5" in experiment_ids and args.vlm_dry_run:
            blocking.append("FULL_RUN cannot use VLM_DRY_RUN=True.")
        if "B5" in experiment_ids and not (args.vlm_command or args.vlm_batch_command):
            blocking.append("FULL_RUN requires VLM_COMMAND or VLM_BATCH_COMMAND_JSON for B5.")
        if "B6" in experiment_ids and not (args.llm_command or args.llm_batch_command):
            blocking.append("FULL_RUN requires LLM_COMMAND or LLM_BATCH_COMMAND_JSON for B6.")

    preflight = {
        "success": not blocking,
        "created_at": utc_now_iso(),
        "run_name": args.run_name,
        "project_root": str(project_root),
        "code_root": args.code_root,
        "dynamic_root": str(dynamic_root),
        "registry": str(registry_path),
        "work_root": str(work_root),
        "result_root": str(result_root),
        "detected_gpu": detected_gpu,
        "whisperx_model": model,
        "experiments": sorted(experiment_ids),
        "full_run": args.full_run,
        "checks": checks,
        "blocking_issues": blocking,
    }
    write_json(result_root / "preflight.json", preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2), flush=True)

    if blocking:
        if not args.soft_fail:
            raise SystemExit(1)
        write_json(status_path, {"success": False, "stage": "preflight", "message": "blocking preflight issues", **preflight})
        return 0
    if args.preflight_only:
        write_json(status_path, {"success": True, "stage": "preflight", "message": "preflight only", **preflight})
        return 0

    rows: list[dict[str, Any]] = []
    try:
        write_progress_snapshot(
            rows=rows,
            result_root=result_root,
            work_root=work_root,
            status_path=status_path,
            run_name=args.run_name,
            stage="running",
        )
        if not args.skip_tests:
            run_command(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                env=env,
                log_path=log_path,
                stage="unit_tests",
                cwd=args.code_root,
            )

        registry = load_clip_registry(registry_path)
        clips = [DynamicClipRecord.from_dict(item) for item in registry.get("clips", [])]
        if args.clip_id:
            wanted = set(args.clip_id)
            clips = [clip for clip in clips if clip.clip_id in wanted]

        media_clips = [clip for clip in clips if media_source(clip) is not None]
        separation_clips = [clip for clip in clips if clip.audio_path and clip.clean_sources_dir]
        selected: list[DynamicClipRecord] = []
        selected.extend(media_clips[: args.max_media_clips])
        for clip in separation_clips[: args.max_separation_clips]:
            if clip.clip_id not in {item.clip_id for item in selected}:
                selected.append(clip)

        for clip in selected:
            clip_work = ensure_dir(work_root / clip.clip_id)
            clip_result = ensure_dir(result_root / "clips" / clip.clip_id)
            audio_path = None
            if media_source(clip):
                try:
                    audio_path = prepare_audio(
                        clip=clip,
                        out_dir=clip_work,
                        env=env,
                        log_path=log_path,
                        overwrite=args.overwrite,
                        max_duration_seconds=positive_float_or_none(args.max_audio_duration_seconds),
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B0", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                    continue

            if "B0" in experiment_ids and audio_path:
                try:
                    add_progress_row(
                        rows,
                        run_b0(
                            args=args,
                            clip=clip,
                            clip_work=clip_work,
                            clip_result=clip_result,
                            audio_path=audio_path,
                            env=env,
                            log_path=log_path,
                            model=model,
                        ),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B0", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

            if "B1" in experiment_ids and audio_path:
                try:
                    add_progress_row(
                        rows,
                        run_b1(
                            args=args,
                            clip=clip,
                            clip_work=clip_work,
                            clip_result=clip_result,
                            audio_path=audio_path,
                            env=env,
                            log_path=log_path,
                        ),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B1", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

            if "B2" in experiment_ids:
                try:
                    add_progress_row(
                        rows,
                        run_b2(args=args, clip=clip, clip_work=clip_work, clip_result=clip_result, audio_path=audio_path),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B2", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

            if "B3" in experiment_ids:
                try:
                    add_progress_row(
                        rows,
                        run_b3(
                            args=args,
                            clip=clip,
                            clip_work=clip_work,
                            clip_result=clip_result,
                            audio_path=audio_path,
                            env=env,
                            log_path=log_path,
                            model=model,
                        ),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B3", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

            if "B4" in experiment_ids:
                try:
                    add_progress_row(
                        rows,
                        run_b4(
                            args=args,
                            clip=clip,
                            clip_work=clip_work,
                            clip_result=clip_result,
                            audio_path=audio_path,
                            env=env,
                            log_path=log_path,
                        ),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B4", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

            if "B5" in experiment_ids:
                try:
                    add_progress_row(
                        rows,
                        run_b5(args=args, clip=clip, clip_work=clip_work, clip_result=clip_result),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B5", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

            if "B6" in experiment_ids:
                try:
                    add_progress_row(
                        rows,
                        run_b6(args=args, clip=clip, clip_work=clip_work, clip_result=clip_result, audio_path=audio_path),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B6", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

            if "B7" in experiment_ids:
                try:
                    add_progress_row(
                        rows,
                        run_b7(args=args, clip=clip, clip_work=clip_work, clip_result=clip_result, audio_path=audio_path),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )
                except Exception as exc:
                    add_progress_row(
                        rows,
                        row_from_exception(args=args, clip=clip, experiment_id="B7", exc=exc),
                        result_root=result_root,
                        work_root=work_root,
                        status_path=status_path,
                        run_name=args.run_name,
                        current_clip=clip.clip_id,
                    )

        report_artifacts = write_research_report_bundle(rows, result_root)
        full_completeness = full_run_completeness(rows) if args.full_run else {"passed": True, "problem_count": 0, "problem_rows": []}
        status = {
            "success": bool(full_completeness["passed"]),
            "stage": "done",
            "message": "dynamic B0-B7 full run completed" if args.full_run else "dynamic B0-B7 run completed",
            "run_name": args.run_name,
            "full_run": args.full_run,
            "full_run_completeness": full_completeness,
            "result_root": str(result_root),
            "work_root": str(work_root),
            "row_count": len(rows),
            "report_artifacts": report_artifacts,
            "status_path": str(status_path),
        }
        write_json(status_path, status)
        print("\nDONE")
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0 if (status["success"] or args.soft_fail) else 1
    except Exception as exc:
        error = {
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "log_path": str(log_path),
            "status_path": str(status_path),
        }
        write_json(error_path, error)
        write_json(
            status_path,
            {
                "success": False,
                "stage": getattr(exc, "stage", "unknown"),
                "message": str(exc),
                "error_path": str(error_path),
                "log_path": str(log_path),
            },
        )
        print("\nDYNAMIC RUN FAILED")
        print(json.dumps(error, ensure_ascii=False, indent=2))
        return 0 if args.soft_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
