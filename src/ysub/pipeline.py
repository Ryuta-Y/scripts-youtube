"""Experiment orchestration helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .adjudication import AdjudicationPolicy, select_best_candidate
from .adapters.asr import ExternalASRAdapter
from .adapters.base import AdapterConfig
from .adapters.diarization import ExternalDiarizationAdapter
from .adapters.tse import ExternalTSEAdapter
from .config import RunConfig, validate_config
from .fusion import fuse_words_and_turns
from .io import ensure_dir, read_json, utc_now_iso, write_json, write_jsonl
from .manifest import validate_manifest
from .metrics import cer, wer
from .paths import ProjectLayout, make_run_id
from .report import summarize_decisions, summarize_utterances, write_markdown_report
from .schemas import Candidate, Decision, load_turns, load_words


@dataclass(frozen=True)
class RunContext:
    project_root: Path
    run_id: str
    run_dir: Path
    config: RunConfig
    manifest_path: Path | None = None

    @property
    def trace_path(self) -> Path:
        return self.run_dir / "trace" / "events.jsonl"

    def record_event(self, event_type: str, payload: dict[str, Any]) -> None:
        existing = []
        if self.trace_path.exists():
            from .io import read_jsonl

            existing = read_jsonl(self.trace_path)
        existing.append(
            {
                "time": utc_now_iso(),
                "run_id": self.run_id,
                "event_type": event_type,
                "payload": payload,
            }
        )
        write_jsonl(self.trace_path, existing)


def create_run_context(
    *,
    project_root: str | Path,
    config_path: str | Path,
    manifest_path: str | Path | None = None,
    label: str | None = None,
    run_id: str | None = None,
) -> RunContext:
    config = validate_config(read_json(config_path))
    if manifest_path:
        validate_manifest(read_json(manifest_path))
    layout = ProjectLayout.from_root(project_root)
    layout.create()
    resolved_run_id = run_id or make_run_id(label or config.run_label)
    run_dir = layout.create_run(
        resolved_run_id,
        {
            "config_path": str(Path(config_path).resolve()),
            "manifest_path": str(Path(manifest_path).resolve()) if manifest_path else None,
            "config": config.to_dict(),
        },
    )
    if manifest_path:
        write_json(run_dir / "input_manifest.json", read_json(manifest_path))
    write_json(run_dir / "config_snapshot.json", config.to_dict())
    ctx = RunContext(
        project_root=layout.root,
        run_id=resolved_run_id,
        run_dir=run_dir,
        config=config,
        manifest_path=Path(manifest_path).resolve() if manifest_path else None,
    )
    ctx.record_event("run_created", {"run_dir": str(run_dir)})
    return ctx


def load_run_context(*, project_root: str | Path, run_id: str) -> RunContext:
    layout = ProjectLayout.from_root(project_root)
    run_dir = layout.run_dir(run_id)
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    manifest_path = run_dir / "input_manifest.json"
    return RunContext(
        project_root=layout.root,
        run_id=run_id,
        run_dir=run_dir,
        config=validate_config(read_json(config_path)),
        manifest_path=manifest_path if manifest_path.exists() else None,
    )


def _adapter_config_from_spec(spec) -> AdapterConfig:
    return AdapterConfig(
        name=spec.name,
        model_name=spec.model_name,
        command=spec.command,
        timeout_seconds=spec.timeout_seconds,
        metadata=spec.metadata,
    )


def run_asr_adapter(
    ctx: RunContext,
    *,
    audio_path: str | Path,
    adapter_name: str | None = None,
    adapter_index: int = 0,
    candidate_id: str | None = None,
) -> Candidate:
    spec = ctx.config.adapter("asr", name=adapter_name, index=adapter_index)
    adapter = ExternalASRAdapter(_adapter_config_from_spec(spec))
    cid = candidate_id or f"asr_{spec.name}"
    candidate = adapter.transcribe(
        audio_path=audio_path,
        output_dir=ctx.run_dir / "asr" / cid,
        candidate_id=cid,
        language=ctx.config.language,
    )
    path = ctx.run_dir / "candidates" / f"{cid}.json"
    write_json(path, candidate.to_dict())
    ctx.record_event("asr_candidate", {"candidate_path": str(path)})
    return candidate


def run_diarization_adapter(
    ctx: RunContext,
    *,
    audio_path: str | Path,
    adapter_name: str | None = None,
    adapter_index: int = 0,
    candidate_id: str | None = None,
) -> Candidate:
    spec = ctx.config.adapter("diarization", name=adapter_name, index=adapter_index)
    adapter = ExternalDiarizationAdapter(_adapter_config_from_spec(spec))
    cid = candidate_id or f"diarization_{spec.name}"
    candidate = adapter.diarize(
        audio_path=audio_path,
        output_dir=ctx.run_dir / "diarization" / cid,
        candidate_id=cid,
    )
    path = ctx.run_dir / "candidates" / f"{cid}.json"
    write_json(path, candidate.to_dict())
    ctx.record_event("diarization_candidate", {"candidate_path": str(path)})
    return candidate


def run_tse_adapter(
    ctx: RunContext,
    *,
    mixed_audio_path: str | Path,
    enrollment_audio_path: str | Path,
    speaker_id: str,
    adapter_name: str | None = None,
    adapter_index: int = 0,
    candidate_id: str | None = None,
) -> Candidate:
    spec = ctx.config.adapter("tse", name=adapter_name, index=adapter_index)
    adapter = ExternalTSEAdapter(_adapter_config_from_spec(spec))
    cid = candidate_id or f"tse_{spec.name}_{speaker_id}"
    candidate = adapter.extract(
        mixed_audio_path=mixed_audio_path,
        enrollment_audio_path=enrollment_audio_path,
        output_dir=ctx.run_dir / "separation" / cid,
        candidate_id=cid,
        speaker_id=speaker_id,
    )
    path = ctx.run_dir / "candidates" / f"{cid}.json"
    write_json(path, candidate.to_dict())
    ctx.record_event("tse_candidate", {"candidate_path": str(path)})
    return candidate


def run_baseline_fusion(
    ctx: RunContext,
    *,
    words_path: str | Path,
    turns_path: str | Path,
    video_id: str,
    max_gap: float = 0.8,
) -> Path:
    words = load_words(read_json(words_path))
    turns = load_turns(read_json(turns_path))
    utterances = fuse_words_and_turns(words, turns, video_id=video_id, max_gap=max_gap)
    out = ctx.run_dir / "adjudication" / "fused_utterances.json"
    write_json(out, [utterance.to_dict() for utterance in utterances])
    report = ctx.run_dir / "reports" / "fusion_summary.md"
    write_markdown_report(
        report,
        title="Fusion Summary",
        sections={
            "Inputs": f"- words: `{words_path}`\n- turns: `{turns_path}`",
            "Summary": str(summarize_utterances(utterances)),
        },
    )
    ctx.record_event("baseline_fusion", {"utterances_path": str(out), "report_path": str(report)})
    return out


def load_candidates(paths: list[str | Path]) -> list[Candidate]:
    candidates = []
    for path in paths:
        data = read_json(path)
        if isinstance(data, list):
            candidates.extend(Candidate.from_dict(item) for item in data)
        else:
            candidates.append(Candidate.from_dict(data))
    return candidates


def run_adjudication(
    ctx: RunContext,
    *,
    candidate_paths: list[str | Path],
    item_id: str = "global",
    min_score: float = 0.0,
    min_margin: float = 0.05,
) -> Path:
    candidates = load_candidates(candidate_paths)
    decision = select_best_candidate(
        item_id=item_id,
        candidates=candidates,
        policy=AdjudicationPolicy(min_score=min_score, min_margin=min_margin),
        evidence={"candidate_paths": [str(path) for path in candidate_paths]},
    )
    out = ctx.run_dir / "adjudication" / f"{item_id}_decision.json"
    write_json(out, decision.to_dict())
    summary = summarize_decisions([decision])
    write_json(ctx.run_dir / "metrics" / f"{item_id}_decision_summary.json", summary)
    ctx.record_event("adjudication", {"decision_path": str(out), "summary": summary})
    return out


def evaluate_text_pair(
    ctx: RunContext,
    *,
    ref_text: str,
    hyp_text: str,
    output_name: str = "text_metrics",
) -> Path:
    metrics = {
        "wer": wer(ref_text, hyp_text),
        "cer": cer(ref_text, hyp_text),
        "ref_length_words": len(ref_text.split()),
        "hyp_length_words": len(hyp_text.split()),
    }
    out = ctx.run_dir / "metrics" / f"{output_name}.json"
    write_json(out, metrics)
    ctx.record_event("evaluate_text_pair", {"metrics_path": str(out), "metrics": metrics})
    return out


def write_run_report(ctx: RunContext) -> Path:
    run_manifest = read_json(ctx.run_dir / "run_manifest.json")
    trace_events = []
    if ctx.trace_path.exists():
        from .io import read_jsonl

        trace_events = read_jsonl(ctx.trace_path)
    sections = {
        "Run": f"- run_id: `{ctx.run_id}`\n- root: `{ctx.project_root}`",
        "Config": "```json\n"
        + json.dumps(run_manifest.get("config"), ensure_ascii=False, indent=2)
        + "\n```",
        "Trace": f"{len(trace_events)} events recorded.",
        "Important Rule": "Service outputs are candidates or pseudo-labels, not ground truth.",
    }
    out = ctx.run_dir / "reports" / "run_report.md"
    write_markdown_report(out, title="Run Report", sections=sections)
    ctx.record_event("run_report", {"report_path": str(out)})
    return out


def create_demo_words_turns(run_dir: str | Path) -> dict[str, str]:
    """Create small deterministic ASR/diarization files for smoke tests."""
    root = ensure_dir(run_dir)
    words = [
        {"word": "hello", "start": 0.0, "end": 0.3, "asr_confidence": 0.95},
        {"word": "there", "start": 0.35, "end": 0.7, "asr_confidence": 0.9},
        {"word": "yes", "start": 1.0, "end": 1.2, "asr_confidence": 0.85},
    ]
    turns = [
        {"speaker_id": "speaker_A", "start": 0.0, "end": 0.8, "confidence": 0.9},
        {"speaker_id": "speaker_B", "start": 0.95, "end": 1.5, "confidence": 0.88},
    ]
    words_path = root / "demo_words.json"
    turns_path = root / "demo_turns.json"
    write_json(words_path, words)
    write_json(turns_path, turns)
    return {"words": str(words_path), "turns": str(turns_path)}
