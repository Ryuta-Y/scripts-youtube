"""Research reporting helpers for dynamic-video B0-B7 experiments."""

from __future__ import annotations

import csv
import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import ensure_dir, utc_now_iso, write_json


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    name: str
    description: str
    primary_question: str
    required_inputs: list[str] = field(default_factory=list)
    expected_outputs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "description": self.description,
            "primary_question": self.primary_question,
            "required_inputs": self.required_inputs,
            "expected_outputs": self.expected_outputs,
        }


def default_experiment_specs() -> list[ExperimentSpec]:
    return [
        ExperimentSpec(
            experiment_id="B0",
            name="Mixed Audio ASR",
            description="Run ASR on the original mixed audio without speaker attribution.",
            primary_question="How much transcript quality is available from audio alone?",
            required_inputs=["audio_or_video"],
            expected_outputs=["words", "utterances", "srt", "script", "preview", "asr_eval_if_reference"],
        ),
        ExperimentSpec(
            experiment_id="B1",
            name="ASR + Diarization",
            description="Fuse mixed-audio ASR words with pyannote speaker turns.",
            primary_question="Does diarization make the transcript usable as who-said-what subtitles?",
            required_inputs=["audio_or_video", "hf_token", "pyannote"],
            expected_outputs=["speaker_turns", "speaker_attributed_utterances", "srt", "script", "preview"],
        ),
        ExperimentSpec(
            experiment_id="B2",
            name="B1 + Visual Active Speaker",
            description="Attach face-track active-speaker evidence to B1 utterances.",
            primary_question="Can visual speaker evidence explain or improve speaker attribution?",
            required_inputs=["B1_utterances", "active_speaker_labels"],
            expected_outputs=["utterances_with_visual_evidence", "active_speaker_summary"],
        ),
        ExperimentSpec(
            experiment_id="B3",
            name="B1 + Speech Separation",
            description="Run blind source separation and preserve separated streams for ASR/evaluation.",
            primary_question="Does separating the mixture improve overlapped or noisy speech handling?",
            required_inputs=["audio", "separation_model_optional", "clean_sources_optional"],
            expected_outputs=["separated_sources", "separation_metrics_if_reference", "separated_asr_subtitles"],
        ),
        ExperimentSpec(
            experiment_id="B4",
            name="B1 + Registered-Speaker TSE",
            description="Run target-speaker extraction when enrollment audio is registered.",
            primary_question="Can known-speaker enrollment produce better per-speaker subtitles?",
            required_inputs=["audio", "enrollment_audio", "tse_command"],
            expected_outputs=["target_speaker_audio", "speaker_verified_tse_artifacts"],
        ),
        ExperimentSpec(
            experiment_id="B5",
            name="B1 + VLM",
            description="Cut short video windows around uncertain utterances for video-language evidence.",
            primary_question="Can video context resolve uncertain speaker/text/highlight decisions?",
            required_inputs=["video", "B1_or_B0_utterances"],
            expected_outputs=["vlm_windows", "vlm_prompt_bundle", "vlm_responses_if_command_configured"],
        ),
        ExperimentSpec(
            experiment_id="B6",
            name="B1 + LLM Subtitle Refinement",
            description="Apply constrained LLM-style subtitle text refinement with preservation checks.",
            primary_question="Can language context make subtitles more readable without hallucinating?",
            required_inputs=["B1_or_B0_utterances"],
            expected_outputs=["refined_utterances", "preservation_report", "srt", "script", "preview"],
        ),
        ExperimentSpec(
            experiment_id="B7",
            name="Full Multimodal Ensemble",
            description="Combine the best available ASR, diarization, separation/TSE, VLM, and LLM artifacts.",
            primary_question="What is the best end-to-end result when all available evidence is recorded?",
            required_inputs=["B1", "B2_optional", "B3_optional", "B4_optional", "B5_optional", "B6_optional"],
            expected_outputs=["final_utterances", "final_subtitles", "result_pack", "ensemble_audit"],
        ),
    ]


def experiment_specs_by_id() -> dict[str, ExperimentSpec]:
    return {spec.experiment_id: spec for spec in default_experiment_specs()}


def new_experiment_row(
    *,
    run_name: str,
    clip_id: str,
    dataset_id: str,
    experiment_id: str,
    status: str,
    language: str | None = None,
    domain: str | None = None,
    metrics: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    spec = experiment_specs_by_id().get(experiment_id)
    return {
        "run_name": run_name,
        "created_at": utc_now_iso(),
        "clip_id": clip_id,
        "dataset_id": dataset_id,
        "language": language,
        "domain": domain,
        "experiment_id": experiment_id,
        "experiment_name": spec.name if spec else experiment_id,
        "status": status,
        "metrics": dict(metrics or {}),
        "artifacts": dict(artifacts or {}),
        "notes": list(notes or []),
    }


def _metric(row: dict[str, Any], key: str) -> Any:
    current: Any = row.get("metrics", {})
    for part in key.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def summarize_experiment_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    by_experiment: dict[str, int] = {}
    by_dataset: dict[str, int] = {}
    completed = [row for row in rows if row.get("status") in {"completed", "partial", "ready"}]
    failed = [row for row in rows if row.get("status") == "failed"]
    skipped = [row for row in rows if row.get("status") == "skipped"]
    not_applicable = [row for row in rows if row.get("status") == "not_applicable"]
    for row in rows:
        by_status[str(row.get("status", "unknown"))] = by_status.get(str(row.get("status", "unknown")), 0) + 1
        by_experiment[str(row.get("experiment_id", "unknown"))] = by_experiment.get(str(row.get("experiment_id", "unknown")), 0) + 1
        by_dataset[str(row.get("dataset_id", "unknown"))] = by_dataset.get(str(row.get("dataset_id", "unknown")), 0) + 1

    wer_values = [float(value) for row in rows if (value := _metric(row, "asr.wer")) is not None]
    cer_values = [float(value) for row in rows if (value := _metric(row, "asr.cer")) is not None]
    subtitle_values = [
        float(value)
        for row in rows
        if (value := _metric(row, "subtitle_quality.summary.violation_rate")) is not None
    ]
    return {
        "created_at": utc_now_iso(),
        "row_count": len(rows),
        "completed_like_count": len(completed),
        "failed_count": len(failed),
        "skipped_count": len(skipped),
        "not_applicable_count": len(not_applicable),
        "by_status": by_status,
        "by_experiment": by_experiment,
        "by_dataset": by_dataset,
        "mean_wer": sum(wer_values) / len(wer_values) if wer_values else None,
        "mean_cer": sum(cer_values) / len(cer_values) if cer_values else None,
        "mean_subtitle_violation_rate": sum(subtitle_values) / len(subtitle_values) if subtitle_values else None,
    }


def _artifact_summary(artifacts: dict[str, Any]) -> str:
    if not artifacts:
        return ""
    keys = sorted(artifacts)
    return ", ".join(f"{key}={artifacts[key]}" for key in keys[:8] if artifacts.get(key))


def write_experiment_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    fieldnames = [
        "run_name",
        "clip_id",
        "dataset_id",
        "language",
        "domain",
        "experiment_id",
        "experiment_name",
        "status",
        "wer",
        "cer",
        "subtitle_violation_rate",
        "artifact_summary",
        "notes",
    ]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "run_name": row.get("run_name"),
                    "clip_id": row.get("clip_id"),
                    "dataset_id": row.get("dataset_id"),
                    "language": row.get("language"),
                    "domain": row.get("domain"),
                    "experiment_id": row.get("experiment_id"),
                    "experiment_name": row.get("experiment_name"),
                    "status": row.get("status"),
                    "wer": _metric(row, "asr.wer"),
                    "cer": _metric(row, "asr.cer"),
                    "subtitle_violation_rate": _metric(row, "subtitle_quality.summary.violation_rate"),
                    "artifact_summary": _artifact_summary(row.get("artifacts", {})),
                    "notes": "; ".join(row.get("notes", [])),
                }
            )
    return out


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def experiment_rows_to_markdown(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "# Dynamic Video B0-B7 Experiment Report",
        "",
        "## Summary",
        "",
        f"- row_count: {summary.get('row_count')}",
        f"- completed_like_count: {summary.get('completed_like_count')}",
        f"- failed_count: {summary.get('failed_count')}",
        f"- skipped_count: {summary.get('skipped_count')}",
        f"- not_applicable_count: {summary.get('not_applicable_count')}",
        f"- mean_wer: {_fmt(summary.get('mean_wer'))}",
        f"- mean_cer: {_fmt(summary.get('mean_cer'))}",
        f"- mean_subtitle_violation_rate: {_fmt(summary.get('mean_subtitle_violation_rate'))}",
        "",
        "## Experiment Definitions",
        "",
        "| id | name | question | required inputs | expected outputs |",
        "|---|---|---|---|---|",
    ]
    for spec in default_experiment_specs():
        lines.append(
            "| "
            + " | ".join(
                [
                    spec.experiment_id,
                    spec.name,
                    spec.primary_question.replace("|", "\\|"),
                    ", ".join(spec.required_inputs),
                    ", ".join(spec.expected_outputs),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Result Rows",
            "",
            "| clip | dataset | exp | status | WER | CER | subtitle violations | notes |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("clip_id", "")),
                    str(row.get("dataset_id", "")),
                    str(row.get("experiment_id", "")),
                    str(row.get("status", "")),
                    _fmt(_metric(row, "asr.wer")),
                    _fmt(_metric(row, "asr.cer")),
                    _fmt(_metric(row, "subtitle_quality.summary.violation_rate")),
                    "; ".join(row.get("notes", [])).replace("|", "\\|"),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Artifact Index",
            "",
            "| clip | exp | artifacts |",
            "|---|---|---|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row.get('clip_id')} | {row.get('experiment_id')} | "
            f"{html.escape(_artifact_summary(row.get('artifacts', {}))).replace('|', '&#124;')} |"
        )
    return "\n".join(lines) + "\n"


def write_experiment_markdown(rows: list[dict[str, Any]], summary: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    out.write_text(experiment_rows_to_markdown(rows, summary), encoding="utf-8")
    return out


def write_status_chart(summary: dict[str, Any], path: str | Path) -> Path:
    values = summary.get("by_status", {})
    return write_bar_chart(values, path, title="Experiment Status Counts")


def write_metric_chart(rows: list[dict[str, Any]], metric_key: str, path: str | Path, *, title: str) -> Path | None:
    values: dict[str, float] = {}
    for row in rows:
        value = _metric(row, metric_key)
        if value is None:
            continue
        label = f"{row.get('clip_id')} {row.get('experiment_id')}"
        values[label] = float(value)
    if not values:
        return None
    return write_bar_chart(values, path, title=title)


def write_bar_chart(values: dict[str, float | int], path: str | Path, *, title: str) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    items = list(values.items())
    width = 980
    row_h = 28
    top = 54
    left = 260
    right = 40
    height = top + row_h * max(len(items), 1) + 40
    max_value = max([float(v) for _, v in items] + [1.0])
    chart_w = width - left - right
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="20" y="32" font-family="Arial" font-size="22" font-weight="700">{html.escape(title)}</text>',
    ]
    for idx, (label, value) in enumerate(items):
        y = top + idx * row_h
        bar_w = int((float(value) / max_value) * chart_w) if max_value else 0
        color = "#2b6cb0" if idx % 2 == 0 else "#2f855a"
        lines.append(f'<text x="20" y="{y + 18}" font-family="Arial" font-size="13">{html.escape(label[:34])}</text>')
        lines.append(f'<rect x="{left}" y="{y}" width="{bar_w}" height="18" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{left + bar_w + 8}" y="{y + 14}" font-family="Arial" font-size="12">{_fmt(value)}</text>')
    lines.append("</svg>")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_html_dashboard(
    *,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    chart_paths: list[str | Path],
    path: str | Path,
) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    chart_html = "\n".join(
        f'<section><img src="{html.escape(str(chart).replace(chr(92), "/"))}" alt="{html.escape(Path(chart).stem)}"></section>'
        for chart in chart_paths
    )
    table_rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(str(row.get('clip_id', '')))}</td>"
        f"<td>{html.escape(str(row.get('dataset_id', '')))}</td>"
        f"<td>{html.escape(str(row.get('experiment_id', '')))}</td>"
        f"<td>{html.escape(str(row.get('status', '')))}</td>"
        f"<td>{html.escape(_fmt(_metric(row, 'asr.wer')))}</td>"
        f"<td>{html.escape(_fmt(_metric(row, 'subtitle_quality.summary.violation_rate')))}</td>"
        f"<td>{html.escape('; '.join(row.get('notes', [])))}</td>"
        "</tr>"
        for row in rows
    )
    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Dynamic Video B0-B7 Dashboard</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 28px; color: #1f2933; }}
h1, h2 {{ margin-bottom: 8px; }}
.summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 18px 0; }}
.metric {{ border: 1px solid #d8dee9; padding: 12px; border-radius: 6px; background: #f8fafc; }}
.metric strong {{ display: block; font-size: 20px; }}
img {{ max-width: 100%; border: 1px solid #d8dee9; margin: 12px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border: 1px solid #d8dee9; padding: 6px 8px; vertical-align: top; }}
th {{ background: #edf2f7; text-align: left; }}
</style>
</head>
<body>
<h1>Dynamic Video B0-B7 Dashboard</h1>
<div class="summary">
<div class="metric"><span>Rows</span><strong>{summary.get('row_count')}</strong></div>
<div class="metric"><span>Completed/Ready</span><strong>{summary.get('completed_like_count')}</strong></div>
<div class="metric"><span>Failed</span><strong>{summary.get('failed_count')}</strong></div>
<div class="metric"><span>Skipped</span><strong>{summary.get('skipped_count')}</strong></div>
<div class="metric"><span>Mean WER</span><strong>{_fmt(summary.get('mean_wer'))}</strong></div>
<div class="metric"><span>Mean Subtitle Violation</span><strong>{_fmt(summary.get('mean_subtitle_violation_rate'))}</strong></div>
</div>
<h2>Charts</h2>
{chart_html}
<h2>Rows</h2>
<table>
<thead><tr><th>clip</th><th>dataset</th><th>exp</th><th>status</th><th>WER</th><th>subtitle violation</th><th>notes</th></tr></thead>
<tbody>{table_rows}</tbody>
</table>
</body>
</html>
"""
    out.write_text(html_text, encoding="utf-8")
    return out


def write_research_report_bundle(rows: list[dict[str, Any]], out_dir: str | Path) -> dict[str, str]:
    out = ensure_dir(out_dir)
    charts = ensure_dir(out / "charts")
    summary = summarize_experiment_rows(rows)
    artifacts: dict[str, str] = {}
    artifacts["rows_json"] = str(write_json(out / "experiment_rows.json", rows))
    artifacts["summary_json"] = str(write_json(out / "experiment_summary.json", summary))
    artifacts["rows_csv"] = str(write_experiment_csv(rows, out / "experiment_rows.csv"))
    artifacts["report_md"] = str(write_experiment_markdown(rows, summary, out / "experiment_report.md"))
    status_chart = write_status_chart(summary, charts / "status_counts.svg")
    chart_paths: list[Path] = [status_chart]
    for metric_key, name in [
        ("asr.wer", "wer_by_experiment.svg"),
        ("asr.cer", "cer_by_experiment.svg"),
        ("subtitle_quality.summary.violation_rate", "subtitle_violation_rate.svg"),
        ("separation.mean_si_sdr", "separation_mean_si_sdr.svg"),
    ]:
        chart = write_metric_chart(rows, metric_key, charts / name, title=name.replace("_", " ").replace(".svg", ""))
        if chart:
            chart_paths.append(chart)
    artifacts["dashboard_html"] = str(
        write_html_dashboard(
            rows=rows,
            summary=summary,
            chart_paths=[Path("charts") / chart.name for chart in chart_paths],
            path=out / "dashboard.html",
        )
    )
    artifacts["charts_dir"] = str(charts)
    return artifacts
