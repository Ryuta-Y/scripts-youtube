"""Aggregate B0-B9 experiment metrics into CSV and Markdown."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import ensure_dir, read_json


BASELINE_ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "B5a", "B6", "B7", "B8", "B8e", "B9"]


@dataclass(frozen=True)
class ExperimentRow:
    baseline_id: str
    run_id: str
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_flat_dict(self, metric_keys: list[str]) -> dict[str, Any]:
        row = {"baseline_id": self.baseline_id, "run_id": self.run_id}
        for key in metric_keys:
            row[key] = self.metrics.get(key, "")
        row["notes"] = self.notes
        return row


def load_metric_file(path: str | Path) -> dict[str, Any]:
    data = read_json(path)
    return {key: value for key, value in data.items() if isinstance(value, (int, float, str, bool))}


def collect_rows_from_spec(spec: dict[str, Any]) -> list[ExperimentRow]:
    rows = []
    for item in spec.get("experiments", []):
        metrics = {}
        for metric_path in item.get("metric_paths", []):
            metrics.update(load_metric_file(metric_path))
        rows.append(
            ExperimentRow(
                baseline_id=str(item["baseline_id"]),
                run_id=str(item["run_id"]),
                metrics=metrics,
                notes=str(item.get("notes", "")),
            )
        )
    return sorted(rows, key=lambda row: (BASELINE_ORDER.index(row.baseline_id) if row.baseline_id in BASELINE_ORDER else 999, row.run_id))


def metric_keys(rows: list[ExperimentRow]) -> list[str]:
    keys = sorted({key for row in rows for key in row.metrics.keys()})
    preferred = [
        "wer",
        "cer",
        "overlap_wer",
        "wder",
        "speaker_attributed_wer",
        "target_speaker_recovery_accuracy",
        "highlight_f1",
        "runtime_seconds",
        "estimated_cost_usd",
    ]
    return [key for key in preferred if key in keys] + [key for key in keys if key not in preferred]


def write_experiment_csv(rows: list[ExperimentRow], path: str | Path) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    keys = metric_keys(rows)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["baseline_id", "run_id", *keys, "notes"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_flat_dict(keys))
    return out


def write_experiment_markdown(rows: list[ExperimentRow], path: str | Path) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    keys = metric_keys(rows)
    header = ["baseline_id", "run_id", *keys, "notes"]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        flat = row.to_flat_dict(keys)
        lines.append("| " + " | ".join(str(flat.get(key, "")) for key in header) + " |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def summarize_win_conditions(rows: list[ExperimentRow]) -> dict[str, Any]:
    by_id = {row.baseline_id: row for row in rows}
    service = by_id.get("B8")
    candidates = [row for key, row in by_id.items() if key in {"B5a", "B8e", "B9"}]
    comparisons = []
    for row in candidates:
        result = {"baseline_id": row.baseline_id}
        if service:
            for key in ["wer", "cer", "overlap_wer", "wder", "speaker_attributed_wer", "highlight_f1"]:
                if key in service.metrics and key in row.metrics:
                    service_value = float(service.metrics[key])
                    row_value = float(row.metrics[key])
                    # Error metrics are better when lower, F1-like metrics are better when higher.
                    if key.endswith("f1"):
                        result[f"{key}_beats_service"] = row_value > service_value
                    else:
                        result[f"{key}_beats_service"] = row_value < service_value
        comparisons.append(result)
    return {"service_baseline_present": service is not None, "comparisons": comparisons}
