"""Quality gates that combine multiple metric JSON files."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import read_json, utc_now_iso, write_json


OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass(frozen=True)
class QualityRule:
    name: str
    metric: str
    path: str
    op: str
    threshold: float | int | str | bool
    required: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityRule":
        return cls(
            name=str(data["name"]),
            metric=str(data["metric"]),
            path=str(data["path"]),
            op=str(data.get("op", "<=")),
            threshold=data["threshold"],
            required=bool(data.get("required", True)),
            metadata=dict(data.get("metadata", {})),
        )


def lookup_path(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, list):
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise KeyError(path)
    return current


def evaluate_rule(rule: QualityRule, metrics: dict[str, Any]) -> dict[str, Any]:
    if rule.op not in OPS:
        raise ValueError(f"unsupported operator: {rule.op}")
    if rule.metric not in metrics:
        return {
            "name": rule.name,
            "passed": False,
            "required": rule.required,
            "error": "missing_metric",
            "metric": rule.metric,
            "path": rule.path,
        }
    try:
        value = lookup_path(metrics[rule.metric], rule.path)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return {
            "name": rule.name,
            "passed": False,
            "required": rule.required,
            "error": f"missing_path: {exc}",
            "metric": rule.metric,
            "path": rule.path,
        }
    passed = OPS[rule.op](value, rule.threshold)
    return {
        "name": rule.name,
        "passed": bool(passed),
        "required": rule.required,
        "metric": rule.metric,
        "path": rule.path,
        "value": value,
        "op": rule.op,
        "threshold": rule.threshold,
    }


def load_metrics_map(spec: dict[str, Any]) -> dict[str, Any]:
    metrics = {}
    for name, path in spec.get("metrics", {}).items():
        metrics[str(name)] = read_json(path)
    return metrics


def evaluate_quality_gate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    metrics = load_metrics_map(spec)
    rules = [QualityRule.from_dict(item) for item in spec.get("rules", [])]
    rows = [evaluate_rule(rule, metrics) for rule in rules]
    required_failures = [row for row in rows if row.get("required") and not row.get("passed")]
    return {
        "created_at": utc_now_iso(),
        "gate_name": spec.get("gate_name", "quality_gate"),
        "passed": not required_failures,
        "required_failure_count": len(required_failures),
        "rule_count": len(rows),
        "rows": rows,
    }


def evaluate_quality_gate_file(spec_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    result = evaluate_quality_gate_spec(read_json(spec_path))
    result["spec_path"] = str(spec_path)
    write_json(out_path, result)
    return result


def default_quality_gate_spec(metrics: dict[str, str]) -> dict[str, Any]:
    """Create a practical default gate spec for pilot runs."""
    rules = []
    if "text" in metrics:
        rules.extend(
            [
                {"name": "wer_under_0_40", "metric": "text", "path": "wer", "op": "<=", "threshold": 0.40},
                {"name": "cer_under_0_25", "metric": "text", "path": "cer", "op": "<=", "threshold": 0.25},
            ]
        )
    if "overlap" in metrics:
        rules.append({"name": "overlap_wer_improves", "metric": "overlap", "path": "summary.mean_wer_delta", "op": ">", "threshold": 0.0})
    if "speaker_threshold" in metrics:
        rules.append({"name": "speaker_threshold_balanced_accuracy", "metric": "speaker_threshold", "path": "best_threshold.balanced_accuracy", "op": ">=", "threshold": 0.75})
    if "active_speaker" in metrics:
        rules.append({"name": "active_speaker_f1", "metric": "active_speaker", "path": "f1", "op": ">=", "threshold": 0.50})
    if "subtitle_quality" in metrics:
        rules.append({"name": "subtitle_violation_rate", "metric": "subtitle_quality", "path": "summary.violation_rate", "op": "<=", "threshold": 0.25})
    if "highlight" in metrics:
        rules.append({"name": "highlight_f1", "metric": "highlight", "path": "f1", "op": ">=", "threshold": 0.30, "required": False})
    return {"gate_name": "pilot_default_quality_gate", "metrics": metrics, "rules": rules}
