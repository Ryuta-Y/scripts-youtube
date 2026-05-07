"""Threshold calibration for speaker verification experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import read_json, utc_now_iso, write_json


@dataclass(frozen=True)
class VerificationTrial:
    trial_id: str
    score: float
    same_speaker: bool
    enrollment_id: str | None = None
    candidate_id: str | None = None
    speaker_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VerificationTrial":
        return cls(
            trial_id=str(data.get("trial_id", data.get("id", data.get("candidate_id", "trial")))),
            score=float(data["score"]),
            same_speaker=bool(data.get("same_speaker", data.get("label", False))),
            enrollment_id=data.get("enrollment_id"),
            candidate_id=data.get("candidate_id"),
            speaker_id=data.get("speaker_id"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "score": self.score,
            "same_speaker": self.same_speaker,
            "enrollment_id": self.enrollment_id,
            "candidate_id": self.candidate_id,
            "speaker_id": self.speaker_id,
            "metadata": self.metadata,
        }


def load_verification_trials(path: str | Path) -> list[VerificationTrial]:
    data = read_json(path)
    if isinstance(data, dict):
        data = data.get("trials", data.get("rows", []))
    if not isinstance(data, list):
        raise ValueError("verification trials must be a list or object with trials/rows")
    return [VerificationTrial.from_dict(item) for item in data]


def threshold_candidates(trials: list[VerificationTrial]) -> list[float]:
    scores = sorted({trial.score for trial in trials})
    if not scores:
        return [0.0]
    candidates = [scores[0] - 1e-6, scores[-1] + 1e-6]
    candidates.extend(scores)
    candidates.extend((left + right) / 2.0 for left, right in zip(scores, scores[1:]))
    return sorted(set(candidates))


def evaluate_threshold(trials: list[VerificationTrial], threshold: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for trial in trials:
        accepted = trial.score >= threshold
        if accepted and trial.same_speaker:
            tp += 1
        elif accepted and not trial.same_speaker:
            fp += 1
        elif not accepted and not trial.same_speaker:
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / len(trials) if trials else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_accept_rate = fp / (fp + tn) if fp + tn else 0.0
    false_reject_rate = fn / (fn + tp) if fn + tp else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "balanced_accuracy": (recall + specificity) / 2.0,
        "f1": f1,
        "false_accept_rate": false_accept_rate,
        "false_reject_rate": false_reject_rate,
        "eer_gap": abs(false_accept_rate - false_reject_rate),
    }


def calibrate_thresholds(
    trials: list[VerificationTrial],
    *,
    objective: str = "balanced_accuracy",
) -> dict[str, Any]:
    if objective not in {"balanced_accuracy", "f1", "accuracy"}:
        raise ValueError(f"unsupported objective: {objective}")
    rows = [evaluate_threshold(trials, threshold) for threshold in threshold_candidates(trials)]
    best = max(rows, key=lambda row: (row[objective], row["threshold"])) if rows else {}
    eer = min(rows, key=lambda row: (row["eer_gap"], -row["threshold"])) if rows else {}
    return {
        "created_at": utc_now_iso(),
        "objective": objective,
        "trial_count": len(trials),
        "positive_count": sum(1 for trial in trials if trial.same_speaker),
        "negative_count": sum(1 for trial in trials if not trial.same_speaker),
        "best_threshold": best,
        "eer_threshold": eer,
        "rows": rows,
    }


def calibrate_threshold_file(
    trials_path: str | Path,
    out_path: str | Path,
    *,
    objective: str = "balanced_accuracy",
) -> dict[str, Any]:
    report = calibrate_thresholds(load_verification_trials(trials_path), objective=objective)
    report["source_trials_path"] = str(trials_path)
    write_json(out_path, report)
    return report
