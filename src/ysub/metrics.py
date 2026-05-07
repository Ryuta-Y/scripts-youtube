"""Evaluation metrics for early research runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .fusion import top_speaker
from .schemas import WordToken


def levenshtein_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, ref_item in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_item in enumerate(hyp, start=1):
            cost = 0 if ref_item == hyp_item else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def tokenize_words(text: str) -> list[str]:
    return [token for token in text.strip().split() if token]


def tokenize_chars(text: str) -> list[str]:
    return [char for char in text.strip() if not char.isspace()]


def error_rate(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return levenshtein_distance(ref_tokens, hyp_tokens) / len(ref_tokens)


def wer(ref: str, hyp: str) -> float:
    return error_rate(tokenize_words(ref), tokenize_words(hyp))


def cer(ref: str, hyp: str) -> float:
    return error_rate(tokenize_chars(ref), tokenize_chars(hyp))


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    numerator: float | None = None
    denominator: float | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
        }


def speaker_assignment_accuracy(ref_words: Iterable[WordToken], hyp_words: Iterable[WordToken]) -> MetricResult:
    ref = list(ref_words)
    hyp = list(hyp_words)
    count = min(len(ref), len(hyp))
    if count == 0:
        return MetricResult("speaker_assignment_accuracy", 0.0, 0, 0)
    correct = 0
    for ref_word, hyp_word in zip(ref[:count], hyp[:count]):
        if top_speaker(ref_word) == top_speaker(hyp_word):
            correct += 1
    return MetricResult("speaker_assignment_accuracy", correct / count, correct, count)


def before_after_delta(before: float, after: float) -> float:
    """Positive means the after score improved for error rates."""
    return before - after
