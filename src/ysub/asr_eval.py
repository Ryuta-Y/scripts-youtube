"""ASR accuracy evaluation against reference transcripts."""

from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Any

from .io import read_json, write_json
from .metrics import cer, tokenize_words, wer
from .schemas import Utterance, WordToken


_PUNCT_TABLE = str.maketrans("", "", string.punctuation.replace("'", ""))


def normalize_asr_eval_text(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = text.translate(_PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_json_to_text(path: str | Path) -> str:
    words = [WordToken.from_dict(item) for item in read_json(path)]
    return normalize_asr_eval_text(" ".join(word.word for word in words))


def utterance_json_to_text(path: str | Path) -> str:
    utterances = [Utterance.from_dict(item) for item in read_json(path)]
    return normalize_asr_eval_text(" ".join(utt.raw_text for utt in utterances))


def evaluate_asr_texts(ref_text: str, hyp_text: str) -> dict[str, Any]:
    ref_norm = normalize_asr_eval_text(ref_text)
    hyp_norm = normalize_asr_eval_text(hyp_text)
    return {
        "wer": wer(ref_norm, hyp_norm),
        "cer": cer(ref_norm, hyp_norm),
        "reference_word_count": len(tokenize_words(ref_norm)),
        "hypothesis_word_count": len(tokenize_words(hyp_norm)),
        "reference_char_count": len(ref_norm.replace(" ", "")),
        "hypothesis_char_count": len(hyp_norm.replace(" ", "")),
        "reference_preview": ref_norm[:500],
        "hypothesis_preview": hyp_norm[:500],
    }


def evaluate_asr_files(
    *,
    reference_words: str | Path | None = None,
    reference_utterances: str | Path | None = None,
    hypothesis_words: str | Path | None = None,
    hypothesis_utterances: str | Path | None = None,
) -> dict[str, Any]:
    if reference_words:
        ref_text = word_json_to_text(reference_words)
        reference_source = str(reference_words)
    elif reference_utterances:
        ref_text = utterance_json_to_text(reference_utterances)
        reference_source = str(reference_utterances)
    else:
        raise ValueError("reference_words or reference_utterances is required")

    if hypothesis_words:
        hyp_text = word_json_to_text(hypothesis_words)
        hypothesis_source = str(hypothesis_words)
    elif hypothesis_utterances:
        hyp_text = utterance_json_to_text(hypothesis_utterances)
        hypothesis_source = str(hypothesis_utterances)
    else:
        raise ValueError("hypothesis_words or hypothesis_utterances is required")

    result = evaluate_asr_texts(ref_text, hyp_text)
    result["reference_source"] = reference_source
    result["hypothesis_source"] = hypothesis_source
    return result


def write_asr_eval(
    out_path: str | Path,
    *,
    reference_words: str | Path | None = None,
    reference_utterances: str | Path | None = None,
    hypothesis_words: str | Path | None = None,
    hypothesis_utterances: str | Path | None = None,
) -> dict[str, Any]:
    result = evaluate_asr_files(
        reference_words=reference_words,
        reference_utterances=reference_utterances,
        hypothesis_words=hypothesis_words,
        hypothesis_utterances=hypothesis_utterances,
    )
    write_json(out_path, result)
    return result


def asr_eval_to_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# ASR Evaluation Report",
        "",
        "## Summary",
        "",
        f"- WER: {float(result.get('wer', 0.0)):.4f}",
        f"- CER: {float(result.get('cer', 0.0)):.4f}",
        f"- reference_word_count: {result.get('reference_word_count')}",
        f"- hypothesis_word_count: {result.get('hypothesis_word_count')}",
        "",
        "## Sources",
        "",
        f"- reference: `{result.get('reference_source')}`",
        f"- hypothesis: `{result.get('hypothesis_source')}`",
        "",
        "## Reference Preview",
        "",
        result.get("reference_preview", ""),
        "",
        "## Hypothesis Preview",
        "",
        result.get("hypothesis_preview", ""),
        "",
    ]
    return "\n".join(lines)


def write_asr_eval_markdown(result: dict[str, Any], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(asr_eval_to_markdown(result), encoding="utf-8")
    return out
