"""Readable subtitle timing post-processing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from .io import read_json, write_json
from .schemas import Utterance, WordToken
from .subtitles import subtitle_text_for_utterance


def subtitle_cps(utterance: Utterance, *, include_speaker: bool = True) -> float:
    duration = max(utterance.end - utterance.start, 0.0)
    if duration <= 0:
        return float("inf")
    return len(subtitle_text_for_utterance(utterance, include_speaker=include_speaker)) / duration


def _merge_two(left: Utterance, right: Utterance, *, utt_id: str) -> Utterance:
    words: list[WordToken] = list(left.words) + list(right.words)
    raw_text = " ".join(part for part in [left.raw_text, right.raw_text] if part).strip()
    readable_text = " ".join(
        part for part in [left.readable_text or left.raw_text, right.readable_text or right.raw_text] if part
    ).strip()
    subtitle_text = " ".join(
        part for part in [left.subtitle_text or left.readable_text or left.raw_text, right.subtitle_text or right.readable_text or right.raw_text] if part
    ).strip()
    return Utterance(
        utt_id=utt_id,
        start=left.start,
        end=max(left.end, right.end),
        speaker_id=left.speaker_id if left.speaker_id == right.speaker_id else left.speaker_id or right.speaker_id,
        speaker_name=left.speaker_name if left.speaker_name == right.speaker_name else left.speaker_name or right.speaker_name,
        raw_text=raw_text,
        readable_text=readable_text,
        subtitle_text=subtitle_text,
        confidence={**left.confidence, "postprocess": "merged"},
        flags={**left.flags, **right.flags, "postprocessed": True, "merged": True},
        words=words,
    )


def _should_merge(
    left: Utterance,
    right: Utterance,
    *,
    merge_gap: float,
    min_duration: float,
    max_duration: float,
    max_cps: float,
    include_speaker: bool,
) -> bool:
    gap = right.start - left.end
    if gap < 0:
        return True
    same_speaker = left.speaker_id == right.speaker_id
    if not same_speaker or gap > merge_gap:
        return False
    combined_duration = right.end - left.start
    if combined_duration > max_duration:
        return False
    left_needs_help = (left.end - left.start) < min_duration or subtitle_cps(left, include_speaker=include_speaker) > max_cps
    right_needs_help = (right.end - right.start) < min_duration or subtitle_cps(right, include_speaker=include_speaker) > max_cps
    return left_needs_help or right_needs_help


def merge_readability_cues(
    utterances: list[Utterance],
    *,
    merge_gap: float = 0.35,
    min_duration: float = 1.0,
    max_duration: float = 7.0,
    max_cps: float = 17.0,
    include_speaker: bool = True,
) -> list[Utterance]:
    sorted_utts = sorted(utterances, key=lambda item: (item.start, item.end))
    merged: list[Utterance] = []
    for utterance in sorted_utts:
        if merged and _should_merge(
            merged[-1],
            utterance,
            merge_gap=merge_gap,
            min_duration=min_duration,
            max_duration=max_duration,
            max_cps=max_cps,
            include_speaker=include_speaker,
        ):
            merged[-1] = _merge_two(merged[-1], utterance, utt_id=merged[-1].utt_id)
        else:
            merged.append(utterance)
    return [replace(utt, utt_id=f"{utt.utt_id}_pp{i:04d}") for i, utt in enumerate(merged, start=1)]


def extend_cues_into_gaps(
    utterances: list[Utterance],
    *,
    target_cps: float = 17.0,
    min_duration: float = 1.0,
    max_duration: float = 7.0,
    min_gap: float = 0.04,
    tail_extension: float = 1.5,
    include_speaker: bool = True,
) -> list[Utterance]:
    sorted_utts = sorted(utterances, key=lambda item: (item.start, item.end))
    extended: list[Utterance] = []
    for idx, utterance in enumerate(sorted_utts):
        next_start = sorted_utts[idx + 1].start if idx + 1 < len(sorted_utts) else utterance.end + tail_extension
        text_len = len(subtitle_text_for_utterance(utterance, include_speaker=include_speaker))
        desired_duration = max(min_duration, text_len / target_cps if target_cps > 0 else min_duration)
        desired_end = min(utterance.start + max_duration, max(utterance.end, utterance.start + desired_duration))
        latest_end = max(utterance.start, next_start - min_gap)
        new_end = min(desired_end, latest_end)
        if new_end < utterance.end:
            new_end = utterance.end
        flags = dict(utterance.flags)
        if new_end > utterance.end:
            flags["postprocessed"] = True
            flags["extended_end_from"] = utterance.end
        extended.append(replace(utterance, end=new_end, flags=flags))
    return extended


def postprocess_subtitle_utterances(
    utterances: list[Utterance],
    *,
    merge_gap: float = 0.35,
    target_cps: float = 17.0,
    min_duration: float = 1.0,
    max_duration: float = 7.0,
    min_gap: float = 0.04,
    include_speaker: bool = True,
) -> list[Utterance]:
    merged = merge_readability_cues(
        utterances,
        merge_gap=merge_gap,
        min_duration=min_duration,
        max_duration=max_duration,
        max_cps=target_cps,
        include_speaker=include_speaker,
    )
    return extend_cues_into_gaps(
        merged,
        target_cps=target_cps,
        min_duration=min_duration,
        max_duration=max_duration,
        min_gap=min_gap,
        include_speaker=include_speaker,
    )


def postprocess_subtitle_file(
    input_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> list[Utterance]:
    utterances = [Utterance.from_dict(item) for item in read_json(input_path)]
    processed = postprocess_subtitle_utterances(utterances, **kwargs)
    write_json(output_path, [utterance.to_dict() for utterance in processed])
    return processed
