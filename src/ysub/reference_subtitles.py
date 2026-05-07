"""Reference subtitle importers for dynamic-video pilot datasets."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .io import ensure_dir, write_json
from .schemas import Utterance
from .subtitles import utterances_to_script_markdown


_SRT_ARROW = "-->"
_SPEAKER_PREFIX = re.compile(r"^\s*(?P<speaker>[^:：\n\r]{1,48})\s*[:：]\s*(?P<text>.+)$")
_VTT_VOICE_OPEN = re.compile(r"<v\s+([^>]+)>", re.IGNORECASE)


def parse_subtitle_timestamp(value: str) -> float:
    """Parse SRT/VTT timestamp into seconds."""

    text = value.strip().replace(",", ".")
    parts = text.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours = "0"
        minutes, seconds = parts
    else:
        raise ValueError(f"unsupported subtitle timestamp: {value}")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _strip_vtt_noise(lines: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    skipping_note = False
    for raw in lines:
        line = raw.rstrip("\n\r")
        if skipping_note:
            if not line.strip():
                skipping_note = False
                cleaned.append(line)
            continue
        if line.startswith("WEBVTT"):
            continue
        if line.startswith("NOTE"):
            skipping_note = True
            continue
        if line.startswith("STYLE") or line.startswith("REGION"):
            continue
        cleaned.append(line)
    return cleaned


def _parse_time_line(line: str) -> tuple[float, float] | None:
    if _SRT_ARROW not in line:
        return None
    left, right = line.split(_SRT_ARROW, 1)
    right = right.strip().split()[0]
    return parse_subtitle_timestamp(left), parse_subtitle_timestamp(right)


def _speaker_from_text(text: str) -> tuple[str | None, str]:
    match = _SPEAKER_PREFIX.match(text)
    if not match:
        return None, text
    speaker = match.group("speaker").strip().replace(" ", "_")
    if speaker.lower() in {"http", "https"}:
        return None, text
    return speaker, match.group("text").strip()


def _clean_subtitle_text(lines: list[str]) -> str:
    text = " ".join(line.strip() for line in lines if line.strip())
    text = _VTT_VOICE_OPEN.sub(lambda match: f"{match.group(1).strip()}: ", text)
    text = re.sub(r"</v>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_srt_or_vtt(
    path: str | Path,
    *,
    video_id: str = "video",
    speaker_prefix: bool = True,
    source: str = "reference_subtitle",
) -> list[Utterance]:
    """Parse an SRT/VTT file into reference utterances.

    This parser intentionally keeps the format conservative. It supports the
    timestamp syntax used by SRT and WebVTT and treats cue text as reference
    speech. If text starts with `Speaker: text`, the speaker id is preserved.
    """

    lines = _strip_vtt_noise(Path(path).read_text(encoding="utf-8-sig").splitlines())
    utterances: list[Utterance] = []
    idx = 0
    cue_index = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue

        times = _parse_time_line(line)
        if times is None and idx + 1 < len(lines):
            times = _parse_time_line(lines[idx + 1].strip())
            if times is not None:
                idx += 1
        if times is None:
            idx += 1
            continue

        start, end = times
        idx += 1
        text_lines: list[str] = []
        while idx < len(lines) and lines[idx].strip():
            text_lines.append(lines[idx])
            idx += 1
        raw_text = _clean_subtitle_text(text_lines)
        if not raw_text:
            continue
        cue_index += 1
        speaker_id = None
        if speaker_prefix:
            speaker_id, raw_text = _speaker_from_text(raw_text)
        utterances.append(
            Utterance(
                utt_id=f"{video_id}_ref_{cue_index:05d}",
                start=start,
                end=end,
                speaker_id=speaker_id,
                raw_text=raw_text,
                confidence={"reference": 1.0},
                flags={"source": source, "subtitle_import": True},
            )
        )
    return utterances


def write_reference_subtitle_import(
    input_path: str | Path,
    output_path: str | Path,
    *,
    video_id: str = "video",
    speaker_prefix: bool = True,
    markdown_path: str | Path | None = None,
    text_path: str | Path | None = None,
    source: str = "reference_subtitle",
) -> list[Utterance]:
    utterances = parse_srt_or_vtt(input_path, video_id=video_id, speaker_prefix=speaker_prefix, source=source)
    write_json(output_path, [utterance.to_dict() for utterance in utterances])
    if markdown_path:
        out = Path(markdown_path)
        ensure_dir(out.parent)
        out.write_text(
            utterances_to_script_markdown(utterances, title=f"{video_id} Reference Subtitle Script"),
            encoding="utf-8",
        )
    if text_path:
        out = Path(text_path)
        ensure_dir(out.parent)
        out.write_text("\n".join(utterance.raw_text for utterance in utterances) + "\n", encoding="utf-8")
    return utterances
