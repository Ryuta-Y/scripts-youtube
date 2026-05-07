"""Subtitle export utilities."""

from __future__ import annotations

import html
import textwrap
from pathlib import Path
from typing import Iterable

from .io import ensure_dir
from .schemas import Utterance


def srt_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def ass_timestamp(seconds: float) -> str:
    centis = int(round(seconds * 100))
    hours, rem = divmod(centis, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def subtitle_text_for_utterance(utterance: Utterance, *, include_speaker: bool = True) -> str:
    text = utterance.subtitle_text or utterance.readable_text or utterance.raw_text
    if include_speaker and utterance.speaker_name:
        return f"{utterance.speaker_name}: {text}"
    if include_speaker and utterance.speaker_id:
        return f"{utterance.speaker_id}: {text}"
    return text


def wrap_subtitle_text(text: str, width: int = 34, max_lines: int = 2) -> str:
    lines = textwrap.wrap(text, width=width) or [""]
    if len(lines) <= max_lines:
        return "\n".join(lines)
    head = lines[: max_lines - 1]
    tail = " ".join(lines[max_lines - 1 :])
    return "\n".join(head + [tail])


def utterances_to_srt(
    utterances: Iterable[Utterance],
    *,
    include_speaker: bool = True,
    line_width: int = 34,
    max_lines: int = 2,
) -> str:
    blocks = []
    for idx, utterance in enumerate(utterances, start=1):
        text = subtitle_text_for_utterance(utterance, include_speaker=include_speaker)
        blocks.append(
            "\n".join(
                [
                    str(idx),
                    f"{srt_timestamp(utterance.start)} --> {srt_timestamp(utterance.end)}",
                    wrap_subtitle_text(text, width=line_width, max_lines=max_lines),
                ]
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_srt(path: str | Path, utterances: Iterable[Utterance], **kwargs) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    out.write_text(utterances_to_srt(utterances, **kwargs), encoding="utf-8")
    return out


def script_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def utterances_to_script_markdown(
    utterances: Iterable[Utterance],
    *,
    title: str = "Generated Subtitle Script",
    include_speaker: bool = True,
) -> str:
    lines = [f"# {title}", "", "| start | end | speaker | text |", "|---:|---:|---|---|"]
    for utterance in utterances:
        speaker = utterance.speaker_name or utterance.speaker_id or ""
        text = subtitle_text_for_utterance(utterance, include_speaker=False).replace("|", "\\|")
        if not include_speaker:
            speaker = ""
        lines.append(
            f"| {script_timestamp(utterance.start)} | {script_timestamp(utterance.end)} | {speaker} | {text} |"
        )
    return "\n".join(lines) + "\n"


def write_script_markdown(
    path: str | Path,
    utterances: Iterable[Utterance],
    *,
    title: str = "Generated Subtitle Script",
    include_speaker: bool = True,
) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    out.write_text(
        utterances_to_script_markdown(utterances, title=title, include_speaker=include_speaker),
        encoding="utf-8",
    )
    return out


def utterances_to_ass(
    utterances: Iterable[Utterance],
    *,
    include_speaker: bool = True,
    style_name: str = "Default",
) -> str:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,54,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,80,80,72,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for utterance in utterances:
        text = subtitle_text_for_utterance(utterance, include_speaker=include_speaker)
        escaped = html.escape(text).replace("\n", r"\N")
        events.append(
            f"Dialogue: 0,{ass_timestamp(utterance.start)},{ass_timestamp(utterance.end)},{style_name},,0,0,0,,{escaped}"
        )
    return header + "\n".join(events) + ("\n" if events else "")


def write_ass(path: str | Path, utterances: Iterable[Utterance], **kwargs) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    out.write_text(utterances_to_ass(utterances, **kwargs), encoding="utf-8")
    return out
