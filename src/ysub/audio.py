"""Audio file utilities used by the pipeline."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

from .exceptions import AdapterError


def ffmpeg_extract_mono_wav(
    *,
    input_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
    overwrite: bool = False,
) -> Path:
    out = Path(output_path)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if overwrite:
        cmd.append("-y")
    cmd += [
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-vn",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AdapterError(f"ffmpeg failed: {result.stderr.strip()}")
    return out


def ffprobe_audio(path: str | Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,sample_rate,channels",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AdapterError(f"ffprobe failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def wav_info(path: str | Path) -> dict:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        return {
            "frames": frames,
            "sample_rate": sample_rate,
            "channels": channels,
            "sample_width": sample_width,
            "duration": frames / sample_rate if sample_rate else 0.0,
        }


def assert_compatible_pcm16_mono(paths: list[str | Path]) -> dict:
    infos = [wav_info(path) for path in paths]
    if not infos:
        raise ValueError("paths must not be empty")
    first = infos[0]
    for idx, info in enumerate(infos[1:], start=1):
        if info["sample_rate"] != first["sample_rate"]:
            raise ValueError(f"sample rate mismatch at index {idx}")
        if info["channels"] != 1 or first["channels"] != 1:
            raise ValueError("all WAV files must be mono")
        if info["sample_width"] != 2 or first["sample_width"] != 2:
            raise ValueError("all WAV files must be PCM16")
    return first
