"""Pure-Python synthetic mixture generation for early TSE experiments."""

from __future__ import annotations

import array
import wave
from dataclasses import dataclass
from pathlib import Path

from .audio import assert_compatible_pcm16_mono
from .io import ensure_dir, write_json


@dataclass(frozen=True)
class MixSource:
    path: str
    gain: float = 1.0
    offset_seconds: float = 0.0
    label: str = "source"


def _read_pcm16_mono(path: str | Path) -> tuple[array.array, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1:
            raise ValueError(f"{path} is not mono")
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path} is not PCM16")
        sample_rate = wav.getframerate()
        samples = array.array("h")
        samples.frombytes(wav.readframes(wav.getnframes()))
    return samples, sample_rate


def _write_pcm16_mono(path: str | Path, samples: array.array, sample_rate: int) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    with wave.open(str(out), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return out


def mix_wavs(
    sources: list[MixSource],
    output_path: str | Path,
    *,
    normalize_peak: float = 0.95,
    manifest_path: str | Path | None = None,
) -> Path:
    if not sources:
        raise ValueError("sources must not be empty")
    assert_compatible_pcm16_mono([source.path for source in sources])
    loaded = []
    sample_rate = 0
    total_length = 0
    for source in sources:
        samples, sample_rate = _read_pcm16_mono(source.path)
        offset = int(round(source.offset_seconds * sample_rate))
        loaded.append((source, samples, offset))
        total_length = max(total_length, offset + len(samples))
    mixed = [0.0] * total_length
    for source, samples, offset in loaded:
        for idx, sample in enumerate(samples):
            mixed[offset + idx] += float(sample) * source.gain
    peak = max((abs(value) for value in mixed), default=0.0)
    scale = 1.0
    if peak > 0:
        scale = min(1.0, (32767.0 * normalize_peak) / peak)
    out_samples = array.array("h")
    for value in mixed:
        clipped = max(-32768, min(32767, int(round(value * scale))))
        out_samples.append(clipped)
    out = _write_pcm16_mono(output_path, out_samples, sample_rate)
    if manifest_path:
        write_json(
            manifest_path,
            {
                "output_path": str(out),
                "sample_rate": sample_rate,
                "normalize_peak": normalize_peak,
                "scale": scale,
                "sources": [source.__dict__ for source in sources],
            },
        )
    return out
