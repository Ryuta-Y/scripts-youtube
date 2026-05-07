"""Small local demo data generation."""

from __future__ import annotations

import math
import wave
from pathlib import Path

from .io import ensure_dir, write_json
from .manifest import build_manifest, save_manifest
from .schemas import SpeakerProfile


def write_tone_wav(path: str | Path, *, freq: float, duration: float = 0.5, sample_rate: int = 16000) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    frames = int(duration * sample_rate)
    with wave.open(str(out), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        data = bytearray()
        for i in range(frames):
            sample = int(10000 * math.sin(2 * math.pi * freq * i / sample_rate))
            data += sample.to_bytes(2, "little", signed=True)
        wav.writeframes(bytes(data))
    return out


def create_demo_project(root: str | Path) -> dict[str, str]:
    root_path = ensure_dir(root)
    data_dir = ensure_dir(root_path / "demo_data")
    audio_a = write_tone_wav(data_dir / "speaker_a.wav", freq=440.0)
    audio_b = write_tone_wav(data_dir / "speaker_b.wav", freq=660.0)
    fake_video = data_dir / "demo_video.wav"
    fake_video.write_bytes(audio_a.read_bytes())
    speaker_a = data_dir / "speaker_a_profile.json"
    speaker_b = data_dir / "speaker_b_profile.json"
    write_json(
        speaker_a,
        {
            "speaker_id": "speaker_A",
            "display_name": "Speaker A",
            "language": "ja",
            "enrollment_audio": [str(audio_a.resolve())],
        },
    )
    write_json(
        speaker_b,
        {
            "speaker_id": "speaker_B",
            "display_name": "Speaker B",
            "language": "ja",
            "enrollment_audio": [str(audio_b.resolve())],
        },
    )
    manifest_path = root_path / "demo_manifest.json"
    manifest = build_manifest(
        videos=[fake_video],
        language="ja",
        speakers=[
            SpeakerProfile.from_dict(write_profile_readback(speaker_a)),
            SpeakerProfile.from_dict(write_profile_readback(speaker_b)),
        ],
    )
    save_manifest(manifest_path, manifest)
    return {
        "root": str(root_path),
        "audio_a": str(audio_a),
        "audio_b": str(audio_b),
        "video": str(fake_video),
        "speaker_a_profile": str(speaker_a),
        "speaker_b_profile": str(speaker_b),
        "manifest": str(manifest_path),
    }


def write_profile_readback(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))
