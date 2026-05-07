"""ASR adapters and normalizers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ysub.adapters.base import AdapterConfig, ExternalCommandAdapter
from ysub.io import read_json, write_json
from ysub.schemas import Candidate, WordToken


class ExternalASRAdapter(ExternalCommandAdapter):
    candidate_type = "asr"

    def transcribe(
        self,
        *,
        audio_path: str | Path,
        output_dir: str | Path,
        candidate_id: str,
        language: str | None = None,
    ) -> Candidate:
        values = {
            "audio": str(audio_path),
            "language": language or "",
        }
        return self.run(output_dir=output_dir, candidate_id=candidate_id, values=values)


def normalize_whisperx_json(input_path: str | Path, output_path: str | Path) -> list[WordToken]:
    """Normalize WhisperX-like JSON into the project word schema."""
    data = read_json(input_path)
    words: list[WordToken] = []
    for segment in data.get("segments", []):
        for item in segment.get("words", []):
            if "start" not in item or "end" not in item:
                continue
            words.append(
                WordToken.from_dict(
                    {
                        "word": item.get("word", item.get("text", "")).strip(),
                        "start": item["start"],
                        "end": item["end"],
                        "asr_confidence": item.get("score", item.get("confidence")),
                    }
                )
            )
    write_json(output_path, [word.to_dict() for word in words])
    return words


def adapter_from_config(config: dict[str, Any]) -> ExternalASRAdapter:
    return ExternalASRAdapter(
        AdapterConfig(
            name=config["name"],
            model_name=config["model_name"],
            command=list(config["command"]),
            timeout_seconds=config.get("timeout_seconds"),
            metadata=dict(config.get("metadata", {})),
        )
    )
