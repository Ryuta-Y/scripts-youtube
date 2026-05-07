"""Target speaker extraction adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ysub.adapters.base import AdapterConfig, ExternalCommandAdapter
from ysub.schemas import Candidate


class ExternalTSEAdapter(ExternalCommandAdapter):
    candidate_type = "target_speaker_extraction"

    def extract(
        self,
        *,
        mixed_audio_path: str | Path,
        enrollment_audio_path: str | Path,
        output_dir: str | Path,
        candidate_id: str,
        speaker_id: str,
    ) -> Candidate:
        return self.run(
            output_dir=output_dir,
            candidate_id=candidate_id,
            values={
                "mixed_audio": str(mixed_audio_path),
                "enrollment_audio": str(enrollment_audio_path),
                "speaker_id": speaker_id,
            },
        )


def adapter_from_config(config: dict[str, Any]) -> ExternalTSEAdapter:
    return ExternalTSEAdapter(
        AdapterConfig(
            name=config["name"],
            model_name=config["model_name"],
            command=list(config["command"]),
            timeout_seconds=config.get("timeout_seconds"),
            metadata=dict(config.get("metadata", {})),
        )
    )
