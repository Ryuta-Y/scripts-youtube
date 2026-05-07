"""Base classes and external command adapters."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any

from ysub.exceptions import AdapterError
from ysub.io import ensure_dir, utc_now_iso, write_json
from ysub.schemas import Candidate


@dataclass(frozen=True)
class AdapterConfig:
    name: str
    model_name: str
    command: list[str] | None = None
    timeout_seconds: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def render_command(command: list[str], values: dict[str, str]) -> list[str]:
    return [Template(part).safe_substitute(values) for part in command]


class ExternalCommandAdapter:
    """Runs a configured command and records raw outputs as a candidate.

    Command parts support `${audio}`, `${video}`, `${output_dir}`, `${language}`, and
    any extra keys passed to `run`.
    """

    candidate_type = "external"

    def __init__(self, config: AdapterConfig):
        if not config.command:
            raise AdapterError(f"{config.name} requires a command")
        self.config = config

    def run(
        self,
        *,
        output_dir: str | Path,
        candidate_id: str,
        values: dict[str, str],
    ) -> Candidate:
        out_dir = ensure_dir(output_dir)
        command = render_command(self.config.command or [], values | {"output_dir": str(out_dir)})
        started_at = utc_now_iso()
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=self.config.timeout_seconds,
        )
        log_path = out_dir / f"{candidate_id}_command_log.json"
        write_json(
            log_path,
            {
                "candidate_id": candidate_id,
                "adapter": self.config.name,
                "model_name": self.config.model_name,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "command": [shlex.quote(part) for part in command],
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "metadata": self.config.metadata,
            },
        )
        if result.returncode != 0:
            raise AdapterError(f"{self.config.name} failed. See {log_path}")
        return Candidate(
            candidate_id=candidate_id,
            candidate_type=self.candidate_type,
            source=self.config.name,
            model_name=self.config.model_name,
            payload_path=str(log_path),
            metadata={"command_log": str(log_path)},
        )
