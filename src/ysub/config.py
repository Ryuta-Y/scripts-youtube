"""Run configuration validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .exceptions import ConfigError


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    model_name: str
    command: list[str] = field(default_factory=list)
    timeout_seconds: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdapterSpec":
        if "name" not in data:
            raise ConfigError("adapter.name is required")
        if "model_name" not in data:
            raise ConfigError("adapter.model_name is required")
        command = data.get("command", [])
        if command is not None and not isinstance(command, list):
            raise ConfigError(f"adapter {data['name']} command must be a list")
        return cls(
            name=str(data["name"]),
            model_name=str(data["model_name"]),
            command=[str(item) for item in command],
            timeout_seconds=data.get("timeout_seconds"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_name": self.model_name,
            "command": self.command,
            "timeout_seconds": self.timeout_seconds,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class RunConfig:
    schema_version: str
    language: str | None = None
    run_label: str = "run"
    adapters: dict[str, list[AdapterSpec]] = field(default_factory=dict)
    policy: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        version = str(data.get("schema_version", "1.0"))
        if version != "1.0":
            raise ConfigError("config.schema_version must be '1.0'")
        adapters_raw = data.get("adapters", {})
        if not isinstance(adapters_raw, dict):
            raise ConfigError("config.adapters must be an object")
        adapters = {
            str(kind): [AdapterSpec.from_dict(item) for item in specs]
            for kind, specs in adapters_raw.items()
        }
        policy = dict(data.get("policy", {}))
        if policy.get("service_outputs_are_ground_truth") is True:
            raise ConfigError("service_outputs_are_ground_truth must not be true")
        if policy.get("llm_may_add_unheard_content") is True:
            raise ConfigError("llm_may_add_unheard_content must not be true")
        return cls(
            schema_version=version,
            language=data.get("language"),
            run_label=str(data.get("run_label", "run")),
            adapters=adapters,
            policy=policy,
            metadata=dict(data.get("metadata", {})),
        )

    def adapter(self, kind: str, name: str | None = None, index: int = 0) -> AdapterSpec:
        specs = self.adapters.get(kind, [])
        if name:
            for spec in specs:
                if spec.name == name:
                    return spec
            raise ConfigError(f"no {kind} adapter named {name}")
        if index < 0 or index >= len(specs):
            raise ConfigError(f"no {kind} adapter at index {index}")
        return specs[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "language": self.language,
            "run_label": self.run_label,
            "adapters": {
                kind: [spec.to_dict() for spec in specs]
                for kind, specs in self.adapters.items()
            },
            "policy": self.policy,
            "metadata": self.metadata,
        }


def validate_config(data: dict[str, Any]) -> RunConfig:
    return RunConfig.from_dict(data)
