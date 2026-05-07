"""Project layout and run directory management."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .io import ensure_dir, utc_now_iso, write_json


RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z_[a-zA-Z0-9_.-]+$")


def make_run_id(label: str = "run") -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", label).strip("_") or "run"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{safe}"


@dataclass(frozen=True)
class ProjectLayout:
    root: Path

    @classmethod
    def from_root(cls, root: str | Path) -> "ProjectLayout":
        return cls(Path(root).expanduser().resolve())

    @property
    def data_raw(self) -> Path:
        return self.root / "01_data" / "raw"

    @property
    def data_metadata(self) -> Path:
        return self.root / "01_data" / "metadata"

    @property
    def work(self) -> Path:
        return self.root / "02_work"

    @property
    def runs(self) -> Path:
        return self.root / "03_runs"

    @property
    def models(self) -> Path:
        return self.root / "04_models"

    @property
    def results(self) -> Path:
        return self.root / "05_results"

    @property
    def reports(self) -> Path:
        return self.root / "06_reports"

    @property
    def review(self) -> Path:
        return self.root / "07_review"

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    def create(self) -> None:
        for path in [
            self.data_raw,
            self.data_metadata,
            self.work,
            self.runs,
            self.models,
            self.results,
            self.reports,
            self.review,
            self.configs,
        ]:
            ensure_dir(path)
        write_json(
            self.root / "project_layout.json",
            {
                "root": str(self.root),
                "created_at": utc_now_iso(),
                "dirs": {
                    "data_raw": str(self.data_raw),
                    "data_metadata": str(self.data_metadata),
                    "work": str(self.work),
                    "runs": str(self.runs),
                    "models": str(self.models),
                    "results": str(self.results),
                    "reports": str(self.reports),
                    "review": str(self.review),
                    "configs": str(self.configs),
                },
            },
        )

    def run_dir(self, run_id: str) -> Path:
        return self.runs / run_id

    def create_run(self, run_id: str, config: dict) -> Path:
        run_dir = self.run_dir(run_id)
        for subdir in [
            run_dir,
            run_dir / "audio",
            run_dir / "asr",
            run_dir / "diarization",
            run_dir / "separation",
            run_dir / "service_candidates",
            run_dir / "candidates",
            run_dir / "adjudication",
            run_dir / "metrics",
            run_dir / "reports",
            run_dir / "review",
            run_dir / "trace",
        ]:
            ensure_dir(subdir)
        write_json(
            run_dir / "run_manifest.json",
            {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "project_root": str(self.root),
                "config": config,
            },
        )
        return run_dir
