"""Diarization adapters and RTTM parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ysub.adapters.base import AdapterConfig, ExternalCommandAdapter
from ysub.exceptions import AdapterError
from ysub.io import write_json
from ysub.schemas import Candidate, SpeakerTurn


def load_pyannote_pipeline(model_name: str, token: str | None = None) -> Any:
    """Load a pyannote pipeline across pyannote.audio API versions."""

    try:
        from pyannote.audio import Pipeline  # type: ignore
    except ImportError as exc:
        raise AdapterError("pyannote.audio is not installed") from exc

    if not token:
        return Pipeline.from_pretrained(model_name)

    try:
        return Pipeline.from_pretrained(model_name, token=token)
    except TypeError as token_error:
        try:
            return Pipeline.from_pretrained(model_name, use_auth_token=token)
        except TypeError:
            raise token_error


def move_pyannote_pipeline_to_cuda_if_available(pipeline: Any) -> None:
    """Use the Colab GPU for pyannote when torch can see one."""

    try:
        import torch  # type: ignore
    except ImportError:
        return

    if not torch.cuda.is_available() or not hasattr(pipeline, "to"):
        return

    pipeline.to(torch.device("cuda"))


def _segment_times(segment: Any) -> tuple[float, float]:
    return float(segment.start), float(segment.end)


def _speaker_id(label: Any) -> str:
    return str(label).strip().replace(" ", "_")


def _select_pyannote_annotation(output: Any, *, prefer_exclusive: bool = True) -> tuple[Any, str]:
    if prefer_exclusive and getattr(output, "exclusive_speaker_diarization", None) is not None:
        return output.exclusive_speaker_diarization, "exclusive_speaker_diarization"
    if getattr(output, "speaker_diarization", None) is not None:
        return output.speaker_diarization, "speaker_diarization"
    return output, "diarization"


def pyannote_output_to_turns(
    output: Any,
    *,
    source: str,
    prefer_exclusive: bool = True,
) -> list[SpeakerTurn]:
    """Convert legacy Annotation or community-1 DiarizeOutput to turns."""

    annotation, _ = _select_pyannote_annotation(output, prefer_exclusive=prefer_exclusive)
    turns: list[SpeakerTurn] = []

    if hasattr(annotation, "itertracks"):
        items = annotation.itertracks(yield_label=True)
    else:
        items = annotation

    for item in items:
        if len(item) == 2:
            segment, speaker = item
        elif len(item) == 3:
            segment, _, speaker = item
        else:
            raise AdapterError(f"unsupported pyannote output item: {item!r}")
        start, end = _segment_times(segment)
        turns.append(
            SpeakerTurn(
                speaker_id=_speaker_id(speaker),
                start=start,
                end=end,
                confidence=None,
                overlap=False,
                source=source,
            )
        )

    return turns


def write_rttm_turns(turns: list[SpeakerTurn], output_path: str | Path, *, file_id: str) -> None:
    with Path(output_path).open("w", encoding="utf-8") as fh:
        for turn in turns:
            duration = max(0.0, turn.end - turn.start)
            fh.write(
                f"SPEAKER {file_id} 1 {turn.start:.3f} {duration:.3f} <NA> <NA> "
                f"{turn.speaker_id} <NA> <NA>\n"
            )


def write_pyannote_outputs(
    output: Any,
    *,
    rttm_path: str | Path,
    json_path: str | Path,
    source: str,
    file_id: str,
    prefer_exclusive: bool = True,
) -> list[SpeakerTurn]:
    """Write pyannote diarization outputs across old and community-1 APIs."""

    annotation, _ = _select_pyannote_annotation(output, prefer_exclusive=prefer_exclusive)
    if hasattr(annotation, "write_rttm"):
        with Path(rttm_path).open("w", encoding="utf-8") as fh:
            annotation.write_rttm(fh)
        return normalize_rttm(rttm_path, json_path, source=source)

    turns = pyannote_output_to_turns(output, source=source, prefer_exclusive=prefer_exclusive)
    write_rttm_turns(turns, rttm_path, file_id=file_id)
    write_json(json_path, [turn.to_dict() for turn in turns])
    return turns


class ExternalDiarizationAdapter(ExternalCommandAdapter):
    candidate_type = "diarization"

    def diarize(
        self,
        *,
        audio_path: str | Path,
        output_dir: str | Path,
        candidate_id: str,
    ) -> Candidate:
        return self.run(
            output_dir=output_dir,
            candidate_id=candidate_id,
            values={"audio": str(audio_path)},
        )


def parse_rttm(path: str | Path, *, source: str = "rttm") -> list[SpeakerTurn]:
    turns: list[SpeakerTurn] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                raise AdapterError(f"unsupported RTTM line: {line}")
            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            turns.append(
                SpeakerTurn(
                    speaker_id=speaker,
                    start=start,
                    end=start + duration,
                    confidence=None,
                    overlap=False,
                    source=source,
                )
            )
    return turns


def normalize_rttm(input_path: str | Path, output_path: str | Path, *, source: str = "rttm") -> list[SpeakerTurn]:
    turns = parse_rttm(input_path, source=source)
    write_json(output_path, [turn.to_dict() for turn in turns])
    return turns


class PyannoteLocalAdapter:
    """Optional local pyannote adapter.

    This imports pyannote lazily so that the core test suite has no heavy ML
    dependency. It is intended for Colab/GPU runs.
    """

    candidate_type = "diarization"

    def __init__(self, model_name: str, token: str | None = None):
        self.model_name = model_name
        self.token = token

    def diarize(self, *, audio_path: str | Path, output_dir: str | Path, candidate_id: str) -> Candidate:
        pipeline = load_pyannote_pipeline(self.model_name, self.token)
        move_pyannote_pipeline_to_cuda_if_available(pipeline)
        diarization = pipeline(str(audio_path))
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rttm_path = out_dir / f"{candidate_id}.rttm"
        json_path = out_dir / f"{candidate_id}_speaker_turns.json"
        write_pyannote_outputs(
            diarization,
            rttm_path=rttm_path,
            json_path=json_path,
            source=self.model_name,
            file_id=Path(audio_path).stem,
        )
        return Candidate(
            candidate_id=candidate_id,
            candidate_type="diarization",
            source="pyannote_local",
            model_name=self.model_name,
            payload_path=str(json_path),
            metadata={"rttm_path": str(rttm_path)},
        )


def adapter_from_config(config: dict[str, Any]) -> ExternalDiarizationAdapter:
    return ExternalDiarizationAdapter(
        AdapterConfig(
            name=config["name"],
            model_name=config["model_name"],
            command=list(config["command"]),
            timeout_seconds=config.get("timeout_seconds"),
            metadata=dict(config.get("metadata", {})),
        )
    )
