"""Dataset inventory for pre-large-data research planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .exceptions import SchemaError
from .io import read_json, utc_now_iso, write_json


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    name: str
    task: str
    split: str | None = None
    language: str | None = None
    path: str | None = None
    license: str | None = None
    has_audio: bool = False
    has_video: bool = False
    has_speaker_labels: bool = False
    has_transcript: bool = False
    has_highlight_labels: bool = False
    has_clean_sources: bool = False
    difficulty: str | None = None
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetRecord":
        for key in ["dataset_id", "name", "task"]:
            if not data.get(key):
                raise SchemaError(f"dataset record requires {key}")
        return cls(
            dataset_id=str(data["dataset_id"]),
            name=str(data["name"]),
            task=str(data["task"]),
            split=data.get("split"),
            language=data.get("language"),
            path=data.get("path"),
            license=data.get("license"),
            has_audio=bool(data.get("has_audio", False)),
            has_video=bool(data.get("has_video", False)),
            has_speaker_labels=bool(data.get("has_speaker_labels", False)),
            has_transcript=bool(data.get("has_transcript", False)),
            has_highlight_labels=bool(data.get("has_highlight_labels", False)),
            has_clean_sources=bool(data.get("has_clean_sources", False)),
            difficulty=data.get("difficulty"),
            notes=str(data.get("notes", "")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "task": self.task,
            "split": self.split,
            "language": self.language,
            "path": self.path,
            "license": self.license,
            "has_audio": self.has_audio,
            "has_video": self.has_video,
            "has_speaker_labels": self.has_speaker_labels,
            "has_transcript": self.has_transcript,
            "has_highlight_labels": self.has_highlight_labels,
            "has_clean_sources": self.has_clean_sources,
            "difficulty": self.difficulty,
            "notes": self.notes,
            "metadata": self.metadata,
        }


def default_dataset_records() -> list[DatasetRecord]:
    return [
        DatasetRecord(
            dataset_id="ami",
            name="AMI Meeting Corpus",
            task="diarization_speaker_attributed_asr",
            language="en",
            has_audio=True,
            has_video=True,
            has_speaker_labels=True,
            has_transcript=True,
            difficulty="medium",
            notes="Good for meeting-style diarization and speaker-attributed transcription.",
        ),
        DatasetRecord(
            dataset_id="voxconverse",
            name="VoxConverse",
            task="diarization",
            language="en",
            has_audio=True,
            has_speaker_labels=True,
            difficulty="medium_hard",
            notes="In-the-wild diarization benchmark.",
        ),
        DatasetRecord(
            dataset_id="voxceleb",
            name="VoxCeleb",
            task="speaker_verification_audio_visual",
            language="multi",
            has_audio=True,
            has_video=True,
            has_speaker_labels=True,
            difficulty="medium_hard",
            notes="YouTube interview clips for speaker identity and enrollment-style experiments.",
        ),
        DatasetRecord(
            dataset_id="ava_active_speaker",
            name="AVA ActiveSpeaker",
            task="active_speaker_detection",
            language="multi",
            has_audio=True,
            has_video=True,
            has_speaker_labels=True,
            difficulty="hard",
            notes="Face-level speaking labels for audio-visual fusion.",
        ),
        DatasetRecord(
            dataset_id="ava_speech",
            name="AVA Speech",
            task="speech_activity_detection",
            language="multi",
            has_audio=True,
            has_video=True,
            difficulty="hard",
            notes="Movie/YouTube speech activity labels with clean speech, speech+music, and speech+noise conditions.",
        ),
        DatasetRecord(
            dataset_id="tvqa",
            name="TVQA / TVQA+",
            task="dynamic_dialogue_video_subtitle_context",
            language="en",
            has_audio=True,
            has_video=True,
            has_transcript=True,
            difficulty="hard",
            notes="TV-show clips with subtitles and visual QA grounding; useful for moving multi-person dialogue if access is available.",
        ),
        DatasetRecord(
            dataset_id="meld",
            name="MELD",
            task="multiparty_multimodal_dialogue",
            language="en",
            has_audio=True,
            has_video=True,
            has_speaker_labels=True,
            has_transcript=True,
            difficulty="medium",
            notes="Friends utterance clips with text, speaker, audio, video, emotion, and sentiment labels.",
        ),
        DatasetRecord(
            dataset_id="egocom",
            name="EgoCom",
            task="multiperson_multimodal_conversation",
            language="en",
            has_audio=True,
            has_video=True,
            has_speaker_labels=True,
            has_transcript=True,
            difficulty="hard",
            notes="Egocentric multi-person conversations with word-level time-stamped transcripts and speaker labels.",
        ),
        DatasetRecord(
            dataset_id="lrs2_lrs3",
            name="LRS2 / LRS3",
            task="audio_visual_speech_recognition",
            language="en",
            has_audio=True,
            has_video=True,
            has_transcript=True,
            difficulty="medium_hard",
            notes="In-the-wild audio-visual speech recognition with cropped face tracks and subtitles; mostly single-speaker utterances.",
        ),
        DatasetRecord(
            dataset_id="muavic",
            name="MuAViC",
            task="multilingual_audio_visual_asr_translation",
            language="multi",
            has_audio=True,
            has_video=True,
            has_transcript=True,
            difficulty="medium",
            notes="TED/TEDx audio-visual speech corpus in 9 languages with transcriptions and translations.",
        ),
        DatasetRecord(
            dataset_id="jtubespeech",
            name="JTubeSpeech",
            task="japanese_youtube_asr_speaker_verification",
            language="ja",
            has_audio=True,
            has_video=True,
            has_transcript=True,
            difficulty="medium",
            notes="Japanese YouTube video list and subtitle pipeline for ASR and speaker verification.",
        ),
        DatasetRecord(
            dataset_id="reazonspeech",
            name="ReazonSpeech",
            task="japanese_asr",
            language="ja",
            has_audio=True,
            has_transcript=True,
            difficulty="medium",
            notes="Large Japanese TV-derived ASR corpus; useful for Japanese ASR but not video-grounded speaker attribution.",
        ),
        DatasetRecord(
            dataset_id="laborotvspeech",
            name="LaboroTVSpeech",
            task="japanese_tv_asr",
            language="ja",
            has_audio=True,
            has_transcript=True,
            difficulty="medium",
            notes="Japanese TV audio/subtitle speech corpus for ASR evaluation.",
        ),
        DatasetRecord(
            dataset_id="librimix",
            name="LibriMix",
            task="speech_separation",
            language="en",
            has_audio=True,
            has_clean_sources=True,
            difficulty="easy_medium",
            notes="Synthetic clean-source speech separation evaluation.",
        ),
        DatasetRecord(
            dataset_id="whamr",
            name="WHAMR!",
            task="noisy_reverberant_speech_separation",
            language="en",
            has_audio=True,
            has_clean_sources=True,
            difficulty="medium_hard",
            notes="Noisy/reverberant source separation benchmark.",
        ),
        DatasetRecord(
            dataset_id="racing_game_commentary",
            name="RacingGame Commentary Dataset",
            task="game_video_commentary_asr_vlm",
            language="ja_or_en",
            has_audio=True,
            has_video=True,
            has_transcript=True,
            difficulty="medium",
            notes="Racing game video, commentary audio, SRT transcript, and structured race data; strong game/sports-style pilot candidate.",
        ),
        DatasetRecord(
            dataset_id="soccernet_echoes",
            name="SoccerNet-Echoes",
            task="sports_commentary_weak_asr_multimodal",
            language="multi",
            has_audio=True,
            has_video=True,
            has_transcript=True,
            difficulty="hard",
            notes="Soccer broadcast commentary transcripts are ASR-generated; useful for sports pipelines but weak as ground truth.",
        ),
        DatasetRecord(
            dataset_id="soccernet_caption",
            name="SoccerNet-Caption",
            task="sports_dense_video_captioning",
            language="en",
            has_video=True,
            has_transcript=True,
            has_highlight_labels=True,
            difficulty="hard",
            notes="Timestamped soccer textual commentaries for visual caption/highlight research, not spoken-transcript ASR ground truth.",
        ),
        DatasetRecord(
            dataset_id="caster",
            name="CASTER",
            task="esports_commentary_generation",
            language="en",
            has_video=True,
            has_transcript=True,
            difficulty="hard",
            notes="StarCraft replay-rendered clips with aligned commentary text and structured state; no original broadcast audio.",
        ),
        DatasetRecord(
            dataset_id="qvhighlights",
            name="QVHighlights",
            task="highlight_moment_retrieval",
            language="en",
            has_video=True,
            has_transcript=True,
            has_highlight_labels=True,
            difficulty="medium",
            notes="Useful for selective subtitle/highlight experiments.",
        ),
        DatasetRecord(
            dataset_id="custom_youtube_small",
            name="Custom YouTube-style Reviewed Subset",
            task="full_system_evaluation",
            language="ja_or_en",
            has_audio=True,
            has_video=True,
            has_speaker_labels=False,
            has_transcript=False,
            has_highlight_labels=False,
            difficulty="variable",
            notes="Small human-reviewed set should be created before large data.",
        ),
    ]


def write_default_inventory(path: str | Path) -> Path:
    inventory = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "datasets": [record.to_dict() for record in default_dataset_records()],
    }
    return write_json(path, inventory)


def validate_inventory(data: dict[str, Any]) -> list[DatasetRecord]:
    if data.get("schema_version") != "1.0":
        raise SchemaError("inventory.schema_version must be '1.0'")
    records = [DatasetRecord.from_dict(item) for item in data.get("datasets", [])]
    ids = [record.dataset_id for record in records]
    if len(ids) != len(set(ids)):
        raise SchemaError("dataset_id values must be unique")
    return records


def load_inventory(path: str | Path) -> list[DatasetRecord]:
    return validate_inventory(read_json(path))


def inventory_to_markdown(records: list[DatasetRecord]) -> str:
    lines = [
        "| dataset | task | audio | video | speakers | transcript | highlights | clean sources | difficulty |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for record in records:
        lines.append(
            "| "
            + " | ".join(
                [
                    record.name,
                    record.task,
                    "yes" if record.has_audio else "no",
                    "yes" if record.has_video else "no",
                    "yes" if record.has_speaker_labels else "no",
                    "yes" if record.has_transcript else "no",
                    "yes" if record.has_highlight_labels else "no",
                    "yes" if record.has_clean_sources else "no",
                    record.difficulty or "",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
