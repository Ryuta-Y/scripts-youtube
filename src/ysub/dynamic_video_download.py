"""Download helpers for small dynamic-video pilot datasets.

These helpers intentionally favor reproducible, small pilot subsets over full
corpus mirroring.  Some datasets expose video through large archives, while
others expose only video IDs and require user-side retrieval.  The summary files
therefore record both what was actually downloaded and what still requires a
user-controlled retrieval step.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dynamic_clip_registry import (
    DynamicClipRecord,
    add_clip_record,
    clip_registry_to_markdown,
    load_clip_registry,
    save_clip_registry,
)
from .io import ensure_dir, read_json, sha256_file, utc_now_iso, write_json
from .reference_subtitles import write_reference_subtitle_import
from .schemas import Utterance
from .small_data_download import (
    AVA_ACTIVE_SPEAKER_VAL_URL,
    MINILIBRIMIX_URL,
    DownloadResult,
    download_file,
)


MELD_RAW_ARCHIVE_URL = "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz"
MELD_ANNOTATION_URLS = {
    "train": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
    "dev": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv",
    "test": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv",
}
JTUBESPEECH_CSV_URL_TEMPLATE = "https://media.githubusercontent.com/media/sarulab-speech/jtubespeech/master/data/{language}/{month}.csv"
AVA_SPEECH_FILE_NAMES_URL = "https://s3.amazonaws.com/ava-dataset/annotations/ava_speech_file_names_v1.txt"
AVA_TRAINVAL_VIDEO_URL_TEMPLATE = "https://s3.amazonaws.com/ava-dataset/trainval/{file_name}"
LABOROTV_ACCESS_URL = "https://laboro.ai/activity/column/engineer/20200129_speech_dataset/"


@dataclass(frozen=True)
class MeldClipPlan:
    clip_id: str
    split: str
    dialogue_id: str
    utterance_id: str
    speaker: str
    utterance: str
    start_time: str
    end_time: str
    duration: float
    video_filename: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "split": self.split,
            "dialogue_id": self.dialogue_id,
            "utterance_id": self.utterance_id,
            "speaker": self.speaker,
            "utterance": self.utterance,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "video_filename": self.video_filename,
            "metadata": self.metadata,
        }


def _parse_bool_text(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def parse_meld_timestamp(value: str) -> float:
    """Parse MELD CSV timestamps such as ``00:01:02,345``."""
    time_part, _, milli_part = value.strip().partition(",")
    hour, minute, second = [int(part) for part in time_part.split(":")]
    millis = int((milli_part or "0").ljust(3, "0")[:3])
    return hour * 3600 + minute * 60 + second + millis / 1000.0


def meld_clip_id(split: str, row: dict[str, str]) -> str:
    return f"meld_{split}_dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}"


def meld_video_filename(row: dict[str, str]) -> str:
    return f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"


def read_meld_annotation_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def select_meld_clip_rows(
    rows: list[dict[str, str]],
    *,
    max_dialogues: int = 1,
    max_clips: int = 6,
    min_speakers: int = 2,
) -> list[dict[str, str]]:
    """Select a small multi-speaker MELD subset, keeping dialogue context."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["Dialogue_ID"], []).append(row)

    selected: list[dict[str, str]] = []
    chosen_dialogues = 0
    for _, dialogue_rows in sorted(grouped.items(), key=lambda item: int(item[0])):
        ordered = sorted(dialogue_rows, key=lambda row: int(row["Utterance_ID"]))
        speakers = {row.get("Speaker", "") for row in ordered if row.get("Speaker")}
        if len(speakers) < min_speakers:
            continue
        selected.extend(ordered[: max(1, max_clips - len(selected))])
        chosen_dialogues += 1
        if chosen_dialogues >= max_dialogues or len(selected) >= max_clips:
            break

    if not selected:
        selected = sorted(rows, key=lambda row: (int(row["Dialogue_ID"]), int(row["Utterance_ID"])))[:max_clips]
    return selected[:max_clips]


def build_meld_clip_plans(rows: list[dict[str, str]], *, split: str) -> list[MeldClipPlan]:
    plans = []
    for row in rows:
        start = parse_meld_timestamp(row["StartTime"])
        end = parse_meld_timestamp(row["EndTime"])
        duration = max(0.1, end - start)
        plans.append(
            MeldClipPlan(
                clip_id=meld_clip_id(split, row),
                split=split,
                dialogue_id=row["Dialogue_ID"],
                utterance_id=row["Utterance_ID"],
                speaker=row.get("Speaker", ""),
                utterance=row.get("Utterance", ""),
                start_time=row.get("StartTime", ""),
                end_time=row.get("EndTime", ""),
                duration=duration,
                video_filename=meld_video_filename(row),
                metadata={
                    "emotion": row.get("Emotion"),
                    "sentiment": row.get("Sentiment"),
                    "season": row.get("Season"),
                    "episode": row.get("Episode"),
                    "sr_no": row.get("Sr No."),
                },
            )
        )
    return plans


def write_meld_reference_utterance(plan: MeldClipPlan, out_path: str | Path) -> Path:
    utterance = Utterance(
        utt_id=f"{plan.clip_id}_ref_00000",
        start=0.0,
        end=plan.duration,
        raw_text=plan.utterance,
        speaker_id=plan.speaker,
        speaker_name=plan.speaker,
        confidence={"reference": 1.0},
        flags={"source": "meld_csv", "utterance_level_video": True},
    )
    return write_json(out_path, [utterance.to_dict()])


def _tar_member_matches_split(member_name: str, split: str) -> bool:
    lowered = member_name.lower()
    if split == "dev":
        return "dev" in lowered or "val" in lowered
    return split in lowered


def extract_selected_meld_videos(
    archive_path: str | Path,
    plans: list[MeldClipPlan],
    out_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, str]:
    """Extract selected utterance MP4s from the large MELD raw tarball."""
    targets = {plan.video_filename: plan for plan in plans}
    extracted: dict[str, str] = {}
    out_root = ensure_dir(out_dir)
    with tarfile.open(archive_path, "r:*") as archive:
        members_by_basename: dict[str, list[tarfile.TarInfo]] = {}
        for member in archive.getmembers():
            if member.isfile():
                members_by_basename.setdefault(Path(member.name).name, []).append(member)

        for filename, plan in targets.items():
            candidates = members_by_basename.get(filename, [])
            if not candidates:
                continue
            member = next((item for item in candidates if _tar_member_matches_split(item.name, plan.split)), candidates[0])
            target = out_root / plan.split / filename
            if target.exists() and not overwrite:
                extracted[plan.clip_id] = str(target)
                continue
            ensure_dir(target.parent)
            source = archive.extractfile(member)
            if source is None:
                continue
            with source, target.open("wb") as fh:
                shutil.copyfileobj(source, fh)
            extracted[plan.clip_id] = str(target)
    return extracted


def download_meld_video_pilot(
    *,
    out_dir: str | Path,
    registry_path: str | Path,
    split: str = "dev",
    max_dialogues: int = 1,
    max_clips: int = 6,
    min_speakers: int = 2,
    download_videos: bool = False,
    annotation_url: str | None = None,
    raw_archive_url: str = MELD_RAW_ARCHIVE_URL,
    overwrite: bool = False,
    max_bytes: int | None = 12_000_000_000,
    markdown_out: str | Path | None = None,
) -> dict[str, Any]:
    if split not in MELD_ANNOTATION_URLS:
        raise ValueError(f"unsupported MELD split: {split}")
    root = ensure_dir(out_dir)
    downloads_dir = ensure_dir(root / "downloads" / "meld")
    references_dir = ensure_dir(root / "references" / "meld")
    videos_dir = ensure_dir(root / "raw" / "meld")
    manifests_dir = ensure_dir(root / "manifests")

    annotation_path = downloads_dir / f"{split}_sent_emo.csv"
    annotation_result = download_file(annotation_url or MELD_ANNOTATION_URLS[split], annotation_path, overwrite=overwrite, max_bytes=20_000_000)
    rows = read_meld_annotation_csv(annotation_path)
    selected_rows = select_meld_clip_rows(rows, max_dialogues=max_dialogues, max_clips=max_clips, min_speakers=min_speakers)
    plans = build_meld_clip_plans(selected_rows, split=split)
    write_json(manifests_dir / f"meld_{split}_selected_clips.json", [plan.to_dict() for plan in plans])

    archive_result: DownloadResult | None = None
    extracted_videos: dict[str, str] = {}
    archive_path = downloads_dir / "MELD.Raw.tar.gz"
    if download_videos:
        archive_result = download_file(raw_archive_url, archive_path, overwrite=overwrite, max_bytes=max_bytes)
        extracted_videos = extract_selected_meld_videos(archive_path, plans, videos_dir, overwrite=overwrite)

    registry = load_clip_registry(registry_path)
    registered = []
    for plan in plans:
        ref_path = references_dir / f"{plan.clip_id}_reference_utterances.json"
        write_meld_reference_utterance(plan, ref_path)
        video_path = extracted_videos.get(plan.clip_id)
        record = DynamicClipRecord(
            clip_id=plan.clip_id,
            dataset_id="meld",
            language="en",
            video_path=video_path,
            reference_utterances_path=str(ref_path),
            speaker_labels_path=str(annotation_path),
            difficulty="medium",
            domain="multiparty_dialogue_video",
            license="GPL-3.0 dataset repository; underlying Friends clips require research-use caution",
            source_url=raw_archive_url,
            metadata={
                "split": plan.split,
                "dialogue_id": plan.dialogue_id,
                "utterance_id": plan.utterance_id,
                "speaker": plan.speaker,
                "video_filename": plan.video_filename,
                **plan.metadata,
            },
        )
        add_clip_record(registry, record)
        registered.append(record.to_dict())
    save_clip_registry(registry_path, registry)
    if markdown_out:
        Path(markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")

    summary = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset": "meld",
        "out_dir": str(root),
        "registry": str(registry_path),
        "split": split,
        "download_videos": download_videos,
        "annotation_download": annotation_result.to_dict(),
        "archive_download": archive_result.to_dict() if archive_result else None,
        "selected_clip_count": len(plans),
        "extracted_video_count": len(extracted_videos),
        "selected_clips": [plan.to_dict() for plan in plans],
        "registered_clips": registered,
        "notes": [
            "MELD provides utterance-level MP4 clips, human utterance text, and speaker labels.",
            "Set download_videos=true only when Drive has enough space for the raw archive.",
        ],
    }
    write_json(root / "meld_download_summary.json", summary)
    return summary


def _read_jtubespeech_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def download_jtubespeech_csv_subset(
    url: str,
    out_path: str | Path,
    *,
    max_clips: int = 3,
    include_auto_subs: bool = False,
    max_scan_rows: int = 200_000,
    overwrite: bool = False,
) -> DownloadResult:
    """Stream only the rows needed from a large JTubeSpeech CSV.

    The Japanese CSV is stored through Git LFS and is large.  Downloading the
    whole file just to pick 2-3 videos is wasteful, so this reads rows until it
    finds the requested number of usable candidates and writes only that subset.
    """
    out = Path(out_path)
    if out.exists() and not overwrite:
        return DownloadResult(
            url=url,
            path=str(out),
            bytes_written=out.stat().st_size,
            sha256=sha256_file(out),
            skipped=True,
            metadata={"partial": True, "source": "existing_subset"},
        )
    ensure_dir(out.parent)
    selected_count = 0
    scanned_count = 0
    request = urllib.request.Request(url, headers={"User-Agent": "ysub-research-downloader/0.1"})
    with urllib.request.urlopen(request) as response:
        import io

        text_stream = io.TextIOWrapper(response, encoding="utf-8-sig", newline="")
        reader = csv.DictReader(text_stream)
        if reader.fieldnames is None or "videoid" not in reader.fieldnames:
            raise ValueError(f"JTubeSpeech CSV did not expose expected videoid field: {reader.fieldnames}")
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                scanned_count += 1
                has_manual_sub = _parse_bool_text(row.get("sub"))
                has_auto_sub = _parse_bool_text(row.get("auto"))
                if has_manual_sub or (include_auto_subs and has_auto_sub):
                    writer.writerow(row)
                    selected_count += 1
                    if selected_count >= max_clips:
                        break
                if scanned_count >= max_scan_rows:
                    break
    return DownloadResult(
        url=url,
        path=str(out),
        bytes_written=out.stat().st_size,
        sha256=sha256_file(out),
        metadata={
            "partial": True,
            "scanned_rows": scanned_count,
            "selected_rows": selected_count,
            "max_scan_rows": max_scan_rows,
        },
    )


def _find_first_existing(patterns: list[str], root: Path) -> str | None:
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if matches:
            return str(matches[0])
    return None


def build_jtubespeech_ytdlp_command(
    *,
    video_id: str,
    out_dir: str | Path,
    language: str = "ja",
    write_auto_subs: bool = True,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--write-subs",
        "--sub-langs",
        language,
        "--convert-subs",
        "srt",
        "--merge-output-format",
        "mp4",
        "-f",
        "bv*+ba/b",
        "-o",
        str(Path(out_dir) / "%(id)s.%(ext)s"),
    ]
    if write_auto_subs:
        command.append("--write-auto-subs")
    command.append(f"https://www.youtube.com/watch?v={video_id}")
    return command


def download_jtubespeech_video_plan(
    *,
    out_dir: str | Path,
    registry_path: str | Path,
    language: str = "ja",
    month: str = "202103",
    max_clips: int = 3,
    include_auto_subs: bool = False,
    execute_ytdlp: bool = False,
    overwrite: bool = False,
    markdown_out: str | Path | None = None,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    downloads_dir = ensure_dir(root / "downloads" / "jtubespeech")
    raw_dir = ensure_dir(root / "raw" / "jtubespeech")
    references_dir = ensure_dir(root / "references" / "jtubespeech")
    manifests_dir = ensure_dir(root / "manifests")
    csv_url = JTUBESPEECH_CSV_URL_TEMPLATE.format(language=language, month=month)
    csv_path = downloads_dir / f"jtubespeech_{language}_{month}_subset.csv"
    csv_result = download_jtubespeech_csv_subset(
        csv_url,
        csv_path,
        max_clips=max_clips,
        include_auto_subs=include_auto_subs,
        overwrite=overwrite,
    )
    rows = _read_jtubespeech_csv(csv_path)
    selected = []
    for row in rows:
        has_manual_sub = _parse_bool_text(row.get("sub"))
        has_auto_sub = _parse_bool_text(row.get("auto"))
        if has_manual_sub or (include_auto_subs and has_auto_sub):
            selected.append(row)
        if len(selected) >= max_clips:
            break

    commands = []
    command_lines = []
    command_script = manifests_dir / f"jtubespeech_{language}_{month}_yt_dlp_commands.sh"
    for row in selected:
        video_id = row.get("videoid") or row.get("video_id")
        if not video_id:
            continue
        command = build_jtubespeech_ytdlp_command(video_id=video_id, out_dir=raw_dir, language=language)
        commands.append({"video_id": video_id, "command": command, "url": f"https://www.youtube.com/watch?v={video_id}"})
        command_lines.append(" ".join(command))
        if execute_ytdlp:
            subprocess.run(command, check=True)
    command_script.write_text("\n".join(command_lines) + ("\n" if command_lines else ""), encoding="utf-8")

    registry = load_clip_registry(registry_path)
    registered = []
    for row in selected:
        video_id = row.get("videoid") or row.get("video_id")
        if not video_id:
            continue
        clip_id = f"jtubespeech_{language}_{video_id}"
        video_path = _find_first_existing([f"{video_id}.mp4", f"{video_id}.*.mp4"], raw_dir)
        subtitle_path = _find_first_existing([f"{video_id}.{language}.srt", f"{video_id}.*.{language}.srt", f"{video_id}.{language}.vtt", f"{video_id}.*.{language}.vtt"], raw_dir)
        reference_utterances = None
        if subtitle_path:
            reference_utterances = str(references_dir / f"{clip_id}_reference_utterances.json")
            write_reference_subtitle_import(
                subtitle_path,
                reference_utterances,
                video_id=clip_id,
                markdown_path=references_dir / f"{clip_id}_reference_script.md",
                text_path=references_dir / f"{clip_id}_reference_text.txt",
                source="jtubespeech_youtube_subtitles",
            )
        if video_path or reference_utterances:
            record = DynamicClipRecord(
                clip_id=clip_id,
                dataset_id="jtubespeech",
                language=language,
                video_path=video_path,
                reference_utterances_path=reference_utterances,
                reference_subtitle_path=subtitle_path,
                domain="japanese_youtube",
                difficulty="medium",
                source_url=f"https://www.youtube.com/watch?v={video_id}",
                license="YouTube-source metadata; respect source video terms",
                metadata={"row": row, "retrieval": "yt-dlp" if execute_ytdlp else "planned"},
            )
            add_clip_record(registry, record)
            registered.append(record.to_dict())
    save_clip_registry(registry_path, registry)
    if markdown_out:
        Path(markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")

    summary = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset": "jtubespeech",
        "out_dir": str(root),
        "registry": str(registry_path),
        "language": language,
        "month": month,
        "execute_ytdlp": execute_ytdlp,
        "metadata_download": csv_result.to_dict(),
        "selected_clip_count": len(selected),
        "registered_clip_count": len(registered),
        "yt_dlp_command_script": str(command_script),
        "commands": commands,
        "registered_clips": registered,
        "notes": [
            "JTubeSpeech provides YouTube video IDs and subtitle availability metadata.",
            "Only a small selected CSV subset is stored locally; the full Japanese CSV is large.",
            "Video retrieval is intentionally explicit because availability and terms depend on the source video.",
        ],
    }
    write_json(root / "jtubespeech_download_summary.json", summary)
    return summary


def _safe_member_target(root: Path, member_name: str) -> Path:
    target = (root / member_name).resolve()
    if not str(target).startswith(str(root.resolve())):
        raise ValueError(f"unsafe archive member path: {member_name}")
    return target


def _download_optional_file(url: str | None, out_path: Path, *, overwrite: bool, max_bytes: int | None) -> str | None:
    if not url:
        return None
    return download_file(url, out_path, overwrite=overwrite, max_bytes=max_bytes).path


def read_url_manifest(path: str | Path) -> list[dict[str, str]]:
    source = Path(path)
    if source.suffix.lower() == ".json":
        data = read_json(source)
        if isinstance(data, dict):
            rows = data.get("clips", data.get("items", []))
        else:
            rows = data
        return [dict(row) for row in rows]
    with source.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def download_racing_game_commentary_pilot(
    *,
    out_dir: str | Path,
    registry_path: str | Path,
    url_manifest_path: str | Path | None = None,
    max_clips: int = 3,
    overwrite: bool = False,
    max_bytes: int | None = 2_000_000_000,
    markdown_out: str | Path | None = None,
) -> dict[str, Any]:
    """Register RacingGame data when the user has obtained download URLs.

    The public corpus page requires an application flow.  Once the user has
    received URLs or local mirrors, this helper downloads the first few rows from
    a simple URL manifest and normalizes SRT files into reference utterances.
    """
    root = ensure_dir(out_dir)
    raw_dir = ensure_dir(root / "raw" / "racing_game_commentary")
    references_dir = ensure_dir(root / "references" / "racing_game_commentary")
    registry = load_clip_registry(registry_path)

    rows = read_url_manifest(url_manifest_path)[:max_clips] if url_manifest_path else []
    registered = []
    downloads = []
    for index, row in enumerate(rows):
        clip_id = row.get("clip_id") or row.get("id") or f"racing_{index + 1:03d}"
        video_path = _download_optional_file(row.get("video_url"), raw_dir / f"{clip_id}.mp4", overwrite=overwrite, max_bytes=max_bytes)
        audio_path = _download_optional_file(row.get("audio_url"), raw_dir / f"{clip_id}.wav", overwrite=overwrite, max_bytes=max_bytes)
        subtitle_url = row.get("srt_url") or row.get("subtitle_url") or row.get("reference_subtitle_url")
        subtitle_path = _download_optional_file(subtitle_url, references_dir / f"{clip_id}.srt", overwrite=overwrite, max_bytes=max_bytes)
        reference_utterances = None
        if subtitle_path:
            reference_utterances = str(references_dir / f"{clip_id}_reference_utterances.json")
            write_reference_subtitle_import(
                subtitle_path,
                reference_utterances,
                video_id=clip_id,
                markdown_path=references_dir / f"{clip_id}_reference_script.md",
                text_path=references_dir / f"{clip_id}_reference_text.txt",
                source="racing_game_commentary_srt",
            )
        record = DynamicClipRecord(
            clip_id=clip_id,
            dataset_id="racing_game_commentary",
            language=row.get("language", "ja_or_en"),
            video_path=video_path,
            audio_path=audio_path,
            reference_utterances_path=reference_utterances,
            reference_subtitle_path=subtitle_path,
            domain="game_sports_commentary",
            difficulty=row.get("difficulty", "medium"),
            source_url=row.get("source_url") or row.get("video_url"),
            license="Application-based corpus access; follow obtained license terms",
            metadata={key: value for key, value in row.items() if key not in {"video_url", "audio_url", "srt_url", "subtitle_url"}},
        )
        add_clip_record(registry, record)
        registered.append(record.to_dict())
        downloads.append({"clip_id": clip_id, "video_path": video_path, "audio_path": audio_path, "subtitle_path": subtitle_path})

    save_clip_registry(registry_path, registry)
    if markdown_out:
        Path(markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")

    summary = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset": "racing_game_commentary",
        "out_dir": str(root),
        "registry": str(registry_path),
        "url_manifest_path": str(url_manifest_path) if url_manifest_path else None,
        "selected_clip_count": len(rows),
        "registered_clip_count": len(registered),
        "downloads": downloads,
        "registered_clips": registered,
        "notes": [
            "RacingGame Commentary is a strong game/sports-style target, but corpus access is application-based.",
            "Provide a CSV/JSON URL manifest after access is granted to download and register 2-3 clips.",
        ],
    }
    write_json(root / "racing_game_commentary_download_summary.json", summary)
    return summary


def read_ava_file_names(path: str | Path, *, max_clips: int) -> list[str]:
    names = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            name = line.strip()
            if not name:
                continue
            names.append(name)
            if len(names) >= max_clips:
                break
    return names


def _extract_ava_labels_for_video_ids(archive_path: Path, video_ids: set[str], out_dir: Path) -> dict[str, str]:
    extracted: dict[str, str] = {}
    ensure_dir(out_dir)
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            stem = Path(member.name).stem.removesuffix("-activespeaker")
            if stem not in video_ids:
                continue
            target = _safe_member_target(out_dir, Path(member.name).name)
            source = archive.extractfile(member)
            if source is None:
                continue
            with source, target.open("wb") as fh:
                shutil.copyfileobj(source, fh)
            extracted[stem] = str(target)
    return extracted


def read_ava_label_video_ids(archive_path: str | Path, *, max_clips: int) -> list[str]:
    video_ids = []
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            stem = Path(member.name).stem
            if stem.endswith("-activespeaker"):
                video_ids.append(stem.removesuffix("-activespeaker"))
            if len(video_ids) >= max_clips:
                break
    return video_ids


def download_ava_active_speaker_video_pilot(
    *,
    out_dir: str | Path,
    registry_path: str | Path,
    max_clips: int = 3,
    download_videos: bool = False,
    overwrite: bool = False,
    max_bytes: int | None = 2_000_000_000,
    markdown_out: str | Path | None = None,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    downloads_dir = ensure_dir(root / "downloads" / "ava_active_speaker")
    raw_dir = ensure_dir(root / "raw" / "ava_active_speaker")
    annotations_dir = ensure_dir(root / "annotations" / "ava_active_speaker")
    file_names_path = downloads_dir / "ava_speech_file_names_v1.txt"
    labels_archive = downloads_dir / "ava_activespeaker_val_v1.0.tar.bz2"
    file_names_result = download_file(AVA_SPEECH_FILE_NAMES_URL, file_names_path, overwrite=overwrite, max_bytes=10_000_000)
    selected_names = read_ava_file_names(file_names_path, max_clips=max_clips)
    selected_video_ids = [Path(name).stem for name in selected_names]
    labels_result = download_file(AVA_ACTIVE_SPEAKER_VAL_URL, labels_archive, overwrite=overwrite, max_bytes=max_bytes)
    extracted_labels = _extract_ava_labels_for_video_ids(labels_archive, set(selected_video_ids), annotations_dir)
    if len(extracted_labels) < min(max_clips, len(selected_video_ids)):
        selected_video_ids = read_ava_label_video_ids(labels_archive, max_clips=max_clips)
        selected_names = [f"{video_id}.mkv" for video_id in selected_video_ids]
        extracted_labels = _extract_ava_labels_for_video_ids(labels_archive, set(selected_video_ids), annotations_dir)

    video_downloads = []
    failed_video_downloads = []
    registry = load_clip_registry(registry_path)
    registered = []
    for file_name, video_id in zip(selected_names, selected_video_ids):
        video_path = None
        if download_videos:
            video_target = raw_dir / file_name
            video_url = AVA_TRAINVAL_VIDEO_URL_TEMPLATE.format(file_name=file_name)
            try:
                video_path = download_file(
                    video_url,
                    video_target,
                    overwrite=overwrite,
                    max_bytes=max_bytes,
                ).path
            except Exception as exc:
                failed_video_downloads.append(
                    {
                        "video_id": video_id,
                        "file_name": file_name,
                        "url": video_url,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )
                continue
            video_downloads.append({"video_id": video_id, "path": video_path})
        active_speaker_path = extracted_labels.get(video_id) or str(labels_archive)
        record = DynamicClipRecord(
            clip_id=f"ava_active_speaker_{video_id}",
            dataset_id="ava_active_speaker",
            language="multi",
            video_path=video_path,
            active_speaker_path=active_speaker_path,
            domain="active_speaker_video",
            difficulty="hard",
            source_url=f"https://www.youtube.com/watch?v={video_id}",
            license="CC BY 4.0 annotations; source videos follow AVA dataset terms",
            metadata={"video_id": video_id, "file_name": file_name, "download_videos": download_videos},
        )
        add_clip_record(registry, record)
        registered.append(record.to_dict())
    save_clip_registry(registry_path, registry)
    if markdown_out:
        Path(markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")

    summary = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset": "ava_active_speaker",
        "out_dir": str(root),
        "registry": str(registry_path),
        "download_videos": download_videos,
        "file_names_download": file_names_result.to_dict(),
        "labels_download": labels_result.to_dict(),
        "selected_file_names": selected_names,
        "extracted_label_count": len(extracted_labels),
        "video_downloads": video_downloads,
        "failed_video_downloads": failed_video_downloads,
        "registered_clips": registered,
        "registered_clip_count": len(registered),
        "success": bool(registered) or not download_videos,
        "partial_failure_count": len(failed_video_downloads),
        "notes": [
            "AVA ActiveSpeaker is for visual active-speaker evidence, not ASR transcript evaluation.",
            "Video downloads are explicit because each AVA source video is relatively large.",
        ],
    }
    write_json(root / "ava_active_speaker_download_summary.json", summary)
    return summary


def _zip_extract_member(archive: zipfile.ZipFile, member: str, out_root: Path) -> str:
    target = _safe_member_target(out_root, member)
    ensure_dir(target.parent)
    with archive.open(member) as source, target.open("wb") as fh:
        shutil.copyfileobj(source, fh)
    return str(target)


def _minilibrimix_role(member_name: str) -> str | None:
    lowered = member_name.replace("\\", "/").lower()
    if not lowered.endswith(".wav"):
        return None
    if "/mix_" in lowered or "/mix/" in lowered:
        return "mixture"
    if "/s1/" in lowered:
        return "s1"
    if "/s2/" in lowered:
        return "s2"
    if "/noise/" in lowered:
        return "noise"
    return None


def extract_minilibrimix_subset(
    zip_path: str | Path,
    out_dir: str | Path,
    *,
    max_mixtures: int = 3,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    out_root = ensure_dir(out_dir)
    extracted = []
    with zipfile.ZipFile(zip_path) as archive:
        wav_members = [name for name in archive.namelist() if _minilibrimix_role(name)]
        mixtures = [name for name in wav_members if _minilibrimix_role(name) == "mixture"]
        by_basename: dict[str, dict[str, str]] = {}
        for name in wav_members:
            role = _minilibrimix_role(name)
            if not role:
                continue
            by_basename.setdefault(Path(name).name, {})[role] = name
        for mix_member in mixtures[:max_mixtures]:
            basename = Path(mix_member).name
            members = by_basename.get(basename, {})
            item_dir = ensure_dir(out_root / Path(basename).stem)
            mixture_target = item_dir / "mixture.wav"
            if overwrite or not mixture_target.exists():
                with archive.open(mix_member) as source, mixture_target.open("wb") as fh:
                    shutil.copyfileobj(source, fh)
            source_dir = ensure_dir(item_dir / "sources")
            source_paths = {}
            for role in ["s1", "s2", "noise"]:
                member = members.get(role)
                if not member:
                    continue
                target = source_dir / f"{role}.wav"
                if overwrite or not target.exists():
                    with archive.open(member) as source, target.open("wb") as fh:
                        shutil.copyfileobj(source, fh)
                source_paths[role] = str(target)
            extracted.append({"mixture_id": Path(basename).stem, "mixture_path": str(mixture_target), "source_dir": str(source_dir), "sources": source_paths})
            if len(extracted) >= max_mixtures:
                break
    return extracted


def download_minilibrimix_dynamic_pilot(
    *,
    out_dir: str | Path,
    registry_path: str | Path,
    max_clips: int = 3,
    download_archive: bool = False,
    overwrite: bool = False,
    max_bytes: int | None = 1_000_000_000,
    markdown_out: str | Path | None = None,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    downloads_dir = ensure_dir(root / "downloads" / "minilibrimix")
    raw_dir = ensure_dir(root / "raw" / "minilibrimix")
    zip_path = downloads_dir / "MiniLibriMix.zip"
    archive_result: DownloadResult | None = None
    extracted = []
    if download_archive:
        archive_result = download_file(MINILIBRIMIX_URL, zip_path, overwrite=overwrite, max_bytes=max_bytes)
        extracted = extract_minilibrimix_subset(zip_path, raw_dir, max_mixtures=max_clips, overwrite=overwrite)

    registry = load_clip_registry(registry_path)
    registered = []
    for item in extracted:
        clip_id = f"minilibrimix_{item['mixture_id']}"
        record = DynamicClipRecord(
            clip_id=clip_id,
            dataset_id="minilibrimix",
            language="en",
            audio_path=item["mixture_path"],
            clean_sources_dir=item["source_dir"],
            domain="speech_separation",
            difficulty="easy_medium",
            source_url=MINILIBRIMIX_URL,
            license="CC BY 4.0",
            metadata={"sources": item["sources"], "mixture_id": item["mixture_id"]},
        )
        add_clip_record(registry, record)
        registered.append(record.to_dict())
    save_clip_registry(registry_path, registry)
    if markdown_out:
        Path(markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")

    summary = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset": "minilibrimix",
        "out_dir": str(root),
        "registry": str(registry_path),
        "download_archive": download_archive,
        "archive_download": archive_result.to_dict() if archive_result else None,
        "selected_clip_count": len(extracted),
        "extracted_mixtures": extracted,
        "registered_clips": registered,
        "notes": [
            "MiniLibriMix has mixture and clean source waveforms for objective speech separation evaluation.",
            "It has no video, so it is registered as an audio/separation evidence dataset.",
        ],
    }
    write_json(root / "minilibrimix_download_summary.json", summary)
    return summary


def download_reazonspeech_audio_pilot(
    *,
    out_dir: str | Path,
    registry_path: str | Path,
    config_name: str = "tiny",
    split: str = "train",
    max_clips: int = 3,
    execute_hf: bool = False,
    hf_token: str | None = None,
    markdown_out: str | Path | None = None,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    raw_dir = ensure_dir(root / "raw" / "reazonspeech")
    references_dir = ensure_dir(root / "references" / "reazonspeech")
    registry = load_clip_registry(registry_path)
    registered = []
    plan = {
        "dataset": "reazon-research/reazonspeech",
        "config": config_name,
        "split": split,
        "max_clips": max_clips,
        "requires": ["datasets", "soundfile", "accepted Hugging Face dataset terms", "HF_TOKEN"],
    }
    if execute_hf:
        try:
            from datasets import load_dataset  # type: ignore
            import soundfile as sf  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install datasets and soundfile before executing ReazonSpeech download.") from exc
        ds = load_dataset("reazon-research/reazonspeech", config_name, split=split, streaming=True, token=hf_token or os.environ.get("HF_TOKEN"), trust_remote_code=True)
        for index, row in enumerate(ds):
            if index >= max_clips:
                break
            audio = row["audio"]
            clip_id = f"reazonspeech_{config_name}_{index:03d}"
            audio_path = raw_dir / f"{clip_id}.wav"
            sf.write(audio_path, audio["array"], audio["sampling_rate"])
            duration = len(audio["array"]) / float(audio["sampling_rate"])
            reference_path = references_dir / f"{clip_id}_reference_utterances.json"
            utterance = Utterance(
                utt_id=f"{clip_id}_ref_00000",
                start=0.0,
                end=duration,
                raw_text=row.get("transcription", ""),
                confidence={"reference": 1.0},
                flags={"source": "reazonspeech_hf"},
            )
            write_json(reference_path, [utterance.to_dict()])
            record = DynamicClipRecord(
                clip_id=clip_id,
                dataset_id="reazonspeech",
                language="ja",
                audio_path=str(audio_path),
                reference_utterances_path=str(reference_path),
                domain="japanese_asr_audio",
                difficulty="medium",
                source_url="https://huggingface.co/datasets/reazon-research/reazonspeech",
                license="CDLA-Sharing-1.0 and ReazonSpeech terms",
                metadata={"config": config_name, "split": split, "source_name": row.get("name")},
            )
            add_clip_record(registry, record)
            registered.append(record.to_dict())
    save_clip_registry(registry_path, registry)
    if markdown_out:
        Path(markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")
    summary = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset": "reazonspeech",
        "out_dir": str(root),
        "registry": str(registry_path),
        "execute_hf": execute_hf,
        "plan": plan,
        "registered_clip_count": len(registered),
        "registered_clips": registered,
        "notes": [
            "ReazonSpeech is Japanese ASR audio with transcription, not video-grounded multi-speaker data.",
            "Execution requires accepting the Hugging Face dataset terms and using HF_TOKEN.",
        ],
    }
    write_json(root / "reazonspeech_download_summary.json", summary)
    return summary


def download_laborotvspeech_access_plan(
    *,
    out_dir: str | Path,
    registry_path: str | Path,
    local_manifest_path: str | Path | None = None,
    max_clips: int = 3,
    overwrite: bool = False,
    max_bytes: int | None = 1_000_000_000,
    markdown_out: str | Path | None = None,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    raw_dir = ensure_dir(root / "raw" / "laborotvspeech")
    references_dir = ensure_dir(root / "references" / "laborotvspeech")
    registry = load_clip_registry(registry_path)
    rows = read_url_manifest(local_manifest_path)[:max_clips] if local_manifest_path else []
    registered = []
    for index, row in enumerate(rows):
        clip_id = row.get("clip_id") or row.get("id") or f"laborotv_{index + 1:03d}"
        audio_path = _download_optional_file(row.get("audio_url"), raw_dir / f"{clip_id}.wav", overwrite=overwrite, max_bytes=max_bytes)
        transcript = row.get("transcript") or row.get("text") or row.get("transcription", "")
        reference_path = None
        if transcript:
            reference_path = str(references_dir / f"{clip_id}_reference_utterances.json")
            write_json(
                reference_path,
                [
                    Utterance(
                        utt_id=f"{clip_id}_ref_00000",
                        start=float(row.get("start", 0.0) or 0.0),
                        end=float(row.get("end", row.get("duration", 1.0)) or 1.0),
                        raw_text=transcript,
                        flags={"source": "laborotvspeech_manifest"},
                    ).to_dict()
                ],
            )
        record = DynamicClipRecord(
            clip_id=clip_id,
            dataset_id="laborotvspeech",
            language="ja",
            audio_path=audio_path,
            reference_utterances_path=reference_path,
            domain="japanese_tv_asr_audio",
            difficulty="medium",
            source_url=row.get("source_url") or LABOROTV_ACCESS_URL,
            license="Application-based corpus access; follow LaboroTVSpeech terms",
            metadata=row,
        )
        add_clip_record(registry, record)
        registered.append(record.to_dict())
    save_clip_registry(registry_path, registry)
    if markdown_out:
        Path(markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")
    summary = {
        "schema_version": "1.0",
        "created_at": utc_now_iso(),
        "dataset": "laborotvspeech",
        "out_dir": str(root),
        "registry": str(registry_path),
        "local_manifest_path": str(local_manifest_path) if local_manifest_path else None,
        "registered_clip_count": len(registered),
        "registered_clips": registered,
        "access_url": LABOROTV_ACCESS_URL,
        "notes": [
            "LaboroTVSpeech requires an application before corpus download.",
            "After access, provide a local CSV/JSON manifest with audio_url and transcript fields to register 2-3 samples.",
        ],
    }
    write_json(root / "laborotvspeech_download_summary.json", summary)
    return summary


def load_dynamic_download_summary(path: str | Path) -> dict[str, Any]:
    return read_json(path)
