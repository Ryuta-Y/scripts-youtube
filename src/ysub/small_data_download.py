"""Small pilot dataset download and registration helpers.

The downloader is intentionally conservative: it downloads a small AMI meeting
by default, registers every artifact, and can derive a reference transcript
from AMI word-level XML annotations when the manual annotation archive is
available.
"""

from __future__ import annotations

import csv
import shutil
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from .data_registry import add_asset_record, load_asset_manifest, register_asset, save_asset_manifest
from .fusion import words_to_utterances
from .io import ensure_dir, read_json, sha256_file, utc_now_iso, write_json
from .schemas import SpeakerCandidate, WordToken


AMI_MANUAL_ANNOTATIONS_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AMI_AUTO_ANNOTATIONS_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_auto_1.5.1.zip"
AMI_MEETING_AUDIO_TEMPLATE = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting_id}/audio/{meeting_id}.{stream}.wav"
AVA_ACTIVE_SPEAKER_TRAIN_URL = "https://research.google.com/ava/download/ava_activespeaker_train_v1.0.tar.bz2"
AVA_ACTIVE_SPEAKER_VAL_URL = "https://research.google.com/ava/download/ava_activespeaker_val_v1.0.tar.bz2"
AVA_SPEECH_LABELS_URL = "https://research.google.com/ava/download/ava_speech_labels_v1.csv"
MINILIBRIMIX_URL = "https://zenodo.org/records/3871592/files/MiniLibriMix.zip?download=1"


@dataclass(frozen=True)
class DownloadResult:
    url: str
    path: str
    bytes_written: int
    sha256: str | None = None
    skipped: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "path": self.path,
            "bytes_written": self.bytes_written,
            "sha256": self.sha256,
            "skipped": self.skipped,
            "metadata": self.metadata,
        }


def ami_audio_url(meeting_id: str, stream: str = "Mix-Headset") -> str:
    return AMI_MEETING_AUDIO_TEMPLATE.format(meeting_id=meeting_id, stream=stream)


def _copy_file_url(url: str, out_path: Path, *, overwrite: bool) -> DownloadResult:
    source = Path(url.removeprefix("file://"))
    if out_path.exists() and not overwrite:
        return DownloadResult(url=url, path=str(out_path), bytes_written=out_path.stat().st_size, sha256=sha256_file(out_path), skipped=True)
    ensure_dir(out_path.parent)
    shutil.copyfile(source, out_path)
    return DownloadResult(url=url, path=str(out_path), bytes_written=out_path.stat().st_size, sha256=sha256_file(out_path))


def download_file(
    url: str,
    out_path: str | Path,
    *,
    overwrite: bool = False,
    max_bytes: int | None = None,
    chunk_size: int = 1024 * 1024,
) -> DownloadResult:
    """Download one file with an optional size limit."""
    out = Path(out_path)
    if url.startswith("file://"):
        return _copy_file_url(url, out, overwrite=overwrite)
    if out.exists() and not overwrite:
        return DownloadResult(url=url, path=str(out), bytes_written=out.stat().st_size, sha256=sha256_file(out), skipped=True)
    ensure_dir(out.parent)
    request = urllib.request.Request(url, headers={"User-Agent": "ysub-research-downloader/0.1"})
    with urllib.request.urlopen(request) as response:
        length = response.headers.get("Content-Length")
        if max_bytes is not None and length is not None and int(length) > max_bytes:
            raise ValueError(f"refusing download larger than max_bytes: {length} > {max_bytes}")
        written = 0
        with out.open("wb") as fh:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                written += len(chunk)
                if max_bytes is not None and written > max_bytes:
                    fh.close()
                    out.unlink(missing_ok=True)
                    raise ValueError(f"download exceeded max_bytes: {written} > {max_bytes}")
                fh.write(chunk)
    return DownloadResult(url=url, path=str(out), bytes_written=out.stat().st_size, sha256=sha256_file(out))


def safe_extract_zip(zip_path: str | Path, out_dir: str | Path) -> list[Path]:
    root = ensure_dir(out_dir).resolve()
    extracted = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (root / member.filename).resolve()
            if not str(target).startswith(str(root)):
                raise ValueError(f"unsafe zip member path: {member.filename}")
            archive.extract(member, root)
            if target.is_file():
                extracted.append(target)
    return extracted


def safe_extract_tar(tar_path: str | Path, out_dir: str | Path, *, max_members: int | None = None) -> list[Path]:
    root = ensure_dir(out_dir).resolve()
    extracted = []
    with tarfile.open(tar_path) as archive:
        members = archive.getmembers()
        if max_members is not None:
            members = members[:max_members]
        for member in members:
            target = (root / member.name).resolve()
            if not str(target).startswith(str(root)):
                raise ValueError(f"unsafe tar member path: {member.name}")
        archive.extractall(root, members=members)
        for member in members:
            target = (root / member.name).resolve()
            if target.is_file():
                extracted.append(target)
    return extracted


def _tag_name(element: ElementTree.Element) -> str:
    return element.tag.split("}", 1)[-1]


def _speaker_from_ami_words_path(path: Path) -> str:
    parts = path.name.split(".")
    if len(parts) >= 3 and parts[-2] == "words":
        return parts[-3]
    if len(parts) >= 2:
        return parts[-2]
    return "unknown"


def parse_ami_words_xml(path: str | Path) -> list[WordToken]:
    """Parse one AMI `*.words.xml` file into reference word tokens."""
    xml_path = Path(path)
    speaker = _speaker_from_ami_words_path(xml_path)
    tree = ElementTree.parse(xml_path)
    words = []
    for elem in tree.iter():
        if _tag_name(elem) != "w":
            continue
        text = " ".join("".join(elem.itertext()).split())
        if not text:
            continue
        start = elem.attrib.get("starttime") or elem.attrib.get("start")
        end = elem.attrib.get("endtime") or elem.attrib.get("end")
        if start is None or end is None:
            continue
        words.append(
            WordToken(
                word=text,
                start=float(start),
                end=float(end),
                speaker_candidates=[SpeakerCandidate(speaker_id=f"speaker_{speaker}", score=1.0, source="ami_reference")],
            )
        )
    return words


def find_ami_words_xml(root: str | Path, meeting_id: str) -> list[Path]:
    base = Path(root)
    return sorted(base.rglob(f"{meeting_id}.*.words.xml"))


def derive_ami_reference(
    annotations_root: str | Path,
    *,
    meeting_id: str,
    out_dir: str | Path,
    max_gap: float = 0.8,
) -> dict[str, str]:
    """Create reference words, utterances, and plain transcript from AMI XML."""
    words = []
    for path in find_ami_words_xml(annotations_root, meeting_id):
        words.extend(parse_ami_words_xml(path))
    words = sorted(words, key=lambda item: (item.start, item.end, item.word))
    if not words:
        raise FileNotFoundError(f"no AMI words XML found for {meeting_id} under {annotations_root}")
    out = ensure_dir(out_dir)
    utterances = words_to_utterances(words, video_id=meeting_id, max_gap=max_gap)
    words_path = out / f"{meeting_id}_reference_words.json"
    utterances_path = out / f"{meeting_id}_reference_utterances.json"
    transcript_path = out / f"{meeting_id}_reference_transcript.txt"
    write_json(words_path, [word.to_dict() for word in words])
    write_json(utterances_path, [utterance.to_dict() for utterance in utterances])
    transcript_path.write_text("\n".join(f"{u.start:.2f}\t{u.end:.2f}\t{u.speaker_id or ''}\t{u.raw_text}" for u in utterances) + "\n", encoding="utf-8")
    return {
        "reference_words": str(words_path),
        "reference_utterances": str(utterances_path),
        "reference_transcript": str(transcript_path),
    }


def _register_download(manifest: dict[str, Any], path: str | Path, *, asset_type: str, role: str, video_id: str | None = None, speaker_id: str | None = None, language: str | None = "en", metadata: dict[str, Any] | None = None) -> None:
    add_asset_record(
        manifest,
        register_asset(
            path,
            asset_type=asset_type,
            role=role,
            video_id=video_id,
            speaker_id=speaker_id,
            language=language,
            metadata=metadata,
        ),
    )


def download_ami_pilot(
    *,
    out_dir: str | Path,
    asset_manifest_path: str | Path,
    dataset_id: str = "ami_small_pilot",
    meeting_id: str = "ES2002a",
    streams: list[str] | None = None,
    download_annotations: bool = True,
    extract_reference: bool = True,
    overwrite: bool = False,
    max_bytes: int | None = 250_000_000,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    downloads_dir = ensure_dir(root / "downloads")
    extracted_dir = ensure_dir(root / "extracted")
    reference_dir = ensure_dir(root / "reference")
    manifest = load_asset_manifest(asset_manifest_path, dataset_id=dataset_id)
    results = []

    for stream in streams or ["Mix-Headset"]:
        url = ami_audio_url(meeting_id, stream)
        target = downloads_dir / f"{meeting_id}.{stream}.wav"
        result = download_file(url, target, overwrite=overwrite, max_bytes=max_bytes)
        results.append(result.to_dict())
        role = "mixed_audio" if stream.startswith("Mix") else "enrollment_audio"
        _register_download(
            manifest,
            target,
            asset_type="audio",
            role=role,
            video_id=meeting_id,
            metadata={"source_url": url, "dataset": "AMI", "stream": stream, "license": "CC BY 4.0"},
        )

    annotation_root = None
    if download_annotations:
        annotations_zip = downloads_dir / "ami_public_manual_1.6.2.zip"
        result = download_file(AMI_MANUAL_ANNOTATIONS_URL, annotations_zip, overwrite=overwrite, max_bytes=max_bytes)
        results.append(result.to_dict())
        _register_download(
            manifest,
            annotations_zip,
            asset_type="annotation",
            role="reference_annotation_archive",
            video_id=meeting_id,
            metadata={"source_url": AMI_MANUAL_ANNOTATIONS_URL, "dataset": "AMI", "license": "CC BY 4.0"},
        )
        annotation_root = extracted_dir / "ami_public_manual_1.6.2"
        if extract_reference and not annotation_root.exists():
            safe_extract_zip(annotations_zip, annotation_root)

    references: dict[str, str] = {}
    if extract_reference:
        if annotation_root is None:
            annotation_root = extracted_dir / "ami_public_manual_1.6.2"
        references = derive_ami_reference(annotation_root, meeting_id=meeting_id, out_dir=reference_dir)
        _register_download(manifest, references["reference_words"], asset_type="transcript", role="reference_words", video_id=meeting_id, metadata={"derived_from": "AMI manual words XML"})
        _register_download(manifest, references["reference_utterances"], asset_type="transcript", role="reference_utterances", video_id=meeting_id, metadata={"derived_from": "AMI manual words XML"})
        _register_download(manifest, references["reference_transcript"], asset_type="transcript", role="reference_transcript", video_id=meeting_id, metadata={"derived_from": "AMI manual words XML"})

    save_asset_manifest(asset_manifest_path, manifest)
    summary = {
        "created_at": utc_now_iso(),
        "dataset": "ami",
        "dataset_id": dataset_id,
        "meeting_id": meeting_id,
        "out_dir": str(root),
        "asset_manifest_path": str(asset_manifest_path),
        "downloads": results,
        "references": references,
    }
    write_json(root / "download_summary.json", summary)
    return summary


def ava_label_url(split: str) -> str:
    if split == "train":
        return AVA_ACTIVE_SPEAKER_TRAIN_URL
    if split == "val":
        return AVA_ACTIVE_SPEAKER_VAL_URL
    if split == "speech":
        return AVA_SPEECH_LABELS_URL
    raise ValueError("split must be train, val, or speech")


def ava_active_speaker_csv_to_segments(csv_path: str | Path, out_path: str | Path) -> list[dict[str, Any]]:
    segments = []
    with Path(csv_path).open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or row[0] == "video_id":
                continue
            if len(row) < 5:
                continue
            if len(row) >= 8:
                video_id, timestamp = row[:2]
                bbox = [float(value) for value in row[2:6]]
                label = row[6]
                entity_id = row[7]
            else:
                video_id, timestamp, box, label, entity_id = row[:5]
                bbox = [float(value) for value in box.split(",")] if "," in box else None
            start = float(timestamp)
            score = 1.0 if label == "SPEAKING_AND_AUDIBLE" else 0.5 if label == "SPEAKING_BUT_NOT_AUDIBLE" else 0.0
            segments.append(
                {
                    "track_id": entity_id,
                    "speaker_id": None,
                    "start": start,
                    "end": start + 0.04,
                    "score": score,
                    "source": "ava_active_speaker_reference",
                    "bbox": bbox,
                    "metadata": {"video_id": video_id, "label": label},
                }
            )
    write_json(out_path, segments)
    return segments


def download_ava_labels_pilot(
    *,
    out_dir: str | Path,
    asset_manifest_path: str | Path,
    dataset_id: str = "ava_active_speaker_small_pilot",
    split: str = "val",
    extract: bool = True,
    max_csv_files: int = 1,
    overwrite: bool = False,
    max_bytes: int | None = 250_000_000,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    downloads_dir = ensure_dir(root / "downloads")
    extracted_dir = ensure_dir(root / "extracted")
    reference_dir = ensure_dir(root / "reference")
    manifest = load_asset_manifest(asset_manifest_path, dataset_id=dataset_id)
    url = ava_label_url(split)
    suffix = ".csv" if split == "speech" else ".tar.bz2"
    archive_path = downloads_dir / f"ava_{split}_labels{suffix}"
    result = download_file(url, archive_path, overwrite=overwrite, max_bytes=max_bytes)
    _register_download(
        manifest,
        archive_path,
        asset_type="annotation",
        role="active_speaker_label_archive" if split != "speech" else "speech_activity_labels",
        metadata={"source_url": url, "dataset": "AVA", "split": split, "license": "CC BY 4.0"},
    )
    derived = []
    if extract and split != "speech":
        files = safe_extract_tar(archive_path, extracted_dir, max_members=None)
        csv_files = [path for path in files if path.suffix == ".csv"][:max_csv_files]
        for csv_file in csv_files:
            out_json = reference_dir / f"{csv_file.stem}_active_speaker_segments.json"
            ava_active_speaker_csv_to_segments(csv_file, out_json)
            _register_download(
                manifest,
                out_json,
                asset_type="active_speaker",
                role="active_speaker_reference",
                video_id=csv_file.stem,
                metadata={"derived_from": str(csv_file), "dataset": "AVA"},
            )
            derived.append(str(out_json))
    save_asset_manifest(asset_manifest_path, manifest)
    summary = {
        "created_at": utc_now_iso(),
        "dataset": "ava",
        "dataset_id": dataset_id,
        "split": split,
        "out_dir": str(root),
        "asset_manifest_path": str(asset_manifest_path),
        "download": result.to_dict(),
        "derived": derived,
    }
    write_json(root / "download_summary.json", summary)
    return summary


def download_minilibrimix_pilot(
    *,
    out_dir: str | Path,
    asset_manifest_path: str | Path,
    dataset_id: str = "minilibrimix_small_pilot",
    overwrite: bool = False,
    max_bytes: int | None = 800_000_000,
) -> dict[str, Any]:
    root = ensure_dir(out_dir)
    downloads_dir = ensure_dir(root / "downloads")
    manifest = load_asset_manifest(asset_manifest_path, dataset_id=dataset_id)
    zip_path = downloads_dir / "MiniLibriMix.zip"
    result = download_file(MINILIBRIMIX_URL, zip_path, overwrite=overwrite, max_bytes=max_bytes)
    _register_download(
        manifest,
        zip_path,
        asset_type="annotation",
        role="separation_dataset_archive",
        metadata={"source_url": MINILIBRIMIX_URL, "dataset": "MiniLibriMix", "license": "CC BY 4.0"},
    )
    save_asset_manifest(asset_manifest_path, manifest)
    summary = {
        "created_at": utc_now_iso(),
        "dataset": "minilibrimix",
        "dataset_id": dataset_id,
        "out_dir": str(root),
        "asset_manifest_path": str(asset_manifest_path),
        "download": result.to_dict(),
    }
    write_json(root / "download_summary.json", summary)
    return summary
