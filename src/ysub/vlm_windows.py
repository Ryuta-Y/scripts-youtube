"""Video-window extraction for VLM evidence collection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil
import subprocess
from typing import Any

from .io import ensure_dir, write_json
from .schemas import Utterance


@dataclass(frozen=True)
class VlmVideoWindow:
    window_id: str
    utt_id: str
    clip_id: str
    video_path: str
    output_path: str
    start: float
    end: float
    utterance_start: float
    utterance_end: float
    include_audio: bool = True
    reason: str = "uncertainty_context"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VlmVideoWindow":
        return cls(
            window_id=str(data["window_id"]),
            utt_id=str(data["utt_id"]),
            clip_id=str(data["clip_id"]),
            video_path=str(data["video_path"]),
            output_path=str(data["output_path"]),
            start=float(data["start"]),
            end=float(data["end"]),
            utterance_start=float(data["utterance_start"]),
            utterance_end=float(data["utterance_end"]),
            include_audio=bool(data.get("include_audio", True)),
            reason=str(data.get("reason", "uncertainty_context")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "utt_id": self.utt_id,
            "clip_id": self.clip_id,
            "video_path": self.video_path,
            "output_path": self.output_path,
            "start": self.start,
            "end": self.end,
            "utterance_start": self.utterance_start,
            "utterance_end": self.utterance_end,
            "include_audio": self.include_audio,
            "reason": self.reason,
            "metadata": self.metadata,
        }


def compute_vlm_window_times(
    utterance: Utterance,
    *,
    pre_roll: float = 3.0,
    post_roll: float = 3.0,
    max_duration: float = 12.0,
) -> tuple[float, float]:
    if pre_roll < 0 or post_roll < 0 or max_duration <= 0:
        raise ValueError("pre_roll/post_roll must be non-negative and max_duration must be positive")
    start = max(0.0, utterance.start - pre_roll)
    end = utterance.end + post_roll
    if end <= start:
        end = start + min(max_duration, 0.25)
    if end - start > max_duration:
        speech_duration = max(0.001, utterance.end - utterance.start)
        if speech_duration >= max_duration:
            start = max(0.0, utterance.start)
            end = start + max_duration
        else:
            extra = max_duration - speech_duration
            context_total = pre_roll + post_roll
            pre_context = 0.0 if context_total <= 0 else extra * (pre_roll / context_total)
            pre_context = min(pre_roll, pre_context)
            start = max(0.0, utterance.start - pre_context)
            end = start + max_duration
    return round(start, 3), round(end, 3)


def build_vlm_window_command(window: VlmVideoWindow) -> list[str]:
    duration = max(0.001, window.end - window.start)
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{window.start:.3f}",
        "-i",
        window.video_path,
        "-t",
        f"{duration:.3f}",
        "-map",
        "0:v:0",
    ]
    if window.include_audio:
        command.extend(["-map", "0:a:0?"])
    else:
        command.append("-an")
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if window.include_audio:
        command.extend(["-c:a", "aac", "-b:a", "128k"])
    command.append(window.output_path)
    return command


def plan_vlm_windows(
    utterances: list[Utterance],
    *,
    video_path: str | Path,
    out_dir: str | Path,
    clip_id: str,
    pre_roll: float = 3.0,
    post_roll: float = 3.0,
    max_duration: float = 12.0,
    include_audio: bool = True,
    reason: str = "uncertainty_context",
    only_flagged: bool = False,
) -> list[VlmVideoWindow]:
    out_root = ensure_dir(out_dir)
    windows: list[VlmVideoWindow] = []
    for utterance in utterances:
        if only_flagged and not utterance.flags:
            continue
        start, end = compute_vlm_window_times(utterance, pre_roll=pre_roll, post_roll=post_roll, max_duration=max_duration)
        safe_utt = "".join(char if char.isalnum() or char in "_.-" else "_" for char in utterance.utt_id)
        output_path = out_root / f"{safe_utt}_vlm_window.mp4"
        window_id = f"{clip_id}_{safe_utt}_vlm"
        windows.append(
            VlmVideoWindow(
                window_id=window_id,
                utt_id=utterance.utt_id,
                clip_id=clip_id,
                video_path=str(Path(video_path)),
                output_path=str(output_path),
                start=start,
                end=end,
                utterance_start=utterance.start,
                utterance_end=utterance.end,
                include_audio=include_audio,
                reason=reason,
                metadata={"utterance_text": utterance.raw_text[:240], "speaker_id": utterance.speaker_id},
            )
        )
    return windows


def write_vlm_window_plan(windows: list[VlmVideoWindow], out_path: str | Path) -> Path:
    return write_json(out_path, {"schema_version": "1.0", "window_count": len(windows), "windows": windows})


def extract_vlm_windows(windows: list[VlmVideoWindow], *, dry_run: bool = False) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not dry_run and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to extract VLM video windows")
    for window in windows:
        command = build_vlm_window_command(window)
        if dry_run:
            results.append({**window.to_dict(), "command": command, "returncode": None, "dry_run": True})
            continue
        Path(window.output_path).parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        results.append(
            {
                **window.to_dict(),
                "command": command,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "dry_run": False,
            }
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {window.window_id}: {result.stderr}")
    return results
