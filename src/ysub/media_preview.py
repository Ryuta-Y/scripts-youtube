"""Create media previews for generated subtitles."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .io import ensure_dir


def ffmpeg_filter_quote(path: str | Path) -> str:
    text = str(Path(path))
    return "'" + text.replace("\\", "\\\\").replace("'", r"\'").replace(":", r"\:") + "'"


def build_subtitle_preview_command(
    *,
    subtitle_path: str | Path,
    out_video_path: str | Path,
    audio_path: str | Path | None = None,
    video_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    background_color: str = "0x101820",
    max_duration_seconds: float | None = None,
) -> list[str]:
    if not audio_path and not video_path:
        raise ValueError("audio_path or video_path is required")

    subtitle_filter = (
        f"subtitles={ffmpeg_filter_quote(subtitle_path)}:"
        "force_style='FontName=Arial,FontSize=28,Outline=2,Shadow=1,Alignment=2,MarginV=56'"
    )

    if video_path:
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            subtitle_filter,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
        ]
        if audio_path:
            command.extend(["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0", "-shortest"])
        else:
            command.extend(["-c:a", "copy"])
    else:
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={background_color}:s={width}x{height}:r={fps}",
            "-i",
            str(audio_path),
            "-vf",
            subtitle_filter,
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
        ]
    if max_duration_seconds is not None and max_duration_seconds > 0:
        command.extend(["-t", str(max_duration_seconds)])
    command.append(str(out_video_path))
    return command


def create_subtitle_preview_video(
    *,
    subtitle_path: str | Path,
    out_video_path: str | Path,
    audio_path: str | Path | None = None,
    video_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    max_duration_seconds: float | None = None,
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to create a subtitle preview video")
    out = Path(out_video_path)
    ensure_dir(out.parent)
    command = build_subtitle_preview_command(
        subtitle_path=subtitle_path,
        out_video_path=out,
        audio_path=audio_path,
        video_path=video_path,
        width=width,
        height=height,
        fps=fps,
        max_duration_seconds=max_duration_seconds,
    )
    subprocess.run(command, check=True)
    return out
