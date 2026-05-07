"""Create a viewable subtitle preview video and subtitle script."""

from __future__ import annotations

import argparse
from pathlib import Path

from ysub.io import read_json
from ysub.media_preview import create_subtitle_preview_video
from ysub.schemas import Utterance
from ysub.subtitles import write_script_markdown, write_srt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--utterances", required=True)
    parser.add_argument("--subtitle")
    parser.add_argument("--audio")
    parser.add_argument("--video")
    parser.add_argument("--out-video", required=True)
    parser.add_argument("--script-out", required=True)
    parser.add_argument("--title", default="Generated Subtitle Script")
    parser.add_argument("--no-speaker", action="store_true")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    utterances = [Utterance.from_dict(item) for item in read_json(args.utterances)]
    write_script_markdown(
        args.script_out,
        utterances,
        title=args.title,
        include_speaker=not args.no_speaker,
    )

    subtitle = Path(args.subtitle) if args.subtitle else Path(args.out_video).with_suffix(".srt")
    if not subtitle.exists():
        write_srt(subtitle, utterances, include_speaker=not args.no_speaker)

    out = create_subtitle_preview_video(
        subtitle_path=subtitle,
        out_video_path=args.out_video,
        audio_path=args.audio,
        video_path=args.video,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    print(out)
    print(args.script_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
