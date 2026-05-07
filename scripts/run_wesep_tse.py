"""Run a WeSep-style target speaker extraction command.

WeSep installations and recipes can differ. This runner intentionally accepts a
command template instead of hard-coding one unstable API. The command must write
the extracted target speech to `--output-wav`.

Example:

python scripts/run_wesep_tse.py \
  --mixed-audio mix.wav \
  --enrollment-audio enroll.wav \
  --speaker-id speaker_A \
  --output-wav out/speaker_A.wav \
  --command python -m your_wesep_infer --mixed ${mixed_audio} --enroll ${enrollment_audio} --out ${output_wav}
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from string import Template


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed-audio", required=True)
    parser.add_argument("--enrollment-audio", required=True)
    parser.add_argument("--speaker-id", required=True)
    parser.add_argument("--output-wav", required=True)
    parser.add_argument("--metadata-out")
    parser.add_argument("--command", nargs="+", required=True)
    parser.add_argument("--timeout-seconds", type=int)
    args = parser.parse_args()

    output_wav = Path(args.output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    values = {
        "mixed_audio": str(Path(args.mixed_audio).resolve()),
        "enrollment_audio": str(Path(args.enrollment_audio).resolve()),
        "speaker_id": args.speaker_id,
        "output_wav": str(output_wav.resolve()),
        "output_dir": str(output_wav.parent.resolve()),
    }
    command = [Template(part).safe_substitute(values) for part in args.command]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=args.timeout_seconds)
    metadata = {
        "speaker_id": args.speaker_id,
        "mixed_audio": values["mixed_audio"],
        "enrollment_audio": values["enrollment_audio"],
        "output_wav": values["output_wav"],
        "command": [shlex.quote(part) for part in command],
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    metadata_out = Path(args.metadata_out) if args.metadata_out else output_wav.with_suffix(".metadata.json")
    metadata_out.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if result.returncode != 0:
        raise SystemExit(f"WeSep command failed. See {metadata_out}")
    if not output_wav.exists():
        raise SystemExit(f"WeSep command succeeded but output WAV does not exist: {output_wav}")
    print(output_wav)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
