"""Run an external active-speaker detector and preserve a trace log."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from string import Template


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--raw-out", required=True)
    parser.add_argument("--metadata-out")
    parser.add_argument("--command", nargs="+", required=True)
    parser.add_argument("--timeout-seconds", type=int)
    args = parser.parse_args()

    raw_out = Path(args.raw_out)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    values = {
        "video": str(Path(args.video).resolve()),
        "raw_out": str(raw_out.resolve()),
        "output_dir": str(raw_out.parent.resolve()),
    }
    command = [Template(part).safe_substitute(values) for part in args.command]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=args.timeout_seconds)
    metadata = {
        "video": values["video"],
        "raw_out": values["raw_out"],
        "command": [shlex.quote(part) for part in command],
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    metadata_out = Path(args.metadata_out) if args.metadata_out else raw_out.with_suffix(".metadata.json")
    metadata_out.parent.mkdir(parents=True, exist_ok=True)
    metadata_out.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result.returncode != 0:
        raise SystemExit(f"active-speaker command failed. See {metadata_out}")
    if not raw_out.exists():
        raise SystemExit(f"active-speaker command succeeded but raw output does not exist: {raw_out}")
    print(raw_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
