"""Run pyannote diarization and write RTTM + normalized JSON."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ysub.adapters.diarization import (
    AdapterError,
    load_pyannote_pipeline,
    move_pyannote_pipeline_to_cuda_if_available,
    write_pyannote_outputs,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="pyannote/speaker-diarization-community-1")
    parser.add_argument("--token-env", default="HF_TOKEN")
    args = parser.parse_args()

    token = os.environ.get(args.token_env)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        pipeline = load_pyannote_pipeline(args.model, token)
    except AdapterError as exc:
        raise SystemExit("pyannote.audio is not installed. Install it in Colab before running this script.") from exc

    move_pyannote_pipeline_to_cuda_if_available(pipeline)
    diarization = pipeline(str(args.audio))
    rttm_path = out_dir / "diarization.rttm"
    json_path = out_dir / "speaker_turns.json"
    write_pyannote_outputs(
        diarization,
        rttm_path=rttm_path,
        json_path=json_path,
        source=args.model,
        file_id=Path(args.audio).stem,
    )
    print(json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
