"""Run WhisperX ASR and write raw JSON.

Colab usage:

python scripts/run_whisperx.py --audio audio.wav --out-dir run/asr/whisperx --model large-v3 --language ja
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--language")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--align", action="store_true")
    args = parser.parse_args()

    try:
        import whisperx  # type: ignore
    except ImportError as exc:
        raise SystemExit("whisperx is not installed. Install it in Colab before running this script.") from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = whisperx.load_model(args.model, args.device, compute_type=args.compute_type, language=args.language)
    result = model.transcribe(str(args.audio), batch_size=args.batch_size, language=args.language)

    if args.align:
        language_code = result.get("language") or args.language
        if language_code:
            align_model, metadata = whisperx.load_align_model(language_code=language_code, device=args.device)
            result = whisperx.align(result["segments"], align_model, metadata, str(args.audio), args.device)

    output = out_dir / "whisperx_raw.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
