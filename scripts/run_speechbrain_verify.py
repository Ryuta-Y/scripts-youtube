"""Run SpeechBrain speaker verification for enrollment vs extracted audio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _floatish(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _boolish(value) -> bool:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "item"):
        return bool(value.item())
    return bool(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enrollment-audio", required=True)
    parser.add_argument("--candidate-audio", required=True)
    parser.add_argument("--speaker-id", required=True)
    parser.add_argument("--candidate-id", default="speaker_verification")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--savedir", default="pretrained_models/spkrec-ecapa-voxceleb")
    args = parser.parse_args()

    try:
        try:
            from speechbrain.inference.speaker import SpeakerRecognition  # type: ignore
        except ImportError:
            from speechbrain.pretrained import SpeakerRecognition  # type: ignore
    except ImportError as exc:
        raise SystemExit("speechbrain is required for this script.") from exc

    verifier = SpeakerRecognition.from_hparams(source=args.model, savedir=args.savedir)
    score, prediction = verifier.verify_files(args.enrollment_audio, args.candidate_audio)
    result = {
        "speaker_id": args.speaker_id,
        "candidate_id": args.candidate_id,
        "score": _floatish(score),
        "accepted": _boolish(prediction),
        "source": "speechbrain_speaker_recognition",
        "model_name": args.model,
        "enrollment_audio": str(Path(args.enrollment_audio).resolve()),
        "candidate_audio": str(Path(args.candidate_audio).resolve()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
