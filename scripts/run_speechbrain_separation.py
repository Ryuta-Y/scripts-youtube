"""Run SpeechBrain SepFormer-style blind source separation.

This is a comparison candidate, not the primary TSE path. For known-speaker
research, verify separated streams with speaker verification before using them.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed-audio", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="speechbrain/sepformer-wsj02mix")
    parser.add_argument("--savedir", default="pretrained_models/sepformer")
    args = parser.parse_args()

    try:
        import torchaudio  # type: ignore
        try:
            from speechbrain.inference.separation import SepformerSeparation  # type: ignore
        except ImportError:
            from speechbrain.pretrained import SepformerSeparation  # type: ignore
    except ImportError as exc:
        raise SystemExit("speechbrain and torchaudio are required for this script.") from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    separator = SepformerSeparation.from_hparams(source=args.model, savedir=args.savedir)
    estimates = separator.separate_file(path=str(args.mixed_audio))
    if estimates.dim() == 2:
        estimates = estimates.unsqueeze(0)
    if estimates.dim() != 3:
        raise SystemExit(f"unexpected separation tensor shape: {tuple(estimates.shape)}")
    for idx in range(estimates.shape[-1]):
        path = out_dir / f"separated_source_{idx}.wav"
        torchaudio.save(str(path), estimates[:, :, idx].detach().cpu(), 8000)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
