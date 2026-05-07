"""Run constrained LLM subtitle refinement.

By default this performs a deterministic dry run. For a real LLM, provide an
external command that accepts the prompt on stdin and returns JSON on stdout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ysub.io import read_json, write_json
from ysub.llm_refinement import (
    assess_content_preservation,
    make_refinement_prompt,
    refine_utterances_dry_run,
    run_external_llm_command,
    write_refinement_candidate,
)
from ysub.schemas import Utterance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--utterances", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--candidate-id", default="llm_refinement")
    parser.add_argument("--model-name", default="dry-run")
    parser.add_argument("--source", default="local_dry_run")
    parser.add_argument("--command", action="append", help="Command part. Repeat for argv parts.")
    parser.add_argument("--timeout-seconds", type=int)
    args = parser.parse_args()

    utterances = [Utterance.from_dict(item) for item in read_json(args.utterances)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.command:
        rows = refine_utterances_dry_run(utterances)
    else:
        rows = []
        for utterance in utterances:
            prompt = make_refinement_prompt(utterance)
            response = run_external_llm_command(
                command=args.command,
                prompt=prompt,
                output_dir=out_dir / "llm_logs",
                item_id=utterance.utt_id,
                timeout_seconds=args.timeout_seconds,
            )
            readable = response.get("readable_text", utterance.raw_text)
            subtitle = response.get("subtitle_text", readable)
            report = assess_content_preservation(utterance.raw_text, subtitle)
            rows.append(
                {
                    "utt_id": utterance.utt_id,
                    "readable_text": readable,
                    "subtitle_text": subtitle,
                    "notes": response.get("notes", ""),
                    "risk_flags": sorted(set(response.get("risk_flags", []) + report.risk_flags)),
                    "preservation": report.to_dict(),
                }
            )
    candidate = write_refinement_candidate(
        utterances=utterances,
        rows=rows,
        output_dir=out_dir,
        candidate_id=args.candidate_id,
        model_name=args.model_name,
        source=args.source,
    )
    write_json(out_dir / f"{args.candidate_id}_candidate.json", candidate.to_dict())
    print(candidate.payload_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
