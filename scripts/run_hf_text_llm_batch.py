"""Run an open-weight Hugging Face text LLM for subtitle refinement.

Input is the batch JSON emitted by run_dynamic_video_experiments.py on stdin.
Output is JSON with a `rows` list so the orchestrator can apply preservation
checks and keep the run auditable.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("model response is not a JSON object")
    return parsed


def build_prompt(utterance: dict[str, Any]) -> str:
    return (
        "You are refining ASR into readable subtitles.\n"
        "Return only JSON with keys readable_text, subtitle_text, notes, risk_flags.\n"
        "Rules: do not add unheard facts; keep speaker/timestamps unchanged; if unsure, keep raw_text.\n"
        f"Input:\n{json.dumps(utterance, ensure_ascii=False, indent=2)}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-utterances", type=int)
    args = parser.parse_args()

    payload = json.loads(sys.stdin.read())
    utterances = payload.get("utterances", [])
    if args.max_utterances:
        utterances = utterances[: args.max_utterances]

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise SystemExit("transformers and torch are required for run_hf_text_llm_batch.py") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    rows = []
    for utterance in utterances:
        prompt = build_prompt(utterance)
        messages = [{"role": "user", "content": prompt}]
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        generate_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.temperature > 0,
            "temperature": args.temperature if args.temperature > 0 else None,
        }
        generate_kwargs = {key: value for key, value in generate_kwargs.items() if value is not None}
        output_ids = model.generate(**inputs, **generate_kwargs)
        new_ids = output_ids[:, inputs.input_ids.shape[1] :]
        decoded = tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
        try:
            parsed = extract_json_object(decoded)
            rows.append(
                {
                    "utt_id": utterance.get("utt_id"),
                    "readable_text": parsed.get("readable_text", utterance.get("raw_text", "")),
                    "subtitle_text": parsed.get("subtitle_text", parsed.get("readable_text", utterance.get("raw_text", ""))),
                    "notes": parsed.get("notes", "hf_text_llm"),
                    "risk_flags": list(parsed.get("risk_flags", [])),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "utt_id": utterance.get("utt_id"),
                    "readable_text": utterance.get("raw_text", ""),
                    "subtitle_text": utterance.get("raw_text", ""),
                    "notes": f"invalid_model_json: {type(exc).__name__}",
                    "risk_flags": ["invalid_llm_json"],
                }
            )

    sys.stdout.write(json.dumps({"rows": rows}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
