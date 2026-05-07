"""Run Qwen-VL on extracted video windows for subtitle context.

The dynamic B5 stage sends a JSON payload on stdin with `windows`. Each window
contains an `output_path` pointing to a short MP4 clip. This script loads one
VLM process, analyzes every window, and prints JSON with `responses`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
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


def window_prompt(window: dict[str, Any]) -> str:
    return (
        "You are reviewing a short video clip for subtitle generation.\n"
        "Return only JSON with keys: visible_context, active_speaker_hint, subtitle_hint, highlight_hint, confidence, risk_flags.\n"
        "Focus on what is visible/audible in this window. Do not invent unseen facts.\n"
        f"Window metadata:\n{json.dumps(window, ensure_ascii=False, indent=2)}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-pixels", type=int, default=360 * 420)
    parser.add_argument("--limit-windows", type=int)
    args = parser.parse_args()

    payload = json.loads(sys.stdin.read())
    windows = payload.get("windows", [])
    if args.limit_windows:
        windows = windows[: args.limit_windows]

    try:
        import torch  # type: ignore
        from qwen_vl_utils import process_vision_info  # type: ignore
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # type: ignore
    except ImportError as exc:
        raise SystemExit("transformers, qwen-vl-utils, torch, and a video backend are required for VLM execution.") from exc

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    responses = []
    for window in windows:
        video_path = window.get("output_path")
        if not video_path or not Path(video_path).exists():
            responses.append(
                {
                    "window_id": window.get("window_id"),
                    "error": "window_video_missing",
                    "risk_flags": ["window_video_missing"],
                    "confidence": 0.0,
                }
            )
            continue
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path, "fps": args.fps, "max_pixels": args.max_pixels},
                    {"type": "text", "text": window_prompt(window)},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        try:
            image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                **video_kwargs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(model.device)
            generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            generated_trimmed = [
                output_ids[len(input_ids) :] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            decoded = processor.batch_decode(generated_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            parsed = extract_json_object(decoded)
            parsed["window_id"] = window.get("window_id")
            parsed["utt_id"] = window.get("utt_id")
            responses.append(parsed)
        except Exception as exc:
            responses.append(
                {
                    "window_id": window.get("window_id"),
                    "utt_id": window.get("utt_id"),
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "risk_flags": ["vlm_window_failed"],
                    "confidence": 0.0,
                }
            )

    sys.stdout.write(json.dumps({"responses": responses}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
