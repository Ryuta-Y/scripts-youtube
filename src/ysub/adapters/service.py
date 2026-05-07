"""Free-tier service candidate normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ysub.io import read_json, utc_now_iso, write_json
from ysub.schemas import Candidate, ServiceUsage, WordToken


def normalize_assemblyai_response(input_path: str | Path, output_path: str | Path) -> list[dict[str, Any]]:
    """Normalize AssemblyAI utterances to project utterance-like records."""
    data = read_json(input_path)
    utterances = []
    for idx, item in enumerate(data.get("utterances", []), start=1):
        utterances.append(
            {
                "utt_id": f"assemblyai_{idx:06d}",
                "start": item.get("start", 0) / 1000.0,
                "end": item.get("end", 0) / 1000.0,
                "speaker_id": f"speaker_{item.get('speaker')}",
                "raw_text": item.get("text", ""),
                "confidence": {"asr": item.get("confidence")},
                "flags": {"service_candidate": True},
            }
        )
    write_json(output_path, utterances)
    return utterances


def normalize_deepgram_response(input_path: str | Path, output_path: str | Path) -> list[WordToken]:
    """Normalize a Deepgram-like word list into project word schema."""
    data = read_json(input_path)
    words = []
    channels = data.get("results", {}).get("channels", [])
    for channel in channels:
        alternatives = channel.get("alternatives", [])
        if not alternatives:
            continue
        for item in alternatives[0].get("words", []):
            words.append(
                WordToken.from_dict(
                    {
                        "word": item.get("word", ""),
                        "start": item.get("start"),
                        "end": item.get("end"),
                        "asr_confidence": item.get("confidence"),
                        "speaker_candidates": [
                            {
                                "speaker_id": f"speaker_{item['speaker']}",
                                "score": 1.0,
                                "source": "deepgram",
                            }
                        ]
                        if "speaker" in item
                        else [],
                    }
                )
            )
    write_json(output_path, [word.to_dict() for word in words])
    return words


def create_service_candidate(
    *,
    service_name: str,
    model_name: str,
    raw_response_path: str | Path,
    normalized_payload_path: str | Path,
    output_usage_path: str | Path,
    candidate_id: str,
    privacy_allowed: bool,
    api_region: str | None = None,
    free_quota_status: str | None = None,
    estimated_cost_usd: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> Candidate:
    usage = ServiceUsage(
        service_name=service_name,
        model_name=model_name,
        api_region=api_region,
        free_quota_status=free_quota_status,
        estimated_cost_usd=estimated_cost_usd,
        terms_checked_at=utc_now_iso(),
        privacy_allowed=privacy_allowed,
        metadata=metadata or {},
    )
    write_json(output_usage_path, usage.to_dict())
    return Candidate(
        candidate_id=candidate_id,
        candidate_type="service",
        source=service_name,
        model_name=model_name,
        payload_path=str(normalized_payload_path),
        metadata={
            "raw_response_path": str(raw_response_path),
            "usage_path": str(output_usage_path),
            "privacy_allowed": privacy_allowed,
        },
    )
