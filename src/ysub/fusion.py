"""Evidence fusion from ASR words and speaker turns."""

from __future__ import annotations

from collections import defaultdict

from .schemas import SpeakerCandidate, SpeakerTurn, Utterance, WordToken


def time_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def speaker_candidates_for_word(
    word: WordToken,
    turns: list[SpeakerTurn],
    *,
    min_overlap: float = 0.001,
) -> list[SpeakerCandidate]:
    scores: dict[str, float] = defaultdict(float)
    duration = max(word.end - word.start, min_overlap)
    for turn in turns:
        overlap = time_overlap(word.start, word.end, turn.start, turn.end)
        if overlap >= min_overlap:
            turn_conf = 1.0 if turn.confidence is None else turn.confidence
            scores[turn.speaker_id] += (overlap / duration) * turn_conf
    candidates = [
        SpeakerCandidate(speaker_id=speaker_id, score=score, source="diarization_overlap")
        for speaker_id, score in scores.items()
    ]
    return sorted(candidates, key=lambda item: item.score, reverse=True)


def assign_speakers_to_words(words: list[WordToken], turns: list[SpeakerTurn]) -> list[WordToken]:
    assigned = []
    for word in words:
        candidates = speaker_candidates_for_word(word, turns)
        assigned.append(
            WordToken(
                word=word.word,
                start=word.start,
                end=word.end,
                asr_confidence=word.asr_confidence,
                speaker_candidates=candidates or word.speaker_candidates,
            )
        )
    return assigned


def top_speaker(word: WordToken) -> str | None:
    if not word.speaker_candidates:
        return None
    return max(word.speaker_candidates, key=lambda item: item.score).speaker_id


def words_to_utterances(
    words: list[WordToken],
    *,
    video_id: str = "video",
    max_gap: float = 0.8,
    split_on_speaker_change: bool = True,
) -> list[Utterance]:
    sorted_words = sorted(words, key=lambda item: (item.start, item.end))
    utterances: list[Utterance] = []
    current: list[WordToken] = []
    current_speaker: str | None = None

    def flush() -> None:
        nonlocal current, current_speaker
        if not current:
            return
        start = current[0].start
        end = current[-1].end
        text = " ".join(word.word for word in current)
        idx = len(utterances) + 1
        conf_values = [
            word.asr_confidence
            for word in current
            if word.asr_confidence is not None
        ]
        speaker_scores = [
            word.speaker_candidates[0].score
            for word in current
            if word.speaker_candidates
        ]
        utterances.append(
            Utterance(
                utt_id=f"{video_id}_{idx:06d}",
                start=start,
                end=end,
                raw_text=text,
                speaker_id=current_speaker,
                confidence={
                    "asr": sum(conf_values) / len(conf_values) if conf_values else None,
                    "speaker": sum(speaker_scores) / len(speaker_scores) if speaker_scores else None,
                },
                flags={
                    "overlap": any(len(word.speaker_candidates) > 1 for word in current),
                    "needs_review": current_speaker is None,
                },
                words=list(current),
            )
        )
        current = []
        current_speaker = None

    for word in sorted_words:
        speaker = top_speaker(word)
        if not current:
            current = [word]
            current_speaker = speaker
            continue
        gap = word.start - current[-1].end
        speaker_changed = speaker != current_speaker and split_on_speaker_change
        sentence_boundary = current[-1].word.endswith((".", "?", "!", "。", "？", "！"))
        if gap > max_gap or speaker_changed or sentence_boundary:
            flush()
        current.append(word)
        current_speaker = speaker
    flush()
    return utterances


def fuse_words_and_turns(
    words: list[WordToken],
    turns: list[SpeakerTurn],
    *,
    video_id: str = "video",
    max_gap: float = 0.8,
) -> list[Utterance]:
    assigned = assign_speakers_to_words(words, turns)
    return words_to_utterances(assigned, video_id=video_id, max_gap=max_gap)
