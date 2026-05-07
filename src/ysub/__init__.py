"""Research pipeline for speaker-aware subtitle generation."""

from .schemas import Candidate, Decision, SpeakerTurn, Utterance, WordToken

__all__ = [
    "Candidate",
    "Decision",
    "SpeakerTurn",
    "Utterance",
    "WordToken",
]

__version__ = "0.1.0"
