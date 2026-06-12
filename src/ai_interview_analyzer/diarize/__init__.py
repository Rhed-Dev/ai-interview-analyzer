"""Diarization backends behind a single :class:`Diarizer` protocol."""

from .base import DiarizationResult, Diarizer
from .heuristic import TurnTakingDiarizer

__all__ = ["DiarizationResult", "Diarizer", "TurnTakingDiarizer"]
