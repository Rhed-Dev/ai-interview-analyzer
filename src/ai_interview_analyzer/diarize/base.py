"""The diarization seam: assign a speaker to every transcript segment.

Implementations may work purely on transcript timing (the bundled
turn-taking heuristic) or on the raw audio (a pyannote.audio adapter —
that is why ``audio_path`` is part of the contract even though the
heuristic ignores it).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..models import SpeakerTurn, StrictModel, Transcript, TranscriptSegment


class DiarizationResult(StrictModel):
    """Speaker-annotated segments plus the merged turn sequence."""

    segments: list[TranscriptSegment]
    turns: list[SpeakerTurn]


class Diarizer(Protocol):
    """Interface implemented by every diarization backend."""

    def diarize(self, transcript: Transcript, audio_path: Path | None = None) -> DiarizationResult:
        """Label each segment with a speaker and merge adjacent segments into turns."""
        ...
