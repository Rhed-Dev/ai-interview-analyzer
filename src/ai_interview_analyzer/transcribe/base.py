"""The transcription seam: anything that turns audio into a timestamped transcript.

The pipeline only ever sees this protocol, which is what makes it testable
offline and portable across vendors — Whisper API, faster-whisper, or the
deterministic fake all satisfy the same four-line contract.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..models import Transcript


class Transcriber(Protocol):
    """Interface implemented by every transcription backend."""

    async def transcribe(self, audio_path: Path) -> Transcript:
        """Produce a segment-level transcript for the given audio file."""
        ...
