"""Deterministic transcriber for tests and offline demos.

The transcript is derived purely from a SHA-256 digest of the audio bytes:
the same file always produces the same transcript, different files produce
different ones, and no network or model weights are ever involved. Gaps
alternate between short and long so the downstream turn-taking diarizer
has realistic structure to work with.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..errors import TranscriberError
from ..models import Transcript, TranscriptSegment

_SENTENCES = (
    "Thanks for taking the time to talk with me today.",
    "Could you walk me through your most recent project?",
    "I led the migration of our billing pipeline to an event-driven design.",
    "What was the hardest technical decision you made along the way?",
    "We had to choose between consistency and availability for the ledger.",
    "How did you validate that the new system behaved correctly?",
    "We replayed three months of production traffic against both systems.",
    "That makes sense, tell me more about the rollout strategy.",
    "We shipped it behind a flag and ramped one region at a time.",
    "Is there anything you would do differently next time?",
)

_WORDS_PER_SECOND = 2.5


class FakeTranscriber:
    """Offline stand-in for a speech-to-text model. Same bytes, same transcript."""

    async def transcribe(self, audio_path: Path) -> Transcript:
        try:
            payload = audio_path.read_bytes()
        except OSError as exc:
            raise TranscriberError(f"cannot read audio file: {audio_path}") from exc
        if not payload:
            raise TranscriberError(f"audio file is empty: {audio_path}")

        digest = hashlib.sha256(payload).digest()
        segment_count = 6 + digest[0] % 5
        segments: list[TranscriptSegment] = []
        cursor = 0.0
        for index in range(segment_count):
            sentence = _SENTENCES[digest[index + 1] % len(_SENTENCES)]
            duration = round(len(sentence.split()) / _WORDS_PER_SECOND, 2)
            segments.append(
                TranscriptSegment(
                    start=round(cursor, 2),
                    end=round(cursor + duration, 2),
                    text=sentence,
                )
            )
            gap = 0.3 if index % 2 == 0 else 1.2
            cursor = round(cursor + duration + gap, 2)
        return Transcript(
            duration=round(cursor, 2),
            source=f"fake:{audio_path.name}",
            segments=segments,
        )
