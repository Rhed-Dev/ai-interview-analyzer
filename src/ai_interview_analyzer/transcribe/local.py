"""Local transcription with faster-whisper (optional ``[local]`` extra).

The import happens lazily inside the worker thread so the package — and the
whole test suite — works without the heavy CTranslate2 dependency installed.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from ..errors import TranscriberError
from ..models import Transcript, TranscriptSegment


class FasterWhisperTranscriber:
    """CPU/GPU transcription with no API key. Install with ``pip install -e ".[local]"``."""

    def __init__(self, model_size: str = "base") -> None:
        self._model_size = model_size

    def _transcribe_sync(self, audio_path: Path) -> Transcript:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise TranscriberError(
                "faster-whisper is not installed; install the [local] extra to use "
                "TRANSCRIBER=local"
            ) from exc

        model = WhisperModel(self._model_size, device="auto", compute_type="auto")
        raw_segments, info = model.transcribe(str(audio_path), word_timestamps=False)
        segments = [
            TranscriptSegment(start=float(seg.start), end=float(seg.end), text=seg.text.strip())
            for seg in raw_segments
            if seg.text.strip()
        ]
        if not segments:
            raise TranscriberError(f"faster-whisper produced no segments for {audio_path}")
        return Transcript(
            language=str(info.language),
            duration=float(info.duration),
            source=f"faster-whisper:{audio_path.name}",
            segments=segments,
        )

    async def transcribe(self, audio_path: Path) -> Transcript:
        return await asyncio.to_thread(self._transcribe_sync, audio_path)
