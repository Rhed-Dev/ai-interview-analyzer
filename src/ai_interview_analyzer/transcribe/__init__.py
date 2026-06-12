"""Transcription backends behind a single :class:`Transcriber` protocol."""

from .base import Transcriber
from .fake import FakeTranscriber
from .local import FasterWhisperTranscriber
from .openai_whisper import OpenAIWhisperTranscriber

__all__ = [
    "FakeTranscriber",
    "FasterWhisperTranscriber",
    "OpenAIWhisperTranscriber",
    "Transcriber",
]
