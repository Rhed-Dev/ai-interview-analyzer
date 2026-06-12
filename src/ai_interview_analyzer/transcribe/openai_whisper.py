"""Whisper API transcription via the OpenAI-compatible HTTP endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from ..errors import TranscriberError
from ..models import Transcript, TranscriptSegment


class OpenAIWhisperTranscriber:
    """Transcribes audio with the hosted Whisper API (``verbose_json`` timestamps)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "whisper-1",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 300.0,
    ) -> None:
        if not api_key:
            raise TranscriberError("OPENAI_API_KEY is required for the Whisper API transcriber")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def transcribe(self, audio_path: Path) -> Transcript:
        try:
            content = audio_path.read_bytes()
        except OSError as exc:
            raise TranscriberError(f"cannot read audio file: {audio_path}") from exc

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    data={"model": self._model, "response_format": "verbose_json"},
                    files={"file": (audio_path.name, content)},
                )
        except httpx.HTTPError as exc:
            raise TranscriberError(f"Whisper API request failed: {exc}") from exc
        if response.status_code != 200:
            raise TranscriberError(
                f"Whisper API returned HTTP {response.status_code}: {response.text[:300]}"
            )

        payload: dict[str, Any] = response.json()
        segments = [
            TranscriptSegment(
                start=float(raw["start"]),
                end=float(raw["end"]),
                text=str(raw["text"]).strip(),
            )
            for raw in payload.get("segments", [])
            if str(raw.get("text", "")).strip()
        ]
        if not segments:
            raise TranscriberError("Whisper API returned no usable segments")
        duration = float(payload.get("duration") or segments[-1].end)
        return Transcript(
            language=str(payload.get("language", "en")),
            duration=duration,
            source=f"whisper:{audio_path.name}",
            segments=segments,
        )
