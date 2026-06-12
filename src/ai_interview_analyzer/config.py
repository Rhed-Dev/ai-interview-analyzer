"""Environment-driven settings and backend factories.

Defaults are the offline fakes, so a fresh clone runs the full pipeline
with no API keys, services, or model downloads. Real backends are opted
into per concern (``LLM_PROVIDER``, ``TRANSCRIBER``) and constructed only
when selected, so missing optional dependencies never break the default
path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from .llm import FakeLLM, LLMClient, OpenAIClient
from .transcribe import (
    FakeTranscriber,
    FasterWhisperTranscriber,
    OpenAIWhisperTranscriber,
    Transcriber,
)


class Settings(BaseSettings):
    """All runtime configuration, sourced from the environment (or ``.env``)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["fake", "openai"] = "fake"
    transcriber: Literal["fake", "openai", "local"] = "fake"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    whisper_model: str = "whisper-1"
    local_whisper_model: str = "base"
    database_path: Path = Path("artifacts/jobs.sqlite")
    artifacts_dir: Path = Path("artifacts")
    rubric_path: Path = Path("config/rubric.yaml")


def build_llm(settings: Settings) -> LLMClient:
    """Construct the configured LLM backend."""
    if settings.llm_provider == "openai":
        return OpenAIClient(
            settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
        )
    return FakeLLM()


def build_transcriber(settings: Settings) -> Transcriber:
    """Construct the configured transcription backend."""
    if settings.transcriber == "openai":
        return OpenAIWhisperTranscriber(
            settings.openai_api_key,
            model=settings.whisper_model,
            base_url=settings.openai_base_url,
        )
    if settings.transcriber == "local":
        return FasterWhisperTranscriber(settings.local_whisper_model)
    return FakeTranscriber()
