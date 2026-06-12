"""The end-to-end analysis pipeline.

transcribe -> diarize -> infer roles -> pair Q&A -> score -> render

The pipeline owns no I/O policy: it receives already-built backends
(transcriber, diarizer, LLM, renderer) and reports stage changes through an
optional async callback, which is how the job runner persists live status
without the pipeline knowing jobs exist.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .diarize.base import Diarizer
from .llm.base import LLMClient
from .models import InterviewReport, StrictModel, Transcript
from .qa import pair_questions
from .report.render import ReportRenderer
from .roles import infer_roles
from .rubric import Rubric
from .scoring import build_report, score_answers
from .transcribe.base import Transcriber


class Stage(StrEnum):
    """Pipeline stages, in execution order."""

    TRANSCRIBING = "transcribing"
    DIARIZING = "diarizing"
    SCORING = "scoring"
    RENDERING = "rendering"


@dataclass(frozen=True)
class TranscriptInput:
    """A transcript submitted directly (skips transcription entirely)."""

    transcript: Transcript


@dataclass(frozen=True)
class AudioInput:
    """An audio file that must be transcribed first."""

    path: Path


PipelineInput = TranscriptInput | AudioInput
ProgressHook = Callable[[Stage], Awaitable[None]]


class PipelineResult(StrictModel):
    """Structured report plus its rendered HTML."""

    report: InterviewReport
    html: str


class InterviewPipeline:
    """Runs one interview end to end with injected backends."""

    def __init__(
        self,
        *,
        transcriber: Transcriber,
        diarizer: Diarizer,
        llm: LLMClient,
        rubric: Rubric,
        renderer: ReportRenderer,
    ) -> None:
        self._transcriber = transcriber
        self._diarizer = diarizer
        self._llm = llm
        self._rubric = rubric
        self._renderer = renderer

    async def run(
        self, source: PipelineInput, progress: ProgressHook | None = None
    ) -> PipelineResult:
        async def advance(stage: Stage) -> None:
            if progress is not None:
                await progress(stage)

        await advance(Stage.TRANSCRIBING)
        if isinstance(source, TranscriptInput):
            transcript = source.transcript
            audio_path: Path | None = None
        else:
            transcript = await self._transcriber.transcribe(source.path)
            audio_path = source.path

        await advance(Stage.DIARIZING)
        diarization = await asyncio.to_thread(self._diarizer.diarize, transcript, audio_path)
        roles = await infer_roles(diarization.turns, self._llm)
        pairs = pair_questions(diarization.turns, roles)

        await advance(Stage.SCORING)
        results = await score_answers(pairs, self._rubric, self._llm)

        await advance(Stage.RENDERING)
        report = build_report(
            rubric=self._rubric,
            transcript=transcript,
            turns=diarization.turns,
            roles=roles,
            results=results,
        )
        return PipelineResult(report=report, html=self._renderer.render(report))
