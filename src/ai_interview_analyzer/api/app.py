"""FastAPI application factory.

Everything stateful (store, runner, pipeline) is created inside the
lifespan so tests can build isolated apps with their own settings, and so
interrupted jobs are resumed exactly once per process start.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .. import __version__
from ..config import Settings, build_llm, build_transcriber
from ..diarize import TurnTakingDiarizer
from ..jobs import JobRunner, JobStore
from ..pipeline import InterviewPipeline
from ..report import ReportRenderer
from ..rubric import load_rubric
from .routes import router


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application; pass explicit settings in tests."""
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pipeline = InterviewPipeline(
            transcriber=build_transcriber(config),
            diarizer=TurnTakingDiarizer(),
            llm=build_llm(config),
            rubric=load_rubric(config.rubric_path),
            renderer=ReportRenderer(),
        )
        store = JobStore(config.database_path)
        runner = JobRunner(store=store, pipeline=pipeline, artifacts_dir=config.artifacts_dir)
        app.state.store = store
        app.state.runner = runner
        await runner.start()
        await runner.resume()
        try:
            yield
        finally:
            await runner.stop()

    app = FastAPI(
        title="AI Interview Analyzer",
        version=__version__,
        description=(
            "Turn raw interview recordings into diarized transcripts, rubric-scored "
            "answers, and a hiring report."
        ),
        lifespan=lifespan,
    )
    app.include_router(router)
    return app
