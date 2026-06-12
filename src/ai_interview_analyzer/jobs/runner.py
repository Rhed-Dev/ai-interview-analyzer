"""The in-process job runner.

Jobs are content-addressed: the id is a SHA-256 prefix of the submitted
bytes, so re-posting the same interview returns the existing job instead
of doing the work twice. Inputs are persisted to disk before queueing,
which is what makes crash recovery possible — on startup,
:meth:`JobRunner.resume` requeues anything that was in flight and re-runs
it from the stored input.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import time
from pathlib import Path
from typing import Literal

from ..errors import JobNotFoundError
from ..models import Transcript
from ..pipeline import AudioInput, InterviewPipeline, PipelineInput, Stage, TranscriptInput
from .state import STAGE_TO_STATUS, JobStatus
from .store import JobRecord, JobStore

logger = logging.getLogger(__name__)


def _job_id(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()[:16]


class JobRunner:
    """Single-worker asyncio queue over a persisted job store."""

    def __init__(
        self, *, store: JobStore, pipeline: InterviewPipeline, artifacts_dir: Path
    ) -> None:
        self._store = store
        self._pipeline = pipeline
        self._jobs_dir = artifacts_dir / "jobs"
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._work_loop(), name="job-runner")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    async def resume(self) -> list[str]:
        """Requeue jobs interrupted by a previous shutdown or crash."""
        job_ids = await self._store.reset_inflight()
        for job_id in job_ids:
            await self._queue.put(job_id)
        if job_ids:
            logger.info("resumed %d interrupted job(s)", len(job_ids))
        return job_ids

    # ------------------------------------------------------------------ submission

    async def submit_transcript(self, transcript: Transcript) -> tuple[JobRecord, bool]:
        payload = transcript.model_dump_json().encode()
        return await self._submit(payload, kind="transcript", filename="input.json")

    async def submit_audio(self, content: bytes, *, suffix: str) -> tuple[JobRecord, bool]:
        return await self._submit(content, kind="audio", filename=f"input{suffix}")

    async def _submit(
        self, payload: bytes, *, kind: Literal["transcript", "audio"], filename: str
    ) -> tuple[JobRecord, bool]:
        job_id = _job_id(payload)
        existing = await self._store.get(job_id)
        if existing is not None:
            return existing, False
        job_dir = self._jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / filename
        input_path.write_bytes(payload)
        record = await self._store.create(
            job_id=job_id, input_kind=kind, input_path=str(input_path)
        )
        await self._queue.put(job_id)
        return record, True

    async def rerun(self, job_id: str) -> JobRecord:
        """Explicitly re-run a finished (DONE or FAILED) job from its stored input."""
        record = await self._store.reset_for_rerun(job_id)
        await self._queue.put(job_id)
        return record

    # ------------------------------------------------------------------ execution

    async def _work_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._run_job(job_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("job %s crashed outside the pipeline", job_id)
            finally:
                self._queue.task_done()

    async def _run_job(self, job_id: str) -> None:
        record = await self._store.get(job_id)
        if record is None:
            raise JobNotFoundError(f"queued job vanished from the store: {job_id}")
        if record.status is not JobStatus.QUEUED:
            # Duplicate enqueue (e.g. resume raced a fresh submit); the store is authoritative.
            logger.info("skipping job %s in status %s", job_id, record.status.value)
            return

        timings: dict[str, float] = {}
        current_stage: Stage | None = None
        stage_started = time.monotonic()

        def finish_stage() -> None:
            nonlocal current_stage
            if current_stage is not None:
                timings[current_stage.value] = round(time.monotonic() - stage_started, 3)
                current_stage = None

        async def progress(stage: Stage) -> None:
            nonlocal current_stage, stage_started
            finish_stage()
            await self._store.set_status(job_id, STAGE_TO_STATUS[stage])
            await self._store.set_timings(job_id, timings)
            current_stage = stage
            stage_started = time.monotonic()

        try:
            source = self._load_input(record)
            result = await self._pipeline.run(source, progress)
            finish_stage()
            job_dir = self._jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            html_path = job_dir / "report.html"
            json_path = job_dir / "report.json"
            html_path.write_text(result.html, encoding="utf-8")
            json_path.write_text(result.report.model_dump_json(indent=2) + "\n", encoding="utf-8")
            await self._store.set_result(job_id, json_path=str(json_path), html_path=str(html_path))
            await self._store.set_timings(job_id, timings)
            await self._store.set_status(job_id, JobStatus.DONE)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            finish_stage()
            logger.exception("job %s failed", job_id)
            await self._store.set_timings(job_id, timings)
            await self._store.set_status(
                job_id, JobStatus.FAILED, error=f"{type(exc).__name__}: {exc}"
            )

    @staticmethod
    def _load_input(record: JobRecord) -> PipelineInput:
        path = Path(record.input_path)
        if record.input_kind == "transcript":
            return TranscriptInput(
                transcript=Transcript.model_validate_json(path.read_text(encoding="utf-8"))
            )
        return AudioInput(path=path)
