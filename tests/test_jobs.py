"""Job state machine, SQLite persistence, and the asyncio runner."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ai_interview_analyzer.diarize import TurnTakingDiarizer
from ai_interview_analyzer.errors import InvalidTransitionError, LLMError
from ai_interview_analyzer.jobs import JobRunner, JobStatus, JobStore, validate_transition
from ai_interview_analyzer.llm import FakeLLM
from ai_interview_analyzer.models import AnswerEvaluation, RoleHint
from ai_interview_analyzer.pipeline import InterviewPipeline
from ai_interview_analyzer.report import ReportRenderer
from ai_interview_analyzer.rubric import Rubric
from ai_interview_analyzer.transcribe import FakeTranscriber

from .conftest import make_interview_transcript, make_rubric

# ---------------------------------------------------------------- state machine

HAPPY_PATH = [
    (JobStatus.QUEUED, JobStatus.TRANSCRIBING),
    (JobStatus.TRANSCRIBING, JobStatus.DIARIZING),
    (JobStatus.DIARIZING, JobStatus.SCORING),
    (JobStatus.SCORING, JobStatus.RENDERING),
    (JobStatus.RENDERING, JobStatus.DONE),
]


@pytest.mark.parametrize(("current", "new"), HAPPY_PATH)
def test_happy_path_transitions_are_legal(current: JobStatus, new: JobStatus) -> None:
    validate_transition(current, new)  # must not raise


@pytest.mark.parametrize(
    "current",
    [
        JobStatus.QUEUED,
        JobStatus.TRANSCRIBING,
        JobStatus.DIARIZING,
        JobStatus.SCORING,
        JobStatus.RENDERING,
    ],
)
def test_any_active_state_may_fail(current: JobStatus) -> None:
    validate_transition(current, JobStatus.FAILED)


@pytest.mark.parametrize("terminal", [JobStatus.DONE, JobStatus.FAILED])
def test_terminal_states_may_be_requeued_for_rerun(terminal: JobStatus) -> None:
    validate_transition(terminal, JobStatus.QUEUED)


@pytest.mark.parametrize(
    ("current", "new"),
    [
        (JobStatus.QUEUED, JobStatus.DONE),
        (JobStatus.QUEUED, JobStatus.SCORING),
        (JobStatus.TRANSCRIBING, JobStatus.RENDERING),
        (JobStatus.DONE, JobStatus.TRANSCRIBING),
        (JobStatus.FAILED, JobStatus.DONE),
        (JobStatus.DONE, JobStatus.FAILED),
    ],
)
def test_illegal_transitions_raise(current: JobStatus, new: JobStatus) -> None:
    with pytest.raises(InvalidTransitionError):
        validate_transition(current, new)


# ---------------------------------------------------------------- store


async def test_store_persists_and_validates_transitions(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    await store.create(job_id="abc", input_kind="transcript", input_path="x.json")

    record = await store.get("abc")
    assert record is not None and record.status is JobStatus.QUEUED

    await store.set_status("abc", JobStatus.TRANSCRIBING)
    with pytest.raises(InvalidTransitionError):
        await store.set_status("abc", JobStatus.RENDERING)

    # the illegal write was rejected before persisting
    record = await store.get("abc")
    assert record is not None and record.status is JobStatus.TRANSCRIBING


async def test_store_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path)
    await store.create(job_id="abc", input_kind="audio", input_path="a.wav")
    await store.set_status("abc", JobStatus.TRANSCRIBING)
    await store.set_timings("abc", {"transcribing": 1.25})

    reopened = JobStore(path)
    record = await reopened.get("abc")
    assert record is not None
    assert record.status is JobStatus.TRANSCRIBING
    assert record.stage_timings == {"transcribing": 1.25}


async def test_reset_inflight_requeues_only_active_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    await store.create(job_id="active", input_kind="transcript", input_path="a.json")
    await store.set_status("active", JobStatus.TRANSCRIBING)
    await store.set_status("active", JobStatus.DIARIZING)
    await store.create(job_id="finished", input_kind="transcript", input_path="b.json")
    for status in (
        JobStatus.TRANSCRIBING,
        JobStatus.DIARIZING,
        JobStatus.SCORING,
        JobStatus.RENDERING,
        JobStatus.DONE,
    ):
        await store.set_status("finished", status)

    requeued = await store.reset_inflight()
    assert requeued == ["active"]
    active = await store.get("active")
    finished = await store.get("finished")
    assert active is not None and active.status is JobStatus.QUEUED
    assert finished is not None and finished.status is JobStatus.DONE


# ---------------------------------------------------------------- runner


class ExplodingLLM:
    """LLM stub whose scoring always fails, to drive jobs into FAILED."""

    async def infer_roles(self, excerpt: str) -> RoleHint | None:
        return None

    async def score_answer(
        self, *, question: str, answer: str, rubric: Rubric
    ) -> AnswerEvaluation:
        raise LLMError("synthetic provider outage")


def build_pipeline(llm: FakeLLM | ExplodingLLM | None = None) -> InterviewPipeline:
    return InterviewPipeline(
        transcriber=FakeTranscriber(),
        diarizer=TurnTakingDiarizer(),
        llm=llm or FakeLLM(),
        rubric=make_rubric({"clarity": 1.0, "depth": 1.0}),
        renderer=ReportRenderer(),
    )


async def wait_for(store: JobStore, job_id: str, status: JobStatus, timeout: float = 10.0) -> None:
    async with asyncio.timeout(timeout):
        while True:
            record = await store.get(job_id)
            if record is not None and record.status is status:
                return
            await asyncio.sleep(0.01)


async def test_runner_completes_a_transcript_job(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    runner = JobRunner(store=store, pipeline=build_pipeline(), artifacts_dir=tmp_path)
    await runner.start()
    try:
        record, created = await runner.submit_transcript(make_interview_transcript())
        assert created
        await wait_for(store, record.id, JobStatus.DONE)

        done = await store.get(record.id)
        assert done is not None
        assert done.report_html_path and Path(done.report_html_path).exists()
        assert done.report_json_path and Path(done.report_json_path).exists()
        assert set(done.stage_timings) == {"transcribing", "diarizing", "scoring", "rendering"}
        assert "<h1>Interview Report</h1>" in Path(done.report_html_path).read_text("utf-8")
    finally:
        await runner.stop()


async def test_resubmitting_the_same_transcript_is_idempotent(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    runner = JobRunner(store=store, pipeline=build_pipeline(), artifacts_dir=tmp_path)
    await runner.start()
    try:
        first, created_first = await runner.submit_transcript(make_interview_transcript())
        await wait_for(store, first.id, JobStatus.DONE)
        second, created_second = await runner.submit_transcript(make_interview_transcript())
        assert created_first and not created_second
        assert second.id == first.id
        assert second.status is JobStatus.DONE  # no second run was queued
    finally:
        await runner.stop()


async def test_pipeline_failure_lands_in_failed_with_error(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    runner = JobRunner(
        store=store, pipeline=build_pipeline(ExplodingLLM()), artifacts_dir=tmp_path
    )
    await runner.start()
    try:
        record, _ = await runner.submit_transcript(make_interview_transcript())
        await wait_for(store, record.id, JobStatus.FAILED)
        failed = await store.get(record.id)
        assert failed is not None
        assert failed.error is not None and "synthetic provider outage" in failed.error
        # stages completed before the failure still have timings
        assert "diarizing" in failed.stage_timings
    finally:
        await runner.stop()


async def test_rerun_resets_a_failed_job_and_succeeds(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    failing = JobRunner(
        store=store, pipeline=build_pipeline(ExplodingLLM()), artifacts_dir=tmp_path
    )
    await failing.start()
    try:
        record, _ = await failing.submit_transcript(make_interview_transcript())
        await wait_for(store, record.id, JobStatus.FAILED)
    finally:
        await failing.stop()

    healthy = JobRunner(store=store, pipeline=build_pipeline(), artifacts_dir=tmp_path)
    await healthy.start()
    try:
        rerun = await healthy.rerun(record.id)
        assert rerun.status is JobStatus.QUEUED and rerun.error is None
        await wait_for(store, record.id, JobStatus.DONE)
    finally:
        await healthy.stop()


async def test_resume_requeues_and_finishes_interrupted_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    # Simulate a crash: persist the input file and a job stuck mid-pipeline.
    input_path = tmp_path / "input.json"
    input_path.write_text(make_interview_transcript().model_dump_json(), encoding="utf-8")
    await store.create(job_id="stuck", input_kind="transcript", input_path=str(input_path))
    await store.set_status("stuck", JobStatus.TRANSCRIBING)
    await store.set_status("stuck", JobStatus.DIARIZING)

    runner = JobRunner(store=store, pipeline=build_pipeline(), artifacts_dir=tmp_path)
    await runner.start()
    try:
        resumed = await runner.resume()
        assert resumed == ["stuck"]
        await wait_for(store, "stuck", JobStatus.DONE)
    finally:
        await runner.stop()
