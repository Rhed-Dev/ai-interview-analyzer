"""The deterministic fakes must actually be deterministic — tests depend on it."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_interview_analyzer.errors import TranscriberError
from ai_interview_analyzer.llm import FakeLLM
from ai_interview_analyzer.transcribe import FakeTranscriber

from .conftest import make_rubric


async def test_fake_transcriber_same_bytes_same_transcript(tmp_path: Path) -> None:
    audio = tmp_path / "interview.wav"
    audio.write_bytes(b"identical-fake-audio")
    first = await FakeTranscriber().transcribe(audio)
    second = await FakeTranscriber().transcribe(audio)
    assert first == second
    assert first.segments and first.duration > 0


async def test_fake_transcriber_different_bytes_different_transcript(tmp_path: Path) -> None:
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    a.write_bytes(b"recording one")
    b.write_bytes(b"recording two")
    assert await FakeTranscriber().transcribe(a) != await FakeTranscriber().transcribe(b)


async def test_fake_transcriber_rejects_empty_and_missing_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(TranscriberError, match="empty"):
        await FakeTranscriber().transcribe(empty)
    with pytest.raises(TranscriberError, match="cannot read"):
        await FakeTranscriber().transcribe(tmp_path / "missing.wav")


async def test_fake_llm_is_deterministic_and_covers_the_rubric() -> None:
    rubric = make_rubric({"clarity": 1.0, "depth": 2.0, "relevance": 1.0, "structure": 1.0})
    question = "How did you scale the ingestion pipeline?"
    answer = (
        "First we profiled the consumers and measured a p99 of 800 milliseconds. "
        "Then we batched writes, which meant throughput rose 4x. "
        "Finally we added backpressure so the pipeline degraded gracefully."
    )
    first = await FakeLLM().score_answer(question=question, answer=answer, rubric=rubric)
    second = await FakeLLM().score_answer(question=question, answer=answer, rubric=rubric)
    assert first == second
    assert {score.dimension for score in first.scores} == rubric.keys
    assert all(1 <= score.score <= 5 for score in first.scores)
    assert all(score.evidence for score in first.scores)


async def test_fake_llm_rewards_structure_and_specificity() -> None:
    rubric = make_rubric({"depth": 1.0, "structure": 1.0})
    question = "How did you reduce deployment time?"
    strong = (
        "First we measured the pipeline and found the bottleneck in image builds, "
        "which took 14 minutes at p99. Then we added layer caching, and finally "
        "we parallelized the test stages, so that deploys dropped to 4 minutes."
    )
    weak = "We made it faster."
    strong_eval = await FakeLLM().score_answer(question=question, answer=strong, rubric=rubric)
    weak_eval = await FakeLLM().score_answer(question=question, answer=weak, rubric=rubric)
    strong_total = sum(score.score for score in strong_eval.scores)
    weak_total = sum(score.score for score in weak_eval.scores)
    assert strong_total > weak_total
