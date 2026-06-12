"""End-to-end pipeline run plus report rendering smoke tests."""

from __future__ import annotations

from ai_interview_analyzer.diarize import TurnTakingDiarizer
from ai_interview_analyzer.llm import FakeLLM
from ai_interview_analyzer.models import Transcript
from ai_interview_analyzer.pipeline import InterviewPipeline, TranscriptInput
from ai_interview_analyzer.report import ReportRenderer
from ai_interview_analyzer.rubric import Rubric

from .conftest import make_interview_transcript, make_transcript


def build_pipeline(rubric: Rubric) -> InterviewPipeline:
    from ai_interview_analyzer.transcribe import FakeTranscriber

    return InterviewPipeline(
        transcriber=FakeTranscriber(),
        diarizer=TurnTakingDiarizer(),
        llm=FakeLLM(),
        rubric=rubric,
        renderer=ReportRenderer(),
    )


async def test_pipeline_end_to_end_on_synthetic_interview(default_rubric: Rubric) -> None:
    pipeline = build_pipeline(default_rubric)
    result = await pipeline.run(TranscriptInput(transcript=make_interview_transcript()))
    report = result.report

    assert report.total_questions == 2
    assert report.answered_questions == 2
    assert report.overall_score is not None and 1.0 <= report.overall_score <= 5.0
    assert report.roles.interviewer != report.roles.candidate
    assert 0.0 < report.candidate_talk_ratio < 1.0
    assert len(report.turns) == 4

    html = result.html
    assert "<h1>Interview Report</h1>" in html
    assert "Can you walk me through your most recent project?" in html
    assert 'class="timeline"' in html
    assert default_rubric.name in html


async def test_pipeline_on_bundled_fixture_matches_demo_expectations(
    fixture_transcript: Transcript, default_rubric: Rubric
) -> None:
    pipeline = build_pipeline(default_rubric)
    result = await pipeline.run(TranscriptInput(transcript=fixture_transcript))
    report = result.report

    # The bundled fixture is a real two-person interview: every question the
    # interviewer asks should be paired, answered, and scored.
    assert report.total_questions >= 8
    assert report.answered_questions == report.total_questions
    assert report.overall_score is not None
    assert report.roles.interviewer == "SPEAKER_00"
    assert 0.5 < report.candidate_talk_ratio < 0.95


async def test_unanswered_question_renders_without_a_score(default_rubric: Rubric) -> None:
    transcript = make_transcript(
        [
            (0.0, 2.0, "What is your greatest achievement?"),
            (3.0, 6.0, "Shipping our zero-downtime migration."),
            (7.0, 9.0, "And your biggest regret?"),
        ]
    )
    pipeline = build_pipeline(default_rubric)
    result = await pipeline.run(TranscriptInput(transcript=transcript))

    assert result.report.total_questions == 2
    assert result.report.answered_questions == 1
    assert "No answer captured for this question." in result.html
    assert "unanswered question" in result.html  # red flag entry


async def test_html_output_escapes_transcript_content(default_rubric: Rubric) -> None:
    transcript = make_transcript(
        [
            (0.0, 2.0, "Tell me about <script>alert('xss')</script> handling?"),
            (3.0, 9.0, "I sanitize all <b>user</b> input at the boundary, always."),
        ]
    )
    pipeline = build_pipeline(default_rubric)
    result = await pipeline.run(TranscriptInput(transcript=transcript))

    assert "<script>alert" not in result.html
    assert "&lt;script&gt;" in result.html


async def test_report_json_round_trips_through_the_strict_models(
    default_rubric: Rubric,
) -> None:
    from ai_interview_analyzer.models import InterviewReport

    pipeline = build_pipeline(default_rubric)
    result = await pipeline.run(TranscriptInput(transcript=make_interview_transcript()))
    payload = result.report.model_dump_json()
    assert InterviewReport.model_validate_json(payload) == result.report
