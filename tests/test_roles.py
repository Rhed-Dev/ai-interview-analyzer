"""Interviewer/candidate role inference, with and without an LLM hint."""

from __future__ import annotations

import pytest

from ai_interview_analyzer.errors import LLMError, PipelineError
from ai_interview_analyzer.llm import FakeLLM
from ai_interview_analyzer.models import AnswerEvaluation, RoleHint, SpeakerTurn
from ai_interview_analyzer.roles import infer_roles
from ai_interview_analyzer.rubric import Rubric

from .conftest import make_turn


def interview_turns() -> list[SpeakerTurn]:
    return [
        make_turn("SPEAKER_00", 0, 3, "Welcome. Can you introduce yourself?"),
        make_turn("SPEAKER_01", 4, 20, "I am a backend engineer with six years of experience."),
        make_turn("SPEAKER_00", 21, 24, "What drew you to this role?"),
        make_turn("SPEAKER_01", 25, 50, "The scale of the data platform, mostly."),
    ]


class HintingLLM:
    """LLM stub returning a fixed role hint."""

    def __init__(self, hint: RoleHint | None, *, error: bool = False) -> None:
        self._hint = hint
        self._error = error

    async def infer_roles(self, excerpt: str) -> RoleHint | None:
        if self._error:
            raise LLMError("provider down")
        return self._hint

    async def score_answer(
        self, *, question: str, answer: str, rubric: Rubric
    ) -> AnswerEvaluation:
        raise AssertionError("not used in role tests")


async def test_question_density_picks_the_interviewer() -> None:
    roles = await infer_roles(interview_turns())
    assert roles.interviewer == "SPEAKER_00"
    assert roles.candidate == "SPEAKER_01"
    assert roles.method == "heuristic"
    assert roles.confidence > 0.55


async def test_tie_falls_back_to_first_speaker() -> None:
    turns = [
        make_turn("SPEAKER_00", 0, 3, "Good morning."),
        make_turn("SPEAKER_01", 4, 7, "Good morning to you."),
    ]
    roles = await infer_roles(turns)
    assert roles.interviewer == "SPEAKER_00"
    assert roles.confidence == 0.55


async def test_fake_llm_defers_to_heuristic() -> None:
    roles = await infer_roles(interview_turns(), FakeLLM())
    assert roles.method == "heuristic"


async def test_confident_llm_hint_overrides_heuristic() -> None:
    llm = HintingLLM(RoleHint(interviewer="SPEAKER_01", confidence=0.99))
    roles = await infer_roles(interview_turns(), llm)
    assert roles.method == "llm"
    assert roles.interviewer == "SPEAKER_01"
    assert roles.candidate == "SPEAKER_00"


async def test_low_confidence_llm_hint_is_ignored() -> None:
    llm = HintingLLM(RoleHint(interviewer="SPEAKER_01", confidence=0.1))
    roles = await infer_roles(interview_turns(), llm)
    assert roles.method == "heuristic"
    assert roles.interviewer == "SPEAKER_00"


async def test_hint_naming_unknown_speaker_is_ignored() -> None:
    llm = HintingLLM(RoleHint(interviewer="SPEAKER_07", confidence=0.99))
    roles = await infer_roles(interview_turns(), llm)
    assert roles.method == "heuristic"


async def test_llm_failure_falls_back_to_heuristic() -> None:
    llm = HintingLLM(None, error=True)
    roles = await infer_roles(interview_turns(), llm)
    assert roles.method == "heuristic"
    assert roles.interviewer == "SPEAKER_00"


async def test_single_speaker_is_a_pipeline_error() -> None:
    turns = [make_turn("SPEAKER_00", 0, 3, "Hello? Hello? Is this thing on?")]
    with pytest.raises(PipelineError, match="two speakers"):
        await infer_roles(turns)


async def test_three_speakers_keeps_the_two_with_most_airtime() -> None:
    turns = [
        make_turn("SPEAKER_00", 0, 10, "Can you walk me through your resume?"),
        make_turn("SPEAKER_01", 11, 60, "Of course, I started in data engineering."),
        make_turn("SPEAKER_02", 61, 62, "Sorry, wrong room!"),
        make_turn("SPEAKER_00", 63, 70, "No problem. Where were we?"),
        make_turn("SPEAKER_01", 71, 120, "Right, after that I moved into platform work."),
    ]
    roles = await infer_roles(turns)
    assert {roles.interviewer, roles.candidate} == {"SPEAKER_00", "SPEAKER_01"}
    assert roles.interviewer == "SPEAKER_00"
