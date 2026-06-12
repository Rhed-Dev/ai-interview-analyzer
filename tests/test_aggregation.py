"""Weighted aggregation math, confidence flags, and red-flag collection."""

from __future__ import annotations

import pytest

from ai_interview_analyzer.errors import ScoringError
from ai_interview_analyzer.models import (
    AnswerEvaluation,
    DimensionScore,
    QAPair,
    QuestionResult,
)
from ai_interview_analyzer.scoring.aggregate import (
    candidate_talk_ratio,
    collect_red_flags,
    confidence_for,
    overall_score,
    validate_coverage,
    weighted_score,
)

from .conftest import ROLES, make_rubric, make_turn


def evaluation(**scores: int) -> AnswerEvaluation:
    return AnswerEvaluation(
        scores=[
            DimensionScore(dimension=key, score=value, evidence="quote", rationale="why")
            for key, value in scores.items()
        ],
        summary="test evaluation",
    )


def qa(index: int = 0, answer: str = "word " * 60) -> QAPair:
    return QAPair(
        index=index,
        question="What did you build?",
        question_start=0.0,
        question_end=2.0,
        answer_text=answer.strip(),
        answer_start=3.0 if answer.strip() else None,
        answer_end=9.0 if answer.strip() else None,
    )


# --------------------------------------------------------------------- weighted mean


def test_weighted_score_uses_normalized_weights() -> None:
    rubric = make_rubric({"clarity": 2.0, "depth": 1.0, "relevance": 1.0})
    value = weighted_score(evaluation(clarity=4, depth=2, relevance=5), rubric)
    # 0.5*4 + 0.25*2 + 0.25*5 = 3.75
    assert value == 3.75


def test_equal_weights_reduce_to_plain_mean() -> None:
    rubric = make_rubric({"clarity": 3.0, "depth": 3.0})
    assert weighted_score(evaluation(clarity=2, depth=4), rubric) == 3.0


def test_missing_dimension_rejected() -> None:
    rubric = make_rubric({"clarity": 1.0, "depth": 1.0})
    with pytest.raises(ScoringError, match="missing=\\['depth'\\]"):
        validate_coverage(evaluation(clarity=4), rubric)


def test_extra_dimension_rejected() -> None:
    rubric = make_rubric({"clarity": 1.0})
    with pytest.raises(ScoringError, match="extra=\\['vibes'\\]"):
        validate_coverage(evaluation(clarity=4, vibes=5), rubric)


def test_duplicate_dimension_rejected() -> None:
    rubric = make_rubric({"clarity": 1.0})
    duplicated = AnswerEvaluation(
        scores=[
            DimensionScore(dimension="clarity", score=4, evidence="q", rationale="r"),
            DimensionScore(dimension="clarity", score=2, evidence="q", rationale="r"),
        ],
        summary="bad",
    )
    with pytest.raises(ScoringError, match="more than once"):
        validate_coverage(duplicated, rubric)


# --------------------------------------------------------------------- confidence


def test_confidence_levels() -> None:
    assert confidence_for(qa(answer="")) == "none"
    assert confidence_for(qa(answer="short answer of nine words right about here yes")) == "low"
    assert confidence_for(qa(answer="word " * 50)) == "high"


# --------------------------------------------------------------------- overall


def test_overall_score_is_mean_of_scored_questions() -> None:
    results = [
        QuestionResult(qa=qa(0), evaluation=None, weighted_score=4.0, confidence="high"),
        QuestionResult(qa=qa(1), evaluation=None, weighted_score=3.0, confidence="high"),
        QuestionResult(
            qa=qa(2, answer=""), evaluation=None, weighted_score=None, confidence="none"
        ),
    ]
    assert overall_score(results) == 3.5


def test_overall_score_none_when_nothing_scored() -> None:
    results = [
        QuestionResult(qa=qa(0, answer=""), evaluation=None, weighted_score=None, confidence="none")
    ]
    assert overall_score(results) is None
    assert overall_score([]) is None


# --------------------------------------------------------------------- talk ratio


def test_candidate_talk_ratio() -> None:
    turns = [
        make_turn("INT", 0, 10, "question"),
        make_turn("CAND", 10, 40, "answer"),
    ]
    assert candidate_talk_ratio(turns, ROLES) == 0.75


def test_talk_ratio_zero_for_empty_turns() -> None:
    assert candidate_talk_ratio([], ROLES) == 0.0


# --------------------------------------------------------------------- red flags


def test_red_flags_cover_unanswered_short_and_low_scores() -> None:
    rubric = make_rubric({"clarity": 1.0, "depth": 1.0})
    results = [
        QuestionResult(
            qa=qa(0, answer=""), evaluation=None, weighted_score=None, confidence="none"
        ),
        QuestionResult(
            qa=qa(1, answer="tiny answer"),
            evaluation=evaluation(clarity=3, depth=2),
            weighted_score=2.5,
            confidence="low",
        ),
        QuestionResult(
            qa=qa(2),
            evaluation=evaluation(clarity=5, depth=4),
            weighted_score=4.5,
            confidence="high",
        ),
    ]
    flags = collect_red_flags(results, rubric)
    kinds = [(flag.kind, flag.question_index) for flag in flags]
    assert ("unanswered_question", 0) in kinds
    assert ("short_answer", 1) in kinds
    assert ("low_dimension_score", 1) in kinds
    # the strong answer contributes no flags
    assert not [flag for flag in flags if flag.question_index == 2]
    low = next(flag for flag in flags if flag.kind == "low_dimension_score")
    assert "Depth scored 2/5" in low.detail
