"""Weighted aggregation, confidence flags, and report assembly.

The math is deliberately boring: normalized rubric weights, a weighted
mean per answer, a plain mean across answered questions. What earns its
keep is the strictness around it — every evaluation must cover the rubric
exactly, and anything that should lower a reader's trust in the numbers
(short answers, unanswered questions, any dimension at 1-2) becomes an
explicit red flag instead of a silently blended-away data point.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from ..errors import ScoringError
from ..models import (
    AnswerEvaluation,
    InterviewReport,
    QAPair,
    QuestionResult,
    RedFlag,
    RoleAssignment,
    RubricDimensionSummary,
    RubricSummary,
    SpeakerTurn,
    Transcript,
    TurnSummary,
)
from ..rubric import Rubric

SHORT_ANSWER_WORDS = 50


def validate_coverage(evaluation: AnswerEvaluation, rubric: Rubric) -> None:
    """Every rubric dimension must be scored exactly once."""
    scored = [score.dimension for score in evaluation.scores]
    if len(scored) != len(set(scored)):
        raise ScoringError("evaluation scores a dimension more than once")
    missing = rubric.keys - set(scored)
    extra = set(scored) - rubric.keys
    if missing or extra:
        raise ScoringError(
            f"evaluation does not match rubric (missing={sorted(missing)}, extra={sorted(extra)})"
        )


def weighted_score(evaluation: AnswerEvaluation, rubric: Rubric) -> float:
    """Weighted mean of dimension scores using normalized rubric weights."""
    validate_coverage(evaluation, rubric)
    weights = rubric.normalized_weights()
    value = sum(weights[score.dimension] * score.score for score in evaluation.scores)
    return round(value, 2)


def confidence_for(qa: QAPair) -> Literal["high", "low", "none"]:
    """How much to trust the score for this answer."""
    if not qa.answered:
        return "none"
    if qa.answer_word_count < SHORT_ANSWER_WORDS:
        return "low"
    return "high"


def overall_score(results: Sequence[QuestionResult]) -> float | None:
    """Mean weighted score across answered questions, or ``None`` if nothing scored."""
    scored = [result.weighted_score for result in results if result.weighted_score is not None]
    if not scored:
        return None
    return round(sum(scored) / len(scored), 2)


def candidate_talk_ratio(turns: Sequence[SpeakerTurn], roles: RoleAssignment) -> float:
    """Share of total speech time owned by the candidate."""
    total = sum(turn.end - turn.start for turn in turns)
    if total <= 0:
        return 0.0
    candidate = sum(
        turn.end - turn.start for turn in turns if roles.role_of(turn.speaker) == "candidate"
    )
    return round(candidate / total, 3)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def collect_red_flags(results: Sequence[QuestionResult], rubric: Rubric) -> list[RedFlag]:
    """Everything a reviewer should check before trusting the overall number."""
    labels = {dimension.key: dimension.label for dimension in rubric.dimensions}
    flags: list[RedFlag] = []
    for result in results:
        if not result.qa.answered:
            flags.append(
                RedFlag(
                    kind="unanswered_question",
                    question_index=result.qa.index,
                    detail=(
                        f"No candidate answer captured for: {_truncate(result.qa.question, 120)}"
                    ),
                )
            )
            continue
        if result.confidence == "low":
            flags.append(
                RedFlag(
                    kind="short_answer",
                    question_index=result.qa.index,
                    detail=(
                        f"Answer is only {result.qa.answer_word_count} words; "
                        "scores carry low confidence."
                    ),
                )
            )
        if result.evaluation is None:
            continue
        for score in result.evaluation.scores:
            if score.score <= 2:
                flags.append(
                    RedFlag(
                        kind="low_dimension_score",
                        question_index=result.qa.index,
                        detail=(
                            f"{labels.get(score.dimension, score.dimension)} scored "
                            f"{score.score}/5 — {_truncate(score.rationale, 140)}"
                        ),
                    )
                )
    return flags


def build_report(
    *,
    rubric: Rubric,
    transcript: Transcript,
    turns: Sequence[SpeakerTurn],
    roles: RoleAssignment,
    results: Sequence[QuestionResult],
) -> InterviewReport:
    """Assemble the final report model from all pipeline outputs."""
    weights = rubric.normalized_weights()
    rubric_summary = RubricSummary(
        name=rubric.name,
        dimensions=[
            RubricDimensionSummary(
                key=dimension.key,
                label=dimension.label,
                weight=round(weights[dimension.key], 4),
            )
            for dimension in rubric.dimensions
        ],
    )
    turn_summaries = [
        TurnSummary(
            speaker=turn.speaker,
            role=roles.role_of(turn.speaker),
            start=turn.start,
            end=turn.end,
            words=turn.word_count,
        )
        for turn in turns
    ]
    return InterviewReport(
        rubric=rubric_summary,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        language=transcript.language,
        duration=transcript.duration,
        roles=roles,
        overall_score=overall_score(results),
        total_questions=len(results),
        answered_questions=sum(result.qa.answered for result in results),
        candidate_talk_ratio=candidate_talk_ratio(turns, roles),
        questions=list(results),
        turns=turn_summaries,
        red_flags=collect_red_flags(results, rubric),
    )
