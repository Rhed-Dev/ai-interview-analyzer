"""Rubric scoring: per-answer evaluation and report aggregation."""

from .aggregate import (
    SHORT_ANSWER_WORDS,
    build_report,
    candidate_talk_ratio,
    collect_red_flags,
    confidence_for,
    overall_score,
    validate_coverage,
    weighted_score,
)
from .engine import score_answers

__all__ = [
    "SHORT_ANSWER_WORDS",
    "build_report",
    "candidate_talk_ratio",
    "collect_red_flags",
    "confidence_for",
    "overall_score",
    "score_answers",
    "validate_coverage",
    "weighted_score",
]
