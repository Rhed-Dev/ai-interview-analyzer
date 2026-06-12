"""Drive per-answer LLM scoring with bounded concurrency."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from ..llm.base import LLMClient
from ..models import QAPair, QuestionResult
from ..rubric import Rubric
from .aggregate import confidence_for, validate_coverage, weighted_score


async def score_answers(
    pairs: Sequence[QAPair],
    rubric: Rubric,
    llm: LLMClient,
    *,
    concurrency: int = 4,
) -> list[QuestionResult]:
    """Score every answered pair; unanswered pairs pass through unscored."""
    semaphore = asyncio.Semaphore(concurrency)

    async def score_one(pair: QAPair) -> QuestionResult:
        if not pair.answered:
            return QuestionResult(qa=pair, evaluation=None, weighted_score=None, confidence="none")
        async with semaphore:
            evaluation = await llm.score_answer(
                question=pair.question, answer=pair.answer_text, rubric=rubric
            )
        validate_coverage(evaluation, rubric)
        return QuestionResult(
            qa=pair,
            evaluation=evaluation,
            weighted_score=weighted_score(evaluation, rubric),
            confidence=confidence_for(pair),
        )

    return list(await asyncio.gather(*(score_one(pair) for pair in pairs)))
