"""Deterministic LLM stand-in driven purely by text statistics.

Scores are computed from measurable properties of the answer — length,
sentence shape, concrete-detail markers, lexical overlap with the question,
discourse structure — so the same input always yields the same evaluation.
The point is not to rival a real model but to make every downstream
component (aggregation, confidence flags, report rendering, the API) fully
exercisable offline with plausible, varied numbers.
"""

from __future__ import annotations

import re

from ..models import AnswerEvaluation, DimensionScore, RoleHint
from ..rubric import Rubric, RubricDimension

# fmt: off
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "had", "has",
    "have", "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "so", "that", "the", "their", "them", "they", "this", "to", "was", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
})
# fmt: on

_DEPTH_MARKERS = (
    "because",
    "trade-off",
    "tradeoff",
    "latency",
    "throughput",
    "bottleneck",
    "root cause",
    "instead",
    "measured",
    "which meant",
    "so that",
    "p99",
    "idempotent",
)

_STRUCTURE_MARKERS = (
    "first",
    "second",
    "third",
    "then",
    "next",
    "finally",
    "after that",
    "step",
    "to start",
)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def _content_words(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    return {token for token in tokens if len(token) >= 3 and token not in _STOPWORDS}


def _digit_tokens(text: str) -> int:
    return len(re.findall(r"\b\d[\d,.]*%?\b", text))


def _clamp(value: int) -> int:
    return max(1, min(5, value))


class FakeLLM:
    """Offline twin of :class:`OpenAIClient`: same contract, deterministic output."""

    async def infer_roles(self, excerpt: str) -> RoleHint | None:
        del excerpt
        return None  # defer to the turn-taking heuristic

    async def score_answer(self, *, question: str, answer: str, rubric: Rubric) -> AnswerEvaluation:
        scores = [
            self._score_dimension(dimension, question, answer) for dimension in rubric.dimensions
        ]
        word_count = len(answer.split())
        return AnswerEvaluation(
            scores=scores,
            summary=(
                f"Deterministic offline evaluation of a {word_count}-word answer across "
                f"{len(scores)} rubric dimensions."
            ),
        )

    # ------------------------------------------------------------------ scoring internals

    def _score_dimension(
        self, dimension: RubricDimension, question: str, answer: str
    ) -> DimensionScore:
        words = len(answer.split())
        sentences = _sentences(answer)
        match dimension.key:
            case "clarity":
                score, why = self._clarity(words, sentences)
            case "depth":
                score, why = self._depth(words, answer)
            case "relevance":
                score, why = self._relevance(question, answer)
            case "structure":
                score, why = self._structure(answer, sentences)
            case _:
                score, why = self._default(words, answer)
        return DimensionScore(
            dimension=dimension.key,
            score=score,
            evidence=self._evidence(sentences),
            rationale=f"{dimension.label}: {why}",
        )

    @staticmethod
    def _clarity(words: int, sentences: list[str]) -> tuple[int, str]:
        average = words / max(1, len(sentences))
        score = 5 if average <= 16 else 4 if average <= 22 else 3 if average <= 28 else 2
        if words < 25:
            score = min(score, 3)
        return _clamp(score), (
            f"average sentence length {average:.0f} words over {len(sentences)} sentences."
        )

    @staticmethod
    def _depth(words: int, answer: str) -> tuple[int, str]:
        lowered = answer.lower()
        signals = _digit_tokens(answer) + sum(marker in lowered for marker in _DEPTH_MARKERS)
        score = 1 + min(4, signals)
        if words < 50:
            score = min(score, 2)
        return _clamp(score), (
            f"{signals} concrete-detail markers (numbers, causal language) in {words} words."
        )

    @staticmethod
    def _relevance(question: str, answer: str) -> tuple[int, str]:
        question_words = _content_words(question)
        shared = question_words & _content_words(answer)
        ratio = len(shared) / max(1, len(question_words))
        if ratio >= 0.5:
            score = 5
        elif ratio >= 0.3:
            score = 4
        elif ratio >= 0.15:
            score = 3
        else:
            score = 2 if shared else 1
        return score, f"shares {len(shared)} content words with the question ({ratio:.0%})."

    @staticmethod
    def _structure(answer: str, sentences: list[str]) -> tuple[int, str]:
        lowered = answer.lower()
        markers = sum(marker in lowered for marker in _STRUCTURE_MARKERS)
        if markers >= 3:
            score = 5
        elif markers == 2:
            score = 4
        elif markers == 1:
            score = 3
        else:
            score = 3 if len(sentences) >= 5 else 2
        return score, f"{markers} discourse markers across {len(sentences)} sentences."

    @staticmethod
    def _default(words: int, answer: str) -> tuple[int, str]:
        score = 4 if words >= 120 else 3 if words >= 60 else 2 if words >= 25 else 1
        if _digit_tokens(answer):
            score = min(5, score + 1)
        return score, f"generic length/specificity heuristic over {words} words."

    @staticmethod
    def _evidence(sentences: list[str]) -> str:
        if not sentences:
            return ""
        best = max(sentences, key=lambda s: (_digit_tokens(s) * 3 + len(s.split())))
        return best if len(best) <= 220 else best[:217] + "..."
