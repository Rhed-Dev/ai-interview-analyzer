"""The LLM seam: rubric scoring and role refinement.

Both capabilities return strict pydantic models, never free text. The
deterministic :class:`~ai_interview_analyzer.llm.fake.FakeLLM` and the real
:class:`~ai_interview_analyzer.llm.openai_client.OpenAIClient` satisfy the
same contract, so the pipeline, the tests, and the offline demo are
identical code paths.
"""

from __future__ import annotations

from typing import Protocol

from ..models import AnswerEvaluation, RoleHint
from ..rubric import Rubric


class LLMClient(Protocol):
    """Interface implemented by every LLM backend."""

    async def score_answer(self, *, question: str, answer: str, rubric: Rubric) -> AnswerEvaluation:
        """Score one answer against every rubric dimension."""
        ...

    async def infer_roles(self, excerpt: str) -> RoleHint | None:
        """Optionally identify the interviewer from a transcript excerpt.

        Returning ``None`` defers to the turn-taking heuristic.
        """
        ...
