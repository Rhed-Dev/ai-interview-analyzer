"""OpenAI-compatible chat client with strict JSON-schema outputs.

Scoring never accepts free text: the response format is the JSON schema of
:class:`AnswerEvaluation` (``extra="forbid"`` becomes ``additionalProperties:
false``), so a malformed model response fails fast instead of leaking junk
into reports.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import ValidationError

from ..errors import LLMError
from ..models import AnswerEvaluation, RoleHint
from ..rubric import Rubric

_SCORING_SYSTEM_PROMPT = (
    "You are a rigorous interview assessor. Score the candidate answer against every rubric "
    "dimension using the 1-5 anchors. Quote evidence verbatim from the answer. Use the "
    "dimension keys exactly as given."
)

_ROLES_SYSTEM_PROMPT = (
    "You are labeling a diarized interview transcript. Decide which speaker label is the "
    "interviewer (the person asking most of the questions)."
)


class OpenAIClient:
    """LLM scorer and role refiner backed by an OpenAI-compatible API."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise LLMError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def score_answer(self, *, question: str, answer: str, rubric: Rubric) -> AnswerEvaluation:
        user_prompt = json.dumps(
            {
                "rubric": [
                    {
                        "key": dimension.key,
                        "label": dimension.label,
                        "anchors": dimension.anchors,
                    }
                    for dimension in rubric.dimensions
                ],
                "question": question,
                "answer": answer,
            },
            ensure_ascii=False,
        )
        content = await self._chat(
            system=_SCORING_SYSTEM_PROMPT,
            user=user_prompt,
            schema_name="answer_evaluation",
            schema=AnswerEvaluation.model_json_schema(),
        )
        try:
            return AnswerEvaluation.model_validate_json(content)
        except ValidationError as exc:
            raise LLMError(f"model response failed AnswerEvaluation validation: {exc}") from exc

    async def infer_roles(self, excerpt: str) -> RoleHint | None:
        content = await self._chat(
            system=_ROLES_SYSTEM_PROMPT,
            user=excerpt,
            schema_name="role_hint",
            schema=RoleHint.model_json_schema(),
        )
        try:
            return RoleHint.model_validate_json(content)
        except ValidationError as exc:
            raise LLMError(f"model response failed RoleHint validation: {exc}") from exc

    async def _chat(
        self, *, system: str, user: str, schema_name: str, schema: dict[str, Any]
    ) -> str:
        body = {
            "model": self._model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise LLMError(f"chat completion request failed: {exc}") from exc
        if response.status_code != 200:
            raise LLMError(
                f"chat completion returned HTTP {response.status_code}: {response.text[:300]}"
            )
        payload: dict[str, Any] = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("chat completion response had no message content") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("chat completion returned empty content")
        return content
