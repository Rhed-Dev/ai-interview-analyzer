"""Interviewer/candidate role inference over diarized turns.

The base signal is question-mark density: interviewers ask, candidates
answer. Ties fall back to "the interviewer usually speaks first". When an
LLM is configured it may override the heuristic — but only with a hint
that names a real speaker and beats the heuristic's own confidence, and an
LLM failure silently falls back rather than failing the whole pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from .errors import LLMError, PipelineError
from .llm.base import LLMClient
from .models import RoleAssignment, SpeakerTurn

logger = logging.getLogger(__name__)

_TIE_MARGIN = 0.05
_EXCERPT_TURNS = 12
_EXCERPT_CHARS = 240


def _question_density(turns: Sequence[SpeakerTurn], speaker: str) -> float:
    owned = [turn for turn in turns if turn.speaker == speaker]
    if not owned:
        return 0.0
    questions = sum("?" in turn.text for turn in owned)
    return questions / len(owned)


def build_excerpt(turns: Sequence[SpeakerTurn]) -> str:
    """A compact, speaker-labeled excerpt for LLM role inference."""
    lines = [
        f"{turn.speaker}: {turn.text[:_EXCERPT_CHARS]}" for turn in turns[:_EXCERPT_TURNS]
    ]
    return "\n".join(lines)


async def infer_roles(
    turns: Sequence[SpeakerTurn], llm: LLMClient | None = None
) -> RoleAssignment:
    """Decide which speaker is the interviewer."""
    speakers: list[str] = []
    for turn in turns:
        if turn.speaker not in speakers:
            speakers.append(turn.speaker)
    if len(speakers) < 2:
        raise PipelineError(
            f"role inference needs two speakers, diarization produced {len(speakers)}"
        )
    if len(speakers) > 2:
        # Keep the two speakers with the most airtime; extras are rare blips.
        airtime = {
            speaker: sum(t.end - t.start for t in turns if t.speaker == speaker)
            for speaker in speakers
        }
        speakers = sorted(speakers, key=lambda s: airtime[s], reverse=True)[:2]
        speakers.sort(key=lambda s: next(i for i, t in enumerate(turns) if t.speaker == s))

    first, second = speakers[0], speakers[1]
    densities = {first: _question_density(turns, first), second: _question_density(turns, second)}
    margin = abs(densities[first] - densities[second])
    if margin < _TIE_MARGIN:
        interviewer = first  # interviews almost always open with the interviewer
        confidence = 0.55
    else:
        interviewer = max(densities, key=lambda s: densities[s])
        confidence = min(0.95, 0.6 + margin)
    candidate = second if interviewer == first else first
    heuristic = RoleAssignment(
        interviewer=interviewer,
        candidate=candidate,
        method="heuristic",
        confidence=round(confidence, 2),
    )

    if llm is None:
        return heuristic
    try:
        hint = await llm.infer_roles(build_excerpt(turns))
    except LLMError as exc:
        logger.warning("LLM role inference failed, using heuristic: %s", exc)
        return heuristic
    if hint is None or hint.interviewer not in {first, second}:
        return heuristic
    if hint.confidence <= heuristic.confidence:
        return heuristic
    return RoleAssignment(
        interviewer=hint.interviewer,
        candidate=second if hint.interviewer == first else first,
        method="llm",
        confidence=round(hint.confidence, 2),
    )
