"""Shared fixtures and builders for the offline test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_interview_analyzer.models import (
    RoleAssignment,
    SpeakerTurn,
    Transcript,
    TranscriptSegment,
)
from ai_interview_analyzer.rubric import Rubric, RubricDimension, load_rubric

REPO_ROOT = Path(__file__).resolve().parent.parent

ANCHORS = {
    1: "Far below the bar.",
    2: "Below the bar.",
    3: "Meets the bar.",
    4: "Above the bar.",
    5: "Far above the bar.",
}


def make_rubric(weights: dict[str, float] | None = None) -> Rubric:
    """A compact rubric with controllable weights for aggregation math."""
    weights = weights or {"clarity": 1.0, "depth": 1.0}
    return Rubric(
        name="test-rubric",
        dimensions=[
            RubricDimension(key=key, label=key.title(), weight=weight, anchors=dict(ANCHORS))
            for key, weight in weights.items()
        ],
    )


def make_segments(spec: list[tuple[float, float, str]]) -> list[TranscriptSegment]:
    return [TranscriptSegment(start=start, end=end, text=text) for start, end, text in spec]


def make_transcript(spec: list[tuple[float, float, str]]) -> Transcript:
    segments = make_segments(spec)
    return Transcript(duration=segments[-1].end, source="test", segments=segments)


def make_turn(speaker: str, start: float, end: float, text: str) -> SpeakerTurn:
    return SpeakerTurn(speaker=speaker, start=start, end=end, text=text, segment_indices=[0])


ROLES = RoleAssignment(
    interviewer="INT", candidate="CAND", method="heuristic", confidence=0.9
)

# A minimal but complete two-speaker interview: alternating speakers separated
# by >0.6 s silence gaps so the turn-taking diarizer splits them correctly.
INTERVIEW_SPEC: list[tuple[float, float, str]] = [
    (0.0, 3.0, "Thanks for joining. Can you walk me through your most recent project?"),
    (4.0, 14.0, (
        "I built a payments reconciliation service. It matched about 50000 transactions "
        "per day because we partitioned the ledger by account. First we shipped a shadow "
        "mode, then we measured mismatches, and finally we cut over with zero downtime."
    )),
    (15.0, 17.0, "What was the hardest part of that work?"),
    (18.0, 26.0, (
        "Scaling the database was hardest. We measured p99 latency under load, found the "
        "bottleneck in lock contention, and fixed it by batching writes, which meant "
        "throughput tripled."
    )),
]


def make_interview_transcript() -> Transcript:
    return make_transcript(INTERVIEW_SPEC)


@pytest.fixture
def rubric() -> Rubric:
    return make_rubric()


@pytest.fixture
def default_rubric() -> Rubric:
    """The rubric shipped in the repo, exactly as the demo uses it."""
    return load_rubric(REPO_ROOT / "config" / "rubric.yaml")


@pytest.fixture
def fixture_transcript() -> Transcript:
    """The bundled ~13-minute fictional interview used by ``make demo``."""
    path = REPO_ROOT / "fixtures" / "interview_transcript.json"
    return Transcript.model_validate_json(path.read_text(encoding="utf-8"))
