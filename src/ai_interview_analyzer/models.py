"""Core domain models shared across every pipeline stage.

All models are strict (``extra="forbid"``): malformed payloads are rejected
at the boundary they enter, not three stages later. Cross-field invariants
(segment spans, ordering) are enforced with model validators so a
``Transcript`` that parses is a ``Transcript`` the pipeline can trust.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- transcripts


class Word(StrictModel):
    """A single word with timestamps in seconds from recording start."""

    text: str = Field(min_length=1)
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class TranscriptSegment(StrictModel):
    """A contiguous span of speech emitted by a transcriber."""

    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str = Field(min_length=1)
    words: list[Word] = Field(default_factory=list)
    speaker: str | None = None

    @model_validator(mode="after")
    def _check_span(self) -> TranscriptSegment:
        if self.end < self.start:
            raise ValueError(f"segment end {self.end} precedes start {self.start}")
        return self


class Transcript(StrictModel):
    """Transcriber output, or a transcript JSON submitted directly."""

    language: str = "en"
    duration: float = Field(gt=0)
    source: str = "upload"
    segments: list[TranscriptSegment] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_order(self) -> Transcript:
        starts = [segment.start for segment in self.segments]
        if starts != sorted(starts):
            raise ValueError("segments must be ordered by start time")
        return self


# --------------------------------------------------------------------------- diarization


class SpeakerTurn(StrictModel):
    """A maximal run of consecutive segments attributed to one speaker."""

    speaker: str
    start: float
    end: float
    text: str
    segment_indices: list[int]

    @property
    def word_count(self) -> int:
        return len(self.text.split())


class RoleAssignment(StrictModel):
    """Which diarized speaker is the interviewer and which the candidate."""

    interviewer: str
    candidate: str
    method: Literal["heuristic", "llm"]
    confidence: float = Field(ge=0, le=1)

    def role_of(self, speaker: str) -> Literal["interviewer", "candidate"]:
        return "interviewer" if speaker == self.interviewer else "candidate"


class RoleHint(StrictModel):
    """An LLM's opinion about which speaker label is the interviewer."""

    interviewer: str
    confidence: float = Field(ge=0, le=1)


# --------------------------------------------------------------------------- Q&A pairing


class QAPair(StrictModel):
    """One interviewer question paired with the candidate's answer span."""

    index: int = Field(ge=0)
    question: str
    question_start: float
    question_end: float
    answer_text: str = ""
    answer_start: float | None = None
    answer_end: float | None = None
    interjections: list[str] = Field(default_factory=list)

    @property
    def answered(self) -> bool:
        return bool(self.answer_text.strip())

    @property
    def answer_word_count(self) -> int:
        return len(self.answer_text.split())


# --------------------------------------------------------------------------- scoring


class DimensionScore(StrictModel):
    """Score for one rubric dimension, with verbatim evidence."""

    dimension: str
    score: int = Field(ge=1, le=5)
    evidence: str
    rationale: str


class AnswerEvaluation(StrictModel):
    """Structured output contract for LLM (or fake) answer scoring."""

    scores: list[DimensionScore] = Field(min_length=1)
    summary: str


class QuestionResult(StrictModel):
    """A scored (or unanswerable) question, ready for the report."""

    qa: QAPair
    evaluation: AnswerEvaluation | None
    weighted_score: float | None
    confidence: Literal["high", "low", "none"]


# --------------------------------------------------------------------------- report


class TurnSummary(StrictModel):
    """One diarized turn with its inferred role, for the timeline."""

    speaker: str
    role: Literal["interviewer", "candidate"]
    start: float
    end: float
    words: int


class RedFlag(StrictModel):
    """Something a human reviewer should look at before trusting the score."""

    kind: Literal["unanswered_question", "short_answer", "low_dimension_score"]
    question_index: int | None
    detail: str


class RubricDimensionSummary(StrictModel):
    """Rubric dimension as it appears in a rendered report."""

    key: str
    label: str
    weight: float = Field(ge=0, le=1)


class RubricSummary(StrictModel):
    """The rubric (with normalized weights) a report was scored against."""

    name: str
    dimensions: list[RubricDimensionSummary]


class InterviewReport(StrictModel):
    """Everything the HTML and JSON reports are rendered from."""

    rubric: RubricSummary
    generated_at: str
    language: str
    duration: float
    roles: RoleAssignment
    overall_score: float | None
    total_questions: int
    answered_questions: int
    candidate_talk_ratio: float = Field(ge=0, le=1)
    questions: list[QuestionResult]
    turns: list[TurnSummary]
    red_flags: list[RedFlag]
