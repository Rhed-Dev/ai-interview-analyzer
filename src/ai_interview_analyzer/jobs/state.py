"""The job state machine.

Statuses mirror pipeline stages plus the queue bookends. Transitions are
validated inside the store's read-modify-write, so an illegal jump can
never be persisted — including after a crash, where in-flight jobs are
explicitly reset to ``QUEUED`` (allowed from any non-terminal state)
before being re-run.
"""

from __future__ import annotations

from enum import StrEnum

from ..errors import InvalidTransitionError
from ..pipeline import Stage


class JobStatus(StrEnum):
    """Persisted lifecycle states for an analysis job."""

    QUEUED = "queued"
    TRANSCRIBING = "transcribing"
    DIARIZING = "diarizing"
    SCORING = "scoring"
    RENDERING = "rendering"
    DONE = "done"
    FAILED = "failed"


TERMINAL_STATUSES = frozenset({JobStatus.DONE, JobStatus.FAILED})

# QUEUED appears as a target of in-flight states to support crash recovery,
# and as a target of terminal states to support explicit, idempotent re-runs.
_ALLOWED: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.TRANSCRIBING, JobStatus.FAILED}),
    JobStatus.TRANSCRIBING: frozenset({JobStatus.DIARIZING, JobStatus.FAILED, JobStatus.QUEUED}),
    JobStatus.DIARIZING: frozenset({JobStatus.SCORING, JobStatus.FAILED, JobStatus.QUEUED}),
    JobStatus.SCORING: frozenset({JobStatus.RENDERING, JobStatus.FAILED, JobStatus.QUEUED}),
    JobStatus.RENDERING: frozenset({JobStatus.DONE, JobStatus.FAILED, JobStatus.QUEUED}),
    JobStatus.DONE: frozenset({JobStatus.QUEUED}),
    JobStatus.FAILED: frozenset({JobStatus.QUEUED}),
}

STAGE_TO_STATUS: dict[Stage, JobStatus] = {
    Stage.TRANSCRIBING: JobStatus.TRANSCRIBING,
    Stage.DIARIZING: JobStatus.DIARIZING,
    Stage.SCORING: JobStatus.SCORING,
    Stage.RENDERING: JobStatus.RENDERING,
}


def validate_transition(current: JobStatus, new: JobStatus) -> None:
    """Raise :class:`InvalidTransitionError` unless ``current -> new`` is legal."""
    if new not in _ALLOWED[current]:
        raise InvalidTransitionError(f"illegal job transition: {current.value} -> {new.value}")
