"""Exception hierarchy for the analyzer.

Every failure mode maps to a small, named exception so callers (the job
runner, the API layer, tests) can react precisely instead of matching on
message strings.
"""


class AnalyzerError(Exception):
    """Base class for all project-specific errors."""


class RubricError(AnalyzerError):
    """The rubric file is missing, malformed, or fails validation."""


class TranscriberError(AnalyzerError):
    """A transcription backend failed or is not available."""


class LLMError(AnalyzerError):
    """An LLM backend returned an unusable response."""


class ScoringError(AnalyzerError):
    """An evaluation does not satisfy the rubric contract."""


class PipelineError(AnalyzerError):
    """A pipeline stage received input it cannot work with."""


class JobNotFoundError(AnalyzerError):
    """The referenced job id does not exist in the store."""


class InvalidTransitionError(AnalyzerError):
    """A job state change violates the persisted state machine."""
