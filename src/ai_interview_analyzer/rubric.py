"""Rubric loading, validation, and weight normalization.

A rubric is a YAML file with named dimensions, positive weights, and 1-5
behavioural anchors. Weights can be any positive numbers; they are
normalized to sum to 1.0 before aggregation so rubric authors never have
to keep them in sync by hand.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from .errors import RubricError
from .models import StrictModel

ANCHOR_LEVELS = frozenset({1, 2, 3, 4, 5})


class RubricDimension(StrictModel):
    """One scoring axis with behavioural anchors for every level."""

    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    weight: float = Field(gt=0)
    anchors: dict[int, str]

    @field_validator("anchors")
    @classmethod
    def _complete_anchors(cls, value: dict[int, str]) -> dict[int, str]:
        if set(value) != ANCHOR_LEVELS:
            raise ValueError("anchors must cover levels 1-5 exactly")
        if any(not text.strip() for text in value.values()):
            raise ValueError("anchor descriptions must not be empty")
        return value


class Rubric(StrictModel):
    """A named set of weighted dimensions."""

    name: str = Field(min_length=1)
    description: str = ""
    dimensions: list[RubricDimension] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_keys(self) -> Rubric:
        keys = [dimension.key for dimension in self.dimensions]
        if len(keys) != len(set(keys)):
            raise ValueError("dimension keys must be unique")
        return self

    @property
    def keys(self) -> set[str]:
        return {dimension.key for dimension in self.dimensions}

    def normalized_weights(self) -> dict[str, float]:
        """Weights rescaled to sum to 1.0."""
        total = sum(dimension.weight for dimension in self.dimensions)
        return {dimension.key: dimension.weight / total for dimension in self.dimensions}


def load_rubric(path: Path) -> Rubric:
    """Parse and validate a rubric YAML file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RubricError(f"rubric file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise RubricError(f"rubric file is not valid YAML: {path}: {exc}") from exc
    try:
        return Rubric.model_validate(raw)
    except ValidationError as exc:
        raise RubricError(f"rubric failed validation: {exc}") from exc
