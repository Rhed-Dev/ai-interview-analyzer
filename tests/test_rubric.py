"""Rubric loading, validation, and weight normalization."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ai_interview_analyzer.errors import RubricError
from ai_interview_analyzer.rubric import Rubric, load_rubric

from .conftest import ANCHORS, make_rubric


def test_repo_rubric_loads_and_normalizes(default_rubric: Rubric) -> None:
    weights = default_rubric.normalized_weights()
    assert math.isclose(sum(weights.values()), 1.0)
    assert default_rubric.keys == {"clarity", "depth", "relevance", "structure"}
    # depth carries weight 1.5 of a 4.0 total
    assert math.isclose(weights["depth"], 1.5 / 4.0)


def test_weights_normalize_regardless_of_scale() -> None:
    rubric = make_rubric({"clarity": 20.0, "depth": 60.0, "relevance": 20.0})
    weights = rubric.normalized_weights()
    assert math.isclose(weights["clarity"], 0.2)
    assert math.isclose(weights["depth"], 0.6)
    assert math.isclose(sum(weights.values()), 1.0)


def test_missing_anchor_level_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rubric.yaml"
    path.write_text(
        "name: bad\ndimensions:\n  - key: clarity\n    label: Clarity\n    weight: 1\n"
        "    anchors: {1: a, 2: b, 3: c, 4: d}\n",
        encoding="utf-8",
    )
    with pytest.raises(RubricError, match="levels 1-5"):
        load_rubric(path)


def test_duplicate_dimension_keys_rejected(tmp_path: Path) -> None:
    anchors = "{1: a, 2: b, 3: c, 4: d, 5: e}"
    path = tmp_path / "rubric.yaml"
    path.write_text(
        "name: bad\ndimensions:\n"
        f"  - {{key: depth, label: Depth, weight: 1, anchors: {anchors}}}\n"
        f"  - {{key: depth, label: Depth Again, weight: 2, anchors: {anchors}}}\n",
        encoding="utf-8",
    )
    with pytest.raises(RubricError, match="unique"):
        load_rubric(path)


def test_zero_weight_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rubric.yaml"
    path.write_text(
        "name: bad\ndimensions:\n"
        "  - {key: depth, label: Depth, weight: 0, anchors: {1: a, 2: b, 3: c, 4: d, 5: e}}\n",
        encoding="utf-8",
    )
    with pytest.raises(RubricError):
        load_rubric(path)


def test_unknown_top_level_field_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rubric.yaml"
    path.write_text(
        "name: bad\nsurprise: true\ndimensions:\n"
        "  - {key: depth, label: Depth, weight: 1, anchors: {1: a, 2: b, 3: c, 4: d, 5: e}}\n",
        encoding="utf-8",
    )
    with pytest.raises(RubricError):
        load_rubric(path)


def test_missing_file_raises_rubric_error(tmp_path: Path) -> None:
    with pytest.raises(RubricError, match="not found"):
        load_rubric(tmp_path / "nope.yaml")


def test_invalid_yaml_raises_rubric_error(tmp_path: Path) -> None:
    path = tmp_path / "rubric.yaml"
    path.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(RubricError, match="valid YAML"):
        load_rubric(path)


def test_anchor_text_must_not_be_blank() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        make_rubric().dimensions[0].__class__(
            key="depth", label="Depth", weight=1.0, anchors={**ANCHORS, 3: "  "}
        )
