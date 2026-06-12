"""Turn-taking diarization heuristic on synthetic segment fixtures."""

from __future__ import annotations

import pytest

from ai_interview_analyzer.diarize import TurnTakingDiarizer

from .conftest import make_transcript


def speakers_of(transcript_spec: list[tuple[float, float, str]]) -> list[str]:
    result = TurnTakingDiarizer().diarize(make_transcript(transcript_spec))
    return [segment.speaker or "?" for segment in result.segments]


def test_long_silence_gap_flips_speaker() -> None:
    spec = [
        (0.0, 2.0, "Tell me about your background."),
        (3.0, 5.0, "I have worked on backend systems for six years."),
    ]
    assert speakers_of(spec) == ["SPEAKER_00", "SPEAKER_01"]


def test_short_gap_continues_same_speaker() -> None:
    spec = [
        (0.0, 2.0, "I started at a small startup."),
        (2.2, 4.0, "Then I moved to a larger platform team."),
    ]
    assert speakers_of(spec) == ["SPEAKER_00", "SPEAKER_00"]


def test_question_lowers_the_handoff_threshold() -> None:
    # 0.5 s gap: below the 0.6 s default, but the previous segment is a
    # question, so the 0.45 s question threshold applies and the speaker flips.
    spec = [
        (0.0, 2.0, "What did you ship last quarter?"),
        (2.5, 4.0, "A streaming export pipeline for audit logs."),
    ]
    assert speakers_of(spec) == ["SPEAKER_00", "SPEAKER_01"]


def test_quick_reply_to_non_question_does_not_flip() -> None:
    spec = [
        (0.0, 2.0, "Let me give you some context first."),
        (2.5, 4.0, "We were migrating off a legacy monolith."),
    ]
    assert speakers_of(spec) == ["SPEAKER_00", "SPEAKER_00"]


def test_alternation_over_a_full_exchange() -> None:
    spec = [
        (0.0, 2.0, "Welcome, shall we begin?"),
        (3.0, 5.0, "Yes, ready when you are."),
        (6.0, 8.0, "Describe a production incident you handled?"),
        (9.0, 11.0, "We lost a database replica during a failover."),
        (11.2, 13.0, "I led the incident call and wrote the postmortem."),
    ]
    assert speakers_of(spec) == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_01",
    ]


def test_adjacent_same_speaker_segments_merge_into_one_turn() -> None:
    spec = [
        (0.0, 2.0, "Walk me through the design?"),
        (3.0, 5.0, "We used an event log."),
        (5.2, 7.0, "Consumers replay it on startup."),
    ]
    result = TurnTakingDiarizer().diarize(make_transcript(spec))
    assert len(result.turns) == 2
    answer = result.turns[1]
    assert answer.text == "We used an event log. Consumers replay it on startup."
    assert answer.segment_indices == [1, 2]
    assert answer.start == 3.0
    assert answer.end == 7.0


def test_turn_word_count() -> None:
    spec = [(0.0, 2.0, "One two three four.")]
    result = TurnTakingDiarizer().diarize(make_transcript(spec))
    assert result.turns[0].word_count == 4


def test_invalid_threshold_configuration_rejected() -> None:
    with pytest.raises(ValueError, match="question_gap_threshold"):
        TurnTakingDiarizer(gap_threshold=0.4, question_gap_threshold=0.5)
