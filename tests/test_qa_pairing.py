"""Q&A segmentation edge cases: follow-ups, interruptions, unanswered tails."""

from __future__ import annotations

from ai_interview_analyzer.qa import extract_questions, pair_questions

from .conftest import ROLES, make_turn


def test_extract_questions_keeps_order_and_drops_statements() -> None:
    text = "Great. What did you build? It sounds big. How did you test it?"
    assert extract_questions(text) == ["What did you build?", "How did you test it?"]


def test_basic_question_answer_pairing() -> None:
    turns = [
        make_turn("INT", 0, 3, "Can you describe your last project?"),
        make_turn("CAND", 4, 10, "I built a search index for product listings."),
    ]
    pairs = pair_questions(turns, ROLES)
    assert len(pairs) == 1
    assert pairs[0].question == "Can you describe your last project?"
    assert pairs[0].answer_text == "I built a search index for product listings."
    assert pairs[0].answer_start == 4
    assert pairs[0].answer_end == 10
    assert pairs[0].answered


def test_follow_up_question_closes_previous_pair() -> None:
    turns = [
        make_turn("INT", 0, 2, "What did you build?"),
        make_turn("CAND", 3, 8, "A rate limiter for our public API."),
        make_turn("INT", 9, 11, "Why a token bucket specifically?"),
        make_turn("CAND", 12, 18, "Because bursts mattered more than strict smoothing."),
    ]
    pairs = pair_questions(turns, ROLES)
    assert [pair.index for pair in pairs] == [0, 1]
    assert pairs[0].answer_text == "A rate limiter for our public API."
    assert pairs[1].question == "Why a token bucket specifically?"
    assert pairs[1].answer_text == "Because bursts mattered more than strict smoothing."


def test_short_acknowledgement_does_not_split_the_answer() -> None:
    turns = [
        make_turn("INT", 0, 2, "How did the rollout go?"),
        make_turn("CAND", 3, 8, "We started with one percent of traffic."),
        make_turn("INT", 8.5, 9.0, "Got it."),
        make_turn("CAND", 9.5, 15, "Then we ramped to full traffic over two weeks."),
    ]
    pairs = pair_questions(turns, ROLES)
    assert len(pairs) == 1
    assert pairs[0].answer_text == (
        "We started with one percent of traffic. Then we ramped to full traffic over two weeks."
    )
    assert pairs[0].interjections == ["Got it."]
    assert pairs[0].answer_end == 15


def test_long_interviewer_commentary_closes_pair_without_opening_one() -> None:
    turns = [
        make_turn("INT", 0, 2, "What was your role on the team?"),
        make_turn("CAND", 3, 8, "I was the technical lead for the storage layer."),
        make_turn(
            "INT", 9, 14, "Let me give you some background on how our own storage team works here."
        ),
        make_turn("CAND", 15, 20, "That sounds quite similar to my previous setup."),
    ]
    pairs = pair_questions(turns, ROLES)
    assert len(pairs) == 1
    # The candidate's later remark belongs to no question and is not appended.
    assert pairs[0].answer_text == "I was the technical lead for the storage layer."


def test_candidate_small_talk_before_first_question_is_ignored() -> None:
    turns = [
        make_turn("CAND", 0, 2, "Nice office, thanks for the coffee."),
        make_turn("INT", 3, 5, "Shall we start with your background?"),
        make_turn("CAND", 6, 10, "Sure, I have spent six years on infrastructure teams."),
    ]
    pairs = pair_questions(turns, ROLES)
    assert len(pairs) == 1
    assert pairs[0].answer_text == "Sure, I have spent six years on infrastructure teams."


def test_unanswered_trailing_question_is_kept_and_flagged() -> None:
    turns = [
        make_turn("INT", 0, 2, "What did you build?"),
        make_turn("CAND", 3, 8, "An ingestion pipeline."),
        make_turn("INT", 9, 11, "Any questions for me?"),
    ]
    pairs = pair_questions(turns, ROLES)
    assert len(pairs) == 2
    assert not pairs[1].answered
    assert pairs[1].answer_start is None
    assert pairs[1].answer_text == ""


def test_multi_sentence_turn_keeps_only_questions_as_the_question_text() -> None:
    turns = [
        make_turn(
            "INT", 0, 4, "Interesting. How did you measure success? And against what baseline?"
        ),
        make_turn("CAND", 5, 9, "We compared error budgets before and after the migration."),
    ]
    pairs = pair_questions(turns, ROLES)
    assert pairs[0].question == "How did you measure success? And against what baseline?"


def test_no_questions_yields_no_pairs() -> None:
    turns = [
        make_turn("INT", 0, 4, "Thanks for coming in today, that is all the time we have."),
        make_turn("CAND", 5, 7, "Thank you for having me."),
    ]
    assert pair_questions(turns, ROLES) == []
