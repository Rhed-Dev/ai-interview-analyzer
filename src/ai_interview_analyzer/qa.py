"""Q&A segmentation: pair interviewer questions with candidate answer spans.

Real conversations are messier than question-answer-question-answer, so the
pairing rules handle the common interruptions explicitly:

* an interviewer turn containing a question closes the previous pair and
  opens a new one (follow-up questions become their own pairs);
* a short non-question interviewer turn ("Got it.") is an acknowledgement —
  it is recorded on the open pair but does **not** split the answer;
* a long non-question interviewer turn (commentary, wrap-up) closes the
  open pair without opening a new one;
* candidate speech with no open question (pre-interview small talk) is
  ignored;
* a question that never receives an answer is kept and flagged downstream.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from .models import QAPair, RoleAssignment, SpeakerTurn

ACK_MAX_WORDS = 5


def extract_questions(text: str) -> list[str]:
    """Sentences ending in a question mark, in order."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
    return [sentence for sentence in sentences if sentence.endswith("?")]


@dataclass
class _OpenPair:
    question: str
    question_start: float
    question_end: float
    answer_turns: list[SpeakerTurn] = field(default_factory=list)
    interjections: list[str] = field(default_factory=list)

    def close(self, index: int) -> QAPair:
        answer_text = " ".join(turn.text for turn in self.answer_turns)
        return QAPair(
            index=index,
            question=self.question,
            question_start=self.question_start,
            question_end=self.question_end,
            answer_text=answer_text,
            answer_start=self.answer_turns[0].start if self.answer_turns else None,
            answer_end=self.answer_turns[-1].end if self.answer_turns else None,
            interjections=list(self.interjections),
        )


def pair_questions(turns: Sequence[SpeakerTurn], roles: RoleAssignment) -> list[QAPair]:
    """Walk the turn sequence and produce ordered question/answer pairs."""
    pairs: list[QAPair] = []
    open_pair: _OpenPair | None = None

    for turn in turns:
        if roles.role_of(turn.speaker) == "interviewer":
            questions = extract_questions(turn.text)
            if questions:
                if open_pair is not None:
                    pairs.append(open_pair.close(len(pairs)))
                open_pair = _OpenPair(
                    question=" ".join(questions),
                    question_start=turn.start,
                    question_end=turn.end,
                )
            elif turn.word_count <= ACK_MAX_WORDS:
                if open_pair is not None:
                    open_pair.interjections.append(turn.text)
            else:
                if open_pair is not None:
                    pairs.append(open_pair.close(len(pairs)))
                    open_pair = None
        else:
            if open_pair is not None:
                open_pair.answer_turns.append(turn)

    if open_pair is not None:
        pairs.append(open_pair.close(len(pairs)))
    return pairs
