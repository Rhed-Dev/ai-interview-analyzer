"""Turn-taking diarization from transcript timing alone.

Real diarization is an acoustic problem (who is speaking, from voice
characteristics) and the strong open-source answer is pyannote.audio —
which costs a torch install, model downloads, and a GPU to be pleasant.
Two-person interviews, however, have so much conversational structure
that a text-side heuristic gets remarkably far:

* speakers rarely overlap, and hand-offs leave a silence gap;
* a question is usually followed by the *other* person, even when the
  reply comes in fast;
* within one speaker's turn, inter-segment pauses are short.

Rules, applied over consecutive segments:

1. a silence gap of at least ``gap_threshold`` seconds flips the speaker;
2. if the previous segment ends with ``?``, a smaller ``question_gap_threshold``
   is enough — quick replies after questions are still hand-offs;
3. otherwise the segment continues the current speaker's turn.

The output contract is identical to what a pyannote adapter would return,
so swapping the backend touches zero pipeline code.
"""

from __future__ import annotations

from pathlib import Path

from ..models import SpeakerTurn, Transcript, TranscriptSegment
from .base import DiarizationResult


class TurnTakingDiarizer:
    """Silence-gap + alternation heuristic for two-speaker interviews."""

    def __init__(
        self,
        *,
        gap_threshold: float = 0.6,
        question_gap_threshold: float = 0.45,
    ) -> None:
        if question_gap_threshold > gap_threshold:
            raise ValueError("question_gap_threshold must not exceed gap_threshold")
        self.gap_threshold = gap_threshold
        self.question_gap_threshold = question_gap_threshold

    def diarize(self, transcript: Transcript, audio_path: Path | None = None) -> DiarizationResult:
        del audio_path  # the heuristic never touches audio; acoustic backends do
        labeled: list[TranscriptSegment] = []
        current = 0
        previous: TranscriptSegment | None = None
        for segment in transcript.segments:
            if previous is not None and self._is_handoff(previous, segment):
                current = 1 - current
            labeled.append(segment.model_copy(update={"speaker": f"SPEAKER_{current:02d}"}))
            previous = segment
        return DiarizationResult(segments=labeled, turns=self._merge_turns(labeled))

    def _is_handoff(self, previous: TranscriptSegment, segment: TranscriptSegment) -> bool:
        gap = segment.start - previous.end
        if gap >= self.gap_threshold:
            return True
        return previous.text.rstrip().endswith("?") and gap >= self.question_gap_threshold

    @staticmethod
    def _merge_turns(segments: list[TranscriptSegment]) -> list[SpeakerTurn]:
        turns: list[SpeakerTurn] = []
        for index, segment in enumerate(segments):
            speaker = segment.speaker or "SPEAKER_00"
            if turns and turns[-1].speaker == speaker:
                last = turns[-1]
                turns[-1] = SpeakerTurn(
                    speaker=speaker,
                    start=last.start,
                    end=segment.end,
                    text=f"{last.text} {segment.text}",
                    segment_indices=[*last.segment_indices, index],
                )
            else:
                turns.append(
                    SpeakerTurn(
                        speaker=speaker,
                        start=segment.start,
                        end=segment.end,
                        text=segment.text,
                        segment_indices=[index],
                    )
                )
        return turns
