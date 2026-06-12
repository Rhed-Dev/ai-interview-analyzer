#!/usr/bin/env python3
"""Regenerate ``fixtures/interview_transcript.json`` from the dialogue below.

The bundled fixture is a fictional ~15-minute backend-engineering interview
written as (speaker, utterance) pairs. This script assigns realistic segment
timestamps the same way a speech-to-text system would emit them:

* utterances are split into segments of at most ``MAX_CHUNK_WORDS`` words at
  sentence boundaries;
* segments inside one utterance are separated by a short pause
  (``CHUNK_GAP``), well under the diarizer's hand-off threshold;
* a speaker change leaves a longer silence gap (``CHANGE_GAP``), which is
  exactly the signal the turn-taking diarizer keys on.

The emitted JSON contains no speaker labels — diarization and role inference
are the pipeline's job, and the fixture exists to exercise them.

Usage: python scripts/generate_fixture.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

WORDS_PER_SECOND = 2.1  # ~125 wpm: conversational pace with thinking pauses
CHANGE_GAP = 0.8
CHUNK_GAP = 0.25
MAX_CHUNK_WORDS = 28

OUTPUT = Path(__file__).resolve().parents[1] / "fixtures" / "interview_transcript.json"

# (speaker, utterance). "I" = interviewer, "C" = candidate. Speakers are used
# only to size silence gaps; they are deliberately NOT written to the fixture.
DIALOGUE: list[tuple[str, str]] = [
    ("I", "Hi Dana, thanks for making the time today. I'm Priya, and I lead the platform"
          " engineering team here at Coastline Freight."),
    ("C", "Thanks for having me, Priya. I've been looking forward to this conversation."),
    ("I", "Quick shape for the hour: we'll spend most of it on your recent work, then a short"
          " design exercise and a couple of behavioral questions, and we'll keep time at the"
          " end for anything you want to ask me."),
    ("C", "Sounds great, let's dive in."),
    ("I", "To start, can you walk me through a recent project you're proud of — ideally one"
          " where you owned the backend end to end?"),
    ("C", "Sure. The project I'm proudest of is the webhook delivery service I built over the"
          " past year at Meridian Parcel. We had about thirty internal services publishing"
          " shipment events, and every customer integration team was hand-rolling its own HTTP"
          " retries against customer endpoints. Deliveries failed silently, nobody owned the"
          " problem end to end, and support was drowning in missing-webhook tickets."
          " I pitched a single delivery service that owns the whole path, and I built the"
          " backend end to end, from the Kafka consumers to the delivery workers. Producers"
          " publish events once, the service fans them out per subscription, signs each"
          " payload, and delivers with exponential backoff and a per-endpoint dead-letter"
          " queue. First I wrote a short design doc and got the three heaviest producer teams"
          " to review it, because the migration path mattered more than the architecture."
          " Then we shipped a thin version behind a feature flag for a single pilot customer,"
          " and expanded one cohort at a time. Finally we deleted the old ad-hoc retry code,"
          " which felt great. After about four months we were delivering roughly two million"
          " webhooks a day, p99 delivery latency stayed under thirty seconds, and"
          " missing-webhook tickets dropped by more than ninety percent. The proudest part is"
          " that the pager basically went quiet."),
    ("I", "Why Kafka rather than something simpler, like a managed queue?"),
    ("C", "Mostly replay. When a customer endpoint is down for six hours, we need to re-drive"
          " everything from a known offset without asking thirty producers to resend, and a"
          " log like Kafka gives us that for free. We also already ran Kafka for analytics, so"
          " the operational cost was sunk. If we had started from nothing, I would probably"
          " have picked a managed queue first and accepted weaker replay semantics until the"
          " volume justified more."),
    ("I", "Right, that makes sense."),
    ("C", "The other reason was ordering. Customers kept seeing a shipment-delivered event"
          " arrive before shipment-dispatched, which meant their state machines went"
          " backwards. Partitioning the log by shipment id gave us per-shipment ordering with"
          " no extra coordination, and that single decision removed a whole class of support"
          " tickets. A simpler queue would have forced us to build sequencing on top, and"
          " that is exactly the kind of code I never want to own."),
    ("I", "What failure modes did you have to design around?"),
    ("C", "The big three failure modes were slow customer endpoints, poison messages, and"
          " duplicate delivery. First, slow endpoints: each customer gets an isolated delivery"
          " lane with its own token bucket, so one integrator timing out can't starve everyone"
          " else's throughput. We sized the buckets from measured response times rather than"
          " guessing. Second, poison messages: anything that fails schema validation goes"
          " straight to the dead-letter queue with a reason code instead of retrying forever,"
          " and the dead-letter queue has its own dashboard, so a bad payload is a five-minute"
          " investigation rather than an archaeology dig. Third, duplicates. We promise"
          " at-least-once delivery, so receivers have to be idempotent. We put an idempotency"
          " key in the signature header, documented the contract, and shipped a small"
          " verification library for the four languages our customers actually use. That"
          " library turned out to be the highest-leverage thing we built, because it converted"
          " an abstract guarantee into something integrators could test against in an"
          " afternoon."),
    ("I", "What's the toughest production bug you've ever had to chase down?"),
    ("C", "A connection pool exhaustion at Meridian, before the webhook project. Every morning"
          " around nine, our order API browned out for about ten minutes. Latency spiked"
          " fifty-fold, then recovered on its own, and no deploy ever lined up with the"
          " incident window. The misleading part was that the database looked completely"
          " healthy. CPU flat, no slow-query log entries, replication caught up. The team kept"
          " blaming the morning traffic spike, but traffic rose maybe twenty percent while"
          " latency rose fifty-fold, so the shape of the problem didn't match the explanation,"
          " and that mismatch is usually where the real bug hides. It turned out to be a"
          " nightly reconciliation job that someone had rescheduled to nine in the morning. It"
          " checked out database connections and held them across a slow external billing call"
          " instead of releasing them between batches, so for ten minutes the pool was starved"
          " and every request queued."),
    ("I", "How did you actually prove that was the root cause?"),
    ("C", "I stopped guessing and went after the root cause directly: I instrumented the pool"
          " itself. I added a histogram of connection wait time and a gauge of checked-out"
          " connections, deployed it that afternoon, and the next morning the graph was"
          " unambiguous. The pool hit its cap at nine sharp, and requests were queueing for"
          " connections, not waiting on the database, which proved it beyond argument and"
          " ruled out every query-level theory in one chart. Then I correlated the checkout"
          " spikes with the job scheduler logs and found the reconciliation job grabbing"
          " connections in the same second the pool saturated. The fix was two lines,"
          " releasing the connection before the external call. The lasting fix was cultural:"
          " pool wait time became a first-class dashboard metric for every service, because we"
          " had been flying blind on a resource we exhausted daily, and we measured it from"
          " then on."),
    ("I", "Let's try a short design exercise. Suppose you need to build a rate limiting"
          " service shared by about forty internal APIs — how would you approach it?"),
    ("C", "I'd start by pinning down what we're protecting, so let me state the assumptions I"
          " would verify first: call it fifty thousand requests per second across the fleet,"
          " per-client limits inside each API, plus a few global rate limits protecting shared"
          " downstream dependencies like the primary database. First, the shape of the"
          " service. My default approach is a library plus a control plane, not a synchronous"
          " network hop on every request, because at that volume a remote check adds latency"
          " to every call and the limiter becomes your biggest single point of failure. Each"
          " API instance enforces limits locally against an in-memory token bucket, and a"
          " small central service owns configuration and reconciles counters asynchronously."
          " Then, fairness across instances. If a limit is one thousand requests per second"
          " and there are ten instances, each starts with a hundred, but traffic is never that"
          " even, so the control plane watches actual consumption and rebalances shares every"
          " second or so. That keeps the global rate honest without putting any coordination"
          " on the hot path. For the global limits on shared dependencies, I'd accept bounded"
          " overshoot instead of synchronous coordination. The counters are eventually"
          " consistent, so a burst can briefly exceed the limit by a few percent. That"
          " trade-off is right for protecting a database; it would be wrong for billing"
          " enforcement, and I'd say so explicitly in the design doc so nobody reuses the"
          " limiter for the wrong job."),
    ("I", "How would you handle the central coordination store going down?"),
    ("C", "If the central coordination store goes down, fail open in a degraded mode, and make"
          " the degradation visible. Each instance keeps enforcing its last known share from a"
          " local snapshot, so protection doesn't vanish, it just stops adapting to traffic"
          " shifts. Every limited request gets a header noting stale-config enforcement, which"
          " means we can quantify exactly how much traffic was decided under degraded state"
          " when we review the incident. The one thing I would never do is fail closed."
          " Rejecting traffic because the limiter's control plane is unhealthy turns a soft"
          " dependency into a hard one, and the postmortem for that outage writes itself. The"
          " bottleneck you are protecting is downstream; the control plane must never become a"
          " second one."),
    ("I", "Okay, switching gears. Tell me about a time you disagreed with a teammate on a"
          " technical decision — how did it play out?"),
    ("C", "Last year a senior teammate wanted to split our delivery service into three"
          " microservices, mostly because the codebase had grown uncomfortable. I disagreed:"
          " at our team size, I thought three deployables would cost more in operational"
          " overhead than they bought in modularity. The disagreement got tense in review"
          " comments, which is exactly the wrong place to resolve anything. What broke the"
          " loop was agreeing on the problem before arguing about solutions. We sat down and"
          " wrote out the actual pain points: CI had gotten slow, module boundaries were"
          " tangled, and deploys felt risky. Then we evaluated both proposals against only"
          " that list. Slow CI and tangled boundaries could be fixed in place with enforced"
          " package boundaries and test sharding, and only the deploy risk genuinely argued"
          " for a split. So we did the in-place fix first and agreed on a concrete trigger for"
          " revisiting the split — the team growing past eight engineers or deploy frequency"
          " doubling. He still thinks we'll split it eventually, and he might be right, but we"
          " both committed to the trigger instead of relitigating it every quarter. We're"
          " still close collaborators, which I count as part of the outcome."),
    ("I", "Last one from me: how do you keep your skills sharp, and what's something you've"
          " learned recently?"),
    ("C", "Honestly, mostly newsletters and the occasional conference talk during my commute."
          " Work has been pretty consuming lately, so I haven't gone deep on anything"
          " genuinely new in months."),
    ("I", "Fair enough. We have about five minutes left, so let me flip it around: what"
          " questions do you have for me?"),
    ("C", "Two main questions. First, how does the platform team decide what to build next,"
          " and who gets to push back when a product request adds long-term operational"
          " burden? And second, what does on-call actually look like here week to week,"
          " because how a team treats its pager tells me a lot about how it treats"
          " reliability?"),
    ("I", "Good questions. On the roadmap, we run quarterly planning with written proposals,"
          " and platform leads have an explicit mandate to weigh operational cost against"
          " feature value, so saying no is a sanctioned move here. On-call is one week in six"
          " with a formal handoff, and we reserve real engineering time for fixing whatever"
          " paged. Last quarter we averaged under two pages a week, and anything above three"
          " triggers a stop-and-fix review."),
    ("C", "That's genuinely reassuring to hear, thank you."),
    ("I", "Thanks Dana, this was a great conversation. Talia from our recruiting team will"
          " follow up with next steps within two days."),
    ("C", "Thanks Priya, I enjoyed it. Looking forward to hearing from you."),
]


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def chunk_utterance(text: str) -> list[str]:
    """Group sentences into segments of at most MAX_CHUNK_WORDS words."""
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in split_sentences(text):
        words = len(sentence.split())
        if current and count + words > MAX_CHUNK_WORDS:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_segments() -> list[dict[str, float | str]]:
    segments: list[dict[str, float | str]] = []
    cursor = 0.0
    previous_speaker: str | None = None
    for speaker, utterance in DIALOGUE:
        for position, chunk in enumerate(chunk_utterance(utterance)):
            if previous_speaker is None:
                gap = 0.0
            elif position == 0 and speaker != previous_speaker:
                gap = CHANGE_GAP
            else:
                gap = CHUNK_GAP
            start = round(cursor + gap, 2)
            end = round(start + len(chunk.split()) / WORDS_PER_SECOND, 2)
            segments.append({"start": start, "end": end, "text": chunk})
            cursor = end
            previous_speaker = speaker
    return segments


def main() -> None:
    segments = build_segments()
    duration = round(float(segments[-1]["end"]) + 1.0, 2)
    lines = ",\n".join("    " + json.dumps(segment, ensure_ascii=False) for segment in segments)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "{\n"
        '  "language": "en",\n'
        f'  "duration": {duration},\n'
        '  "source": "fixture:coastline-freight-backend-interview",\n'
        '  "segments": [\n'
        f"{lines}\n"
        "  ]\n"
        "}\n",
        encoding="utf-8",
    )
    total_words = sum(len(text.split()) for _, text in DIALOGUE)
    print(f"wrote {OUTPUT} ({len(segments)} segments, {total_words} words, {duration:.0f}s)")


if __name__ == "__main__":
    main()
