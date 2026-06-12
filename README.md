# AI Interview Analyzer

**Turn raw interview recordings into diarized transcripts, rubric-scored answers, and a hiring report.**

Interview debriefs run on memory and vibes: whoever speaks first in the panel anchors the decision, and the actual evidence — what the candidate said, in their own words — is gone the moment the call ends. This project turns a recording (or a transcript) into something a hiring committee can argue about productively: a speaker-attributed transcript, every interviewer question paired with the candidate's answer span, each answer scored against a configurable rubric with verbatim evidence quotes, and a printable report that flags exactly where the numbers should *not* be trusted. The whole pipeline runs offline by default — deterministic fakes stand in for the speech-to-text and LLM backends — so you can clone it and have a real report in under a minute, no API keys, no GPUs, no services.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-job%20state-003B57?logo=sqlite&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **End-to-end pipeline** — audio (or a transcript JSON, which skips transcription entirely) flows through transcription → diarization → role inference → Q&A pairing → rubric scoring → report rendering, as one composable `InterviewPipeline` whose every backend is injected through a protocol.
- **Turn-taking diarization** — a silence-gap + alternation heuristic assigns speakers from transcript timing alone, exploiting the rigid conversational structure of two-person interviews; the `Diarizer` protocol takes the audio path too, so an acoustic backend like pyannote.audio drops in without touching pipeline code.
- **Role inference** — question-mark density decides who the interviewer is, with a first-speaker tiebreak; a configured LLM may override the heuristic, but only when it names a real speaker with higher confidence, and an LLM failure silently falls back instead of failing the run.
- **Q&A segmentation that survives real conversations** — follow-up questions open new pairs, short acknowledgements ("Got it.") are recorded as interjections without splitting the answer, long interviewer commentary closes the open pair, and unanswered questions are kept and red-flagged rather than dropped.
- **Rubric scoring with strict structured outputs** — dimensions, weights, and 1–5 behavioural anchors live in YAML; the LLM must return a schema-validated `AnswerEvaluation` (score + verbatim evidence + rationale per dimension) and any response that misses or invents a dimension is rejected, never blended in.
- **Confidence-aware aggregation** — weights are normalized at load time, per-answer scores are weighted means, and everything that should lower your trust (short answers, unanswered questions, any dimension at 1–2) becomes an explicit red flag in the report.
- **Persistent async jobs** — `POST /interviews` returns a content-addressed job id; an in-process asyncio worker drives a SQLite-persisted state machine (`QUEUED → TRANSCRIBING → DIARIZING → SCORING → RENDERING → DONE/FAILED`) with per-stage timings, idempotent resubmission, explicit re-runs, and crash recovery on startup.
- **Printable HTML + JSON reports** — a dependency-free Jinja2 page with an overall score card, per-question evidence tables, a speaker timeline bar, and a red-flags section; the same data ships as strict JSON for programmatic use. See the committed [sample report](examples/sample_report.html) — real output of `make demo` on the bundled fixture.

## Architecture

```mermaid
flowchart LR
    subgraph API["FastAPI"]
        SUBMIT["POST /interviews\nPOST /interviews/audio"]
        POLL["GET /interviews/{id}"]
        REPORTS["GET .../report.html\nGET .../report.json"]
    end

    subgraph JOBS["Job runner (asyncio)"]
        QUEUE["queue"]
        STORE[("SQLite\nstate machine")]
    end

    subgraph PIPELINE["InterviewPipeline"]
        T["Transcriber\nfake | whisper API | faster-whisper"]
        D["Diarizer\nturn-taking | pyannote-ready"]
        R["Role inference\nheuristic + optional LLM"]
        QA["Q&A pairing"]
        S["Rubric scoring\nLLM | FakeLLM"]
        REN["Report renderer\nJinja2"]
    end

    SUBMIT --> QUEUE
    QUEUE --> PIPELINE
    QUEUE <--> STORE
    POLL --> STORE
    T --> D --> R --> QA --> S --> REN
    REN --> ART["artifacts/\nreport.html + report.json"]
    ART --> REPORTS
    RUBRIC["config/rubric.yaml"] --> S
```

Solid seams, swappable edges: the pipeline only ever talks to the `Transcriber`, `Diarizer`, and `LLMClient` protocols, and the job runner only talks to the pipeline and the store. That is what makes the same code path testable offline and runnable against real vendors.

## Tech stack

| Technology | Role | Why |
|---|---|---|
| Python 3.12 | Language | Modern typing (PEP 695 generics, `StrEnum`) with no compatibility shims |
| FastAPI | HTTP API | Async-native, pydantic-integrated request validation, lifespan-managed state |
| pydantic v2 | All data boundaries | `extra="forbid"` models reject malformed payloads at the edge, not mid-pipeline |
| asyncio + SQLite | Job queue & persistence | Durable job state with zero services to run; one file is the whole infrastructure |
| Jinja2 | Report rendering | Autoescaped, printable HTML with no frontend build step |
| PyYAML | Rubric config | Rubrics are reviewable text artifacts, not code |
| httpx | Vendor HTTP clients | Single async client for both the chat-completions and Whisper endpoints |
| uv + ruff + mypy (strict) + pytest | Toolchain | Fast installs, one lint gate, strict types, offline tests |

## Quickstart

```bash
git clone https://github.com/Rhed-Dev/ai-interview-analyzer.git
cd ai-interview-analyzer
make install        # uv venv --python 3.12 .venv && uv pip install -e ".[dev]"
make demo           # full pipeline, fully offline — writes artifacts/demo/report.html
```

`make demo` analyzes the bundled ~13-minute fictional interview and prints the summary:

```
AI Interview Analyzer — offline demo
Transcript    : fixtures/interview_transcript.json (785s, 86 segments)
Roles         : interviewer=SPEAKER_00 candidate=SPEAKER_01 (heuristic, confidence 0.95)
Questions     : 10/10 answered
Overall score : 3.62 / 5
Red flags     : 6
```

Run the quality gates and the API server:

```bash
make check          # ruff check . && mypy src && pytest -q
make run            # uvicorn on http://127.0.0.1:8000 (interactive docs at /docs)
```

Submit the fixture through the API and poll it:

```bash
curl -s -X POST http://127.0.0.1:8000/interviews \
  -H "Content-Type: application/json" \
  -d @fixtures/interview_transcript.json
curl -s http://127.0.0.1:8000/interviews/<id>
open http://127.0.0.1:8000/interviews/<id>/report.html
```

To use real backends, copy `.env.example` to `.env` and set `LLM_PROVIDER=openai` and/or `TRANSCRIBER=openai` (or `TRANSCRIBER=local` after `uv pip install -e ".[local]"` for keyless on-device Whisper).

## Configuration

All variables are optional — defaults run everything offline. See [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `fake` | Answer scoring backend: `fake` (deterministic, offline) or `openai` |
| `TRANSCRIBER` | `fake` | `fake`, `openai` (Whisper API), or `local` (faster-whisper, `[local]` extra) |
| `OPENAI_API_KEY` | — | Key for the OpenAI LLM / Whisper backends |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model used for scoring |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Point at any OpenAI-compatible endpoint |
| `WHISPER_MODEL` | `whisper-1` | Whisper API model |
| `LOCAL_WHISPER_MODEL` | `base` | faster-whisper model size |
| `DATABASE_PATH` | `artifacts/jobs.sqlite` | SQLite file for the job state machine |
| `ARTIFACTS_DIR` | `artifacts` | Where job inputs and reports are written |
| `RUBRIC_PATH` | `config/rubric.yaml` | Rubric the scoring stage loads |

## API & CLI reference

| Endpoint / command | Method | Description |
|---|---|---|
| `/interviews` | POST | Submit a transcript JSON; returns `202` with a content-addressed job id |
| `/interviews/audio` | POST | Upload a recording (`.wav .mp3 .m4a .flac .ogg .webm`, ≤200 MB) |
| `/interviews/{id}` | GET | Job status, per-stage timings, error detail, report links |
| `/interviews/{id}/rerun` | POST | Re-run a `done`/`failed` job from its persisted input (`409` if in flight) |
| `/interviews/{id}/report.html` | GET | Rendered report (`409` until the job is done) |
| `/interviews/{id}/report.json` | GET | The same report as structured JSON |
| `/healthz` | GET | Liveness probe |
| `interview-analyzer demo` | CLI | Offline pipeline run: `--transcript`, `--rubric`, `--out` |
| `interview-analyzer serve` | CLI | Start the API: `--host`, `--port` |

## Implementation highlights

### Every model dependency is a protocol with a deterministic twin

Transcription, diarization, and LLM scoring each sit behind a four-line protocol with two implementations: a real one and a deterministic fake. The entire `Transcriber` seam is this:

```python
class Transcriber(Protocol):
    """Interface implemented by every transcription backend."""

    async def transcribe(self, audio_path: Path) -> Transcript:
        """Produce a segment-level transcript for the given audio file."""
        ...
```

The payoff is that the pipeline, the test suite, and the demo are *the same code path*. `FakeTranscriber` derives a transcript from the SHA-256 of the audio bytes (same file, same transcript, forever), and `FakeLLM` scores answers from measurable text statistics — so 92 tests run in under a second with no network, and swapping `gpt-4o-mini` for anything OpenAI-compatible is one environment variable, not a refactor.

### Scores are schemas, not prose

Asking an LLM to "rate this answer" produces text you then have to parse, trust, and apologize for. Here the model is forced into the JSON schema of a strict pydantic model — `extra="forbid"` compiles to `additionalProperties: false` — and the response is validated on the way in:

```python
content = await self._chat(
    system=_SCORING_SYSTEM_PROMPT,
    user=user_prompt,
    schema_name="answer_evaluation",
    schema=AnswerEvaluation.model_json_schema(),
)
try:
    return AnswerEvaluation.model_validate_json(content)
except ValidationError as exc:
    raise LLMError(f"model response failed AnswerEvaluation validation: {exc}") from exc
```

A second gate (`validate_coverage`) then rejects any evaluation that misses a rubric dimension, scores one twice, or invents its own. A hallucinated `"vibes": 5` is a raised `ScoringError`, not a silent contribution to someone's hiring decision.

### Diarization is the hard part — so the seam is designed around it

Knowing *who* is speaking is an acoustic problem, and the strong open-source answer (pyannote.audio) costs a torch install, model downloads, and ideally a GPU. But two-person interviews are conversationally rigid: speakers rarely overlap, hand-offs leave silence gaps, and a question is almost always followed by the other voice. The bundled diarizer turns those three facts into three rules:

```python
def _is_handoff(self, previous: TranscriptSegment, segment: TranscriptSegment) -> bool:
    gap = segment.start - previous.end
    if gap >= self.gap_threshold:
        return True
    return previous.text.rstrip().endswith("?") and gap >= self.question_gap_threshold
```

That heuristic labels the bundled 13-minute interview perfectly with zero dependencies. The honest trade-off: it cannot handle crosstalk, three-plus speakers, or back-channel overlap — which is why `Diarizer.diarize()` accepts the audio path the heuristic ignores. A pyannote adapter implements the same protocol and returns the same `DiarizationResult`; the pipeline cannot tell the difference.

### Q&A pairing is a tiny state machine over turns

Conversations don't alternate politely, so the pairing logic walks the diarized turn sequence with one open pair and explicit rules for the messy cases: an interviewer turn containing a question closes the previous pair and opens a new one; a short non-question turn ("Got it.") is logged as an interjection *without* splitting the candidate's answer; a long non-question turn closes the pair; and a question that never gets an answer survives as an unanswered pair the report flags. Each rule has a dedicated test with a synthetic conversation, which is the kind of edge-case coverage you only get when the inputs are constructed, not recorded.

### Jobs are a persisted state machine, not fire-and-forget tasks

The asyncio worker never writes a status directly — every change goes through one transition table validated inside the store's read-modify-write, so an illegal jump can't be persisted even by a buggy caller:

```python
_ALLOWED: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.TRANSCRIBING, JobStatus.FAILED}),
    JobStatus.TRANSCRIBING: frozenset({JobStatus.DIARIZING, JobStatus.FAILED, JobStatus.QUEUED}),
    ...
    JobStatus.DONE: frozenset({JobStatus.QUEUED}),
    JobStatus.FAILED: frozenset({JobStatus.QUEUED}),
}
```

The two unusual edges are deliberate: in-flight states may return to `QUEUED` (crash recovery — on startup the runner requeues anything that was mid-pipeline and re-runs it from its persisted input), and terminal states may return to `QUEUED` (explicit re-runs). Job ids are SHA-256 prefixes of the submitted bytes, so resubmitting the same interview returns the existing job instead of paying for the work twice.

### Reports say when not to trust them

Aggregation is intentionally boring math — normalized weights, weighted means — because the interesting part is the distrust machinery around it. Answers under 50 words carry a `low` confidence badge, unanswered questions score `None` rather than dragging the average down, and every dimension scored 1–2 lands in a red-flags list with the model's own rationale attached. The demo fixture deliberately contains one weak answer, and the [sample report](examples/sample_report.html) shows the result: a 3.62 overall *and* six specific reasons to read further before deciding anything.

## Project structure

```
ai-interview-analyzer/
├── config/
│   └── rubric.yaml              # weighted dimensions with 1-5 behavioural anchors
├── examples/
│   ├── sample_report.html       # real `make demo` output, committed
│   └── sample_report.json
├── fixtures/
│   └── interview_transcript.json  # fictional ~13-min interview (86 segments)
├── scripts/
│   └── generate_fixture.py      # regenerates the fixture from dialogue
├── src/ai_interview_analyzer/
│   ├── api/                     # FastAPI app factory + routes
│   ├── diarize/                 # Diarizer protocol + turn-taking heuristic
│   ├── jobs/                    # state machine, SQLite store, asyncio runner
│   ├── llm/                     # LLMClient protocol, OpenAI client, FakeLLM
│   ├── report/                  # Jinja2 renderer + template
│   ├── scoring/                 # concurrency-bounded scoring + aggregation
│   ├── transcribe/              # Transcriber protocol, Whisper API/local, fake
│   ├── models.py                # strict pydantic domain models
│   ├── pipeline.py              # the end-to-end orchestration
│   ├── qa.py                    # question/answer pairing
│   ├── roles.py                 # interviewer/candidate inference
│   └── rubric.py                # rubric loading + weight normalization
└── tests/                       # 92 offline tests
```

## Testing

```bash
make test    # pytest -q — 92 tests, no network, no keys, no services
```

- **Diarization** — synthetic segment timings prove each hand-off rule (long gap, post-question short gap, continuation) and turn merging.
- **Q&A pairing** — follow-ups, acknowledgements, interviewer commentary, pre-question small talk, and unanswered tails each have a dedicated case.
- **Aggregation** — weighted-mean math, weight normalization, rubric-coverage rejection, confidence thresholds, and red-flag collection.
- **Jobs** — every legal and illegal state transition, persistence across store reopen, idempotent resubmission, failure capture, re-runs, and crash-recovery resume.
- **Reports & API** — end-to-end pipeline runs (including the bundled fixture), HTML escaping of transcript content, JSON round-tripping, and the full submit → poll → fetch lifecycle over the real ASGI app.

The offline philosophy is structural, not aspirational: the only implementations capable of network I/O (`OpenAIClient`, `OpenAIWhisperTranscriber`) are never constructed in tests, and the fakes are deterministic by design, so failures reproduce exactly.

## Roadmap

- pyannote.audio adapter behind the existing `Diarizer` protocol (the `[pyannote]` extra is reserved; the seam already passes the audio path through).
- Word-level timestamp alignment so evidence quotes deep-link to audio offsets.
- Rubric calibration mode: score a panel's past interviews and report inter-rubric agreement.
- Multi-interviewer support (panel interviews) in role inference and Q&A pairing.
- SSE job-progress streaming alongside polling.

## License

[MIT](LICENSE) © 2026 John Rhed Atienza
