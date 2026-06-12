"""Command-line interface: ``demo`` (offline pipeline run) and ``serve`` (API)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .diarize import TurnTakingDiarizer
from .llm import FakeLLM
from .models import Transcript
from .pipeline import InterviewPipeline, TranscriptInput
from .report import ReportRenderer
from .rubric import load_rubric
from .transcribe import FakeTranscriber


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interview-analyzer",
        description="Diarized transcripts, rubric-scored answers, hiring reports.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser(
        "demo",
        help="run the full pipeline offline on a transcript JSON (no keys, no network)",
    )
    demo.add_argument(
        "--transcript",
        type=Path,
        default=Path("fixtures/interview_transcript.json"),
        help="transcript JSON to analyze",
    )
    demo.add_argument(
        "--rubric", type=Path, default=Path("config/rubric.yaml"), help="rubric YAML"
    )
    demo.add_argument(
        "--out", type=Path, default=Path("artifacts/demo"), help="output directory"
    )

    serve = commands.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


async def _demo(transcript_path: Path, rubric_path: Path, out_dir: Path) -> int:
    transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    pipeline = InterviewPipeline(
        transcriber=FakeTranscriber(),
        diarizer=TurnTakingDiarizer(),
        llm=FakeLLM(),
        rubric=load_rubric(rubric_path),
        renderer=ReportRenderer(),
    )
    result = await pipeline.run(TranscriptInput(transcript=transcript))
    report = result.report

    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "report.html"
    json_path = out_dir / "report.json"
    html_path.write_text(result.html, encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    overall = f"{report.overall_score:.2f} / 5" if report.overall_score is not None else "n/a"
    print("AI Interview Analyzer — offline demo")
    print(f"Transcript    : {transcript_path} ({report.duration:.0f}s, "
          f"{len(transcript.segments)} segments)")
    print(f"Roles         : interviewer={report.roles.interviewer} "
          f"candidate={report.roles.candidate} "
          f"({report.roles.method}, confidence {report.roles.confidence:.2f})")
    print(f"Questions     : {report.answered_questions}/{report.total_questions} answered")
    print(f"Overall score : {overall}")
    print(f"Red flags     : {len(report.red_flags)}")
    for flag in report.red_flags:
        where = f" (Q{flag.question_index + 1})" if flag.question_index is not None else ""
        print(f"  - {flag.kind}{where}: {flag.detail}")
    print(f"HTML report   : {html_path}")
    print(f"JSON report   : {json_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "demo":
        return asyncio.run(_demo(args.transcript, args.rubric, args.out))
    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0
    raise AssertionError(f"unhandled command: {args.command}")  # pragma: no cover
