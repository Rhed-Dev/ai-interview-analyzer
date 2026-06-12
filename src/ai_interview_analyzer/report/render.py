"""Render an :class:`InterviewReport` into a printable HTML page.

Rendering is template-only: every number is computed upstream, and the
renderer just precomputes a few presentation values (timeline geometry,
duration label) so the Jinja2 template stays free of arithmetic.
"""

from __future__ import annotations

from jinja2 import Environment, PackageLoader, select_autoescape

from ..models import InterviewReport


class ReportRenderer:
    """Jinja2-backed HTML renderer with autoescaping on."""

    def __init__(self) -> None:
        self._env = Environment(
            loader=PackageLoader("ai_interview_analyzer.report"),
            autoescape=select_autoescape(["html", "j2"]),
        )

    def render(self, report: InterviewReport) -> str:
        template = self._env.get_template("report.html.j2")
        labels = {dimension.key: dimension.label for dimension in report.rubric.dimensions}
        return template.render(
            report=report,
            labels=labels,
            timeline=_timeline(report),
            duration_label=_duration_label(report.duration),
        )


def _timeline(report: InterviewReport) -> list[dict[str, str]]:
    total = report.duration if report.duration > 0 else 1.0
    spans: list[dict[str, str]] = []
    for turn in report.turns:
        left = max(0.0, min(100.0, turn.start / total * 100))
        width = max(0.15, min(100.0 - left, (turn.end - turn.start) / total * 100))
        spans.append(
            {
                "left": f"{left:.2f}",
                "width": f"{width:.2f}",
                "role": turn.role,
                "title": f"{turn.speaker} ({turn.role}) {turn.start:.0f}s-{turn.end:.0f}s",
            }
        )
    return spans


def _duration_label(duration: float) -> str:
    minutes, seconds = divmod(int(duration), 60)
    return f"{minutes}m {seconds:02d}s"
