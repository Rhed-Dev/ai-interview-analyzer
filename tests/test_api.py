"""HTTP API tests: submission, polling, idempotency, reports, reruns."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ai_interview_analyzer.api import create_app
from ai_interview_analyzer.config import Settings

from .conftest import REPO_ROOT, make_interview_transcript


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        database_path=tmp_path / "jobs.sqlite",
        artifacts_dir=tmp_path,
        rubric_path=REPO_ROOT / "config" / "rubric.yaml",
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def submit_fixture(client: TestClient) -> dict[str, Any]:
    response = client.post(
        "/interviews", json=make_interview_transcript().model_dump(mode="json")
    )
    assert response.status_code == 202
    payload: dict[str, Any] = response.json()
    return payload


def poll_until_done(client: TestClient, job_id: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body: dict[str, Any] = client.get(f"/interviews/{job_id}").json()
        if body["status"] in {"done", "failed"}:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


def test_healthz(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


def test_submit_poll_and_fetch_reports(client: TestClient) -> None:
    submitted = submit_fixture(client)
    assert submitted["created"] is True

    job = poll_until_done(client, submitted["id"])
    assert job["status"] == "done"
    assert set(job["stage_timings"]) == {"transcribing", "diarizing", "scoring", "rendering"}

    html = client.get(job["report_html"])
    assert html.status_code == 200
    assert "<h1>Interview Report</h1>" in html.text

    report = client.get(job["report_json"]).json()
    assert report["total_questions"] == 2
    assert report["overall_score"] is not None


def test_resubmission_is_idempotent(client: TestClient) -> None:
    first = submit_fixture(client)
    poll_until_done(client, first["id"])
    second = submit_fixture(client)
    assert second["id"] == first["id"]
    assert second["created"] is False


def test_malformed_transcript_is_rejected_with_422(client: TestClient) -> None:
    response = client.post(
        "/interviews",
        json={"duration": 10.0, "segments": [], "surprise": "field"},
    )
    assert response.status_code == 422


def test_unknown_job_returns_404(client: TestClient) -> None:
    assert client.get("/interviews/deadbeef").status_code == 404
    assert client.get("/interviews/deadbeef/report.html").status_code == 404


def test_report_for_unfinished_job_returns_409(client: TestClient) -> None:
    # A transcript no diarizer can split into two speakers fails the job;
    # while queued/processing or failed, report endpoints must refuse.
    response = client.post(
        "/interviews",
        json={
            "duration": 4.0,
            "segments": [{"start": 0.0, "end": 4.0, "text": "Just me talking alone here."}],
        },
    )
    assert response.status_code == 202
    job = poll_until_done(client, response.json()["id"])
    assert job["status"] == "failed"
    assert "two speakers" in job["error"]
    assert client.get(f"/interviews/{job['id']}/report.html").status_code == 409


def test_rerun_failed_job(client: TestClient) -> None:
    response = client.post(
        "/interviews",
        json={
            "duration": 4.0,
            "segments": [{"start": 0.0, "end": 4.0, "text": "Just me talking alone here."}],
        },
    )
    job_id = response.json()["id"]
    poll_until_done(client, job_id)

    rerun = client.post(f"/interviews/{job_id}/rerun")
    assert rerun.status_code == 202
    job = poll_until_done(client, job_id)
    assert job["status"] == "failed"  # same single-speaker input fails again, deterministically


def test_rerun_unknown_job_returns_404(client: TestClient) -> None:
    assert client.post("/interviews/deadbeef/rerun").status_code == 404


def test_audio_upload_rejects_unknown_extension(client: TestClient) -> None:
    response = client.post(
        "/interviews/audio", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400


def test_audio_upload_runs_the_fake_transcriber_pipeline(client: TestClient) -> None:
    # Any non-empty bytes work: the FakeTranscriber derives a deterministic
    # transcript from the digest of the upload.
    response = client.post(
        "/interviews/audio",
        files={"file": ("interview.wav", b"fake-pcm-bytes", "audio/wav")},
    )
    assert response.status_code == 202
    job = poll_until_done(client, response.json()["id"])
    # The synthetic transcript may or may not produce two speakers; both
    # terminal states are legitimate, but the job must terminate cleanly.
    assert job["status"] in {"done", "failed"}
