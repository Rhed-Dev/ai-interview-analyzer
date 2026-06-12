"""HTTP routes: submit interviews, poll jobs, fetch reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, cast

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from ..errors import InvalidTransitionError, JobNotFoundError
from ..jobs import JobRunner, JobStatus
from ..jobs.store import JobRecord, JobStore
from ..models import StrictModel, Transcript

router = APIRouter()

_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}
_MAX_AUDIO_BYTES = 200 * 1024 * 1024


class JobView(StrictModel):
    """Public job representation."""

    id: str
    status: JobStatus
    input_kind: str
    created_at: str
    updated_at: str
    stage_timings: dict[str, float]
    error: str | None
    report_html: str | None
    report_json: str | None

    @classmethod
    def from_record(cls, record: JobRecord) -> JobView:
        done = record.status is JobStatus.DONE
        return cls(
            id=record.id,
            status=record.status,
            input_kind=record.input_kind,
            created_at=record.created_at,
            updated_at=record.updated_at,
            stage_timings=record.stage_timings,
            error=record.error,
            report_html=f"/interviews/{record.id}/report.html" if done else None,
            report_json=f"/interviews/{record.id}/report.json" if done else None,
        )


class SubmitResponse(StrictModel):
    """Returned for new and deduplicated submissions alike."""

    id: str
    status: JobStatus
    created: bool


def _runner(request: Request) -> JobRunner:
    return cast(JobRunner, request.app.state.runner)


def _store(request: Request) -> JobStore:
    return cast(JobStore, request.app.state.store)


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/interviews", status_code=202)
async def submit_transcript(transcript: Transcript, request: Request) -> SubmitResponse:
    """Submit a transcript JSON directly (skips transcription — ideal offline)."""
    record, created = await _runner(request).submit_transcript(transcript)
    return SubmitResponse(id=record.id, status=record.status, created=created)


@router.post("/interviews/audio", status_code=202)
async def submit_audio(
    request: Request, file: Annotated[UploadFile, File(description="Interview recording")]
) -> SubmitResponse:
    """Upload an audio recording for the full transcribe-first pipeline."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _AUDIO_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported audio format {suffix or '(none)'}; "
            f"expected one of {sorted(_AUDIO_SUFFIXES)}",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="uploaded file is empty")
    if len(content) > _MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="uploaded file exceeds 200 MB")
    record, created = await _runner(request).submit_audio(content, suffix=suffix)
    return SubmitResponse(id=record.id, status=record.status, created=created)


@router.get("/interviews/{job_id}")
async def get_job(job_id: str, request: Request) -> JobView:
    record = await _store(request).get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown job id: {job_id}")
    return JobView.from_record(record)


@router.post("/interviews/{job_id}/rerun", status_code=202)
async def rerun_job(job_id: str, request: Request) -> SubmitResponse:
    """Re-run a DONE or FAILED job from its persisted input."""
    try:
        record = await _runner(request).rerun(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(
            status_code=409, detail=f"job {job_id} is still in progress: {exc}"
        ) from exc
    return SubmitResponse(id=record.id, status=record.status, created=False)


async def _report_path(request: Request, job_id: str, *, html: bool) -> Path:
    record = await _store(request).get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown job id: {job_id}")
    if record.status is not JobStatus.DONE:
        raise HTTPException(
            status_code=409, detail=f"job {job_id} is {record.status.value}, not done"
        )
    path = record.report_html_path if html else record.report_json_path
    if path is None or not Path(path).exists():
        raise HTTPException(status_code=404, detail="report file missing from artifacts")
    return Path(path)


@router.get("/interviews/{job_id}/report.html", response_class=HTMLResponse)
async def get_report_html(job_id: str, request: Request) -> HTMLResponse:
    path = await _report_path(request, job_id, html=True)
    return HTMLResponse(path.read_text(encoding="utf-8"))


@router.get("/interviews/{job_id}/report.json")
async def get_report_json(job_id: str, request: Request) -> JSONResponse:
    path = await _report_path(request, job_id, html=False)
    return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))
