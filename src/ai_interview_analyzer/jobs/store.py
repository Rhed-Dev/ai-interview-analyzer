"""SQLite persistence for job state.

Single-file, zero-service persistence: every mutation runs as a
read-modify-write inside one connection on a worker thread
(``asyncio.to_thread``), and every status change passes through
:func:`validate_transition` before it is written.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from ..errors import JobNotFoundError
from ..models import StrictModel
from .state import TERMINAL_STATUSES, JobStatus, validate_transition

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    input_kind TEXT NOT NULL,
    input_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    stage_timings TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    report_json_path TEXT,
    report_html_path TEXT
)
"""


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobRecord(StrictModel):
    """A job row as seen by the runner and the API."""

    id: str
    status: JobStatus
    input_kind: Literal["transcript", "audio"]
    input_path: str
    created_at: str
    updated_at: str
    stage_timings: dict[str, float]
    error: str | None
    report_json_path: str | None
    report_html_path: str | None


class JobStore:
    """Thread-safe-enough SQLite store: one connection per operation."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as connection:
            connection.execute(_SCHEMA)

    # ------------------------------------------------------------------ plumbing

    async def _call[T](self, operation: Callable[[sqlite3.Connection], T]) -> T:
        def run() -> T:
            connection = sqlite3.connect(self._path)
            connection.row_factory = sqlite3.Row
            try:
                result = operation(connection)
                connection.commit()
                return result
            finally:
                connection.close()

        return await asyncio.to_thread(run)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=row["id"],
            status=JobStatus(row["status"]),
            input_kind=row["input_kind"],
            input_path=row["input_path"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            stage_timings=json.loads(row["stage_timings"]),
            error=row["error"],
            report_json_path=row["report_json_path"],
            report_html_path=row["report_html_path"],
        )

    @classmethod
    def _fetch(cls, connection: sqlite3.Connection, job_id: str) -> JobRecord:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(f"unknown job id: {job_id}")
        return cls._row_to_record(row)

    # ------------------------------------------------------------------ operations

    async def create(
        self, *, job_id: str, input_kind: Literal["transcript", "audio"], input_path: str
    ) -> JobRecord:
        def operation(connection: sqlite3.Connection) -> JobRecord:
            now = _utcnow()
            connection.execute(
                "INSERT INTO jobs (id, status, input_kind, input_path, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, JobStatus.QUEUED.value, input_kind, input_path, now, now),
            )
            return self._fetch(connection, job_id)

        return await self._call(operation)

    async def get(self, job_id: str) -> JobRecord | None:
        def operation(connection: sqlite3.Connection) -> JobRecord | None:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return None if row is None else self._row_to_record(row)

        return await self._call(operation)

    async def set_status(
        self, job_id: str, status: JobStatus, *, error: str | None = None
    ) -> JobRecord:
        def operation(connection: sqlite3.Connection) -> JobRecord:
            record = self._fetch(connection, job_id)
            validate_transition(record.status, status)
            connection.execute(
                "UPDATE jobs SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status.value, error, _utcnow(), job_id),
            )
            return self._fetch(connection, job_id)

        return await self._call(operation)

    async def set_timings(self, job_id: str, timings: dict[str, float]) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            self._fetch(connection, job_id)
            connection.execute(
                "UPDATE jobs SET stage_timings = ?, updated_at = ? WHERE id = ?",
                (json.dumps(timings), _utcnow(), job_id),
            )

        await self._call(operation)

    async def set_result(self, job_id: str, *, json_path: str, html_path: str) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            self._fetch(connection, job_id)
            connection.execute(
                "UPDATE jobs SET report_json_path = ?, report_html_path = ?, updated_at = ?"
                " WHERE id = ?",
                (json_path, html_path, _utcnow(), job_id),
            )

        await self._call(operation)

    async def reset_for_rerun(self, job_id: str) -> JobRecord:
        """Move a terminal job back to QUEUED with a clean slate."""

        def operation(connection: sqlite3.Connection) -> JobRecord:
            record = self._fetch(connection, job_id)
            validate_transition(record.status, JobStatus.QUEUED)
            connection.execute(
                "UPDATE jobs SET status = ?, error = NULL, stage_timings = '{}',"
                " report_json_path = NULL, report_html_path = NULL, updated_at = ? WHERE id = ?",
                (JobStatus.QUEUED.value, _utcnow(), job_id),
            )
            return self._fetch(connection, job_id)

        return await self._call(operation)

    async def reset_inflight(self) -> list[str]:
        """Crash recovery: requeue every non-terminal job, return ids to enqueue."""

        def operation(connection: sqlite3.Connection) -> list[str]:
            terminal = tuple(status.value for status in TERMINAL_STATUSES)
            placeholders = ",".join("?" * len(terminal))
            rows = connection.execute(
                f"SELECT id, status FROM jobs WHERE status NOT IN ({placeholders})",
                terminal,
            ).fetchall()
            requeued: list[str] = []
            for row in rows:
                current = JobStatus(row["status"])
                if current is not JobStatus.QUEUED:
                    validate_transition(current, JobStatus.QUEUED)
                    connection.execute(
                        "UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?",
                        (JobStatus.QUEUED.value, _utcnow(), row["id"]),
                    )
                requeued.append(row["id"])
            return requeued

        return await self._call(operation)
