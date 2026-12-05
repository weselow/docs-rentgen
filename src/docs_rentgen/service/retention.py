"""Expire finished jobs and remove unowned files from the job directory."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

from docs_rentgen.service.jobs import JobRunning, log

INTERVAL = 3600  # seconds between retention passes


def instant(value):
    """Read the UTC timestamps stored by Jobs."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def expired(job, at):
    """Whether the stored result deadline has passed in UTC."""
    return bool(job["result_until"] and instant(job["result_until"]) <= at)


def clean(settings, jobs, at=None):
    """Delete expired files, then old deleted records; keep each failure local."""
    at = at or datetime.now(timezone.utc)
    history_before = at - timedelta(days=settings.history_days)
    for job in jobs.list(("done", "failed", "deleted")):
        try:
            if job["state"] == "deleted":
                if job["deleted"] and instant(job["deleted"]) <= history_before:
                    jobs.purge(job["id"])
            elif job["result_until"] and instant(job["result_until"]) <= at:
                jobs.delete(job["id"])
        except (OSError, ValueError, JobRunning) as exc:
            log("retention_failed", job=job["id"], error=type(exc).__name__)


def _hourly(settings, jobs):
    """Run until the process exits; the service owns one daemon thread."""
    while True:
        threading.Event().wait(INTERVAL)
        try:
            clean(settings, jobs)
            jobs.sweep()
        except Exception as exc:
            log("retention_failed", error=type(exc).__name__)


def start(settings, jobs):
    """Remove crash tails at startup and schedule hourly passes."""
    if jobs is None:
        return None
    try:
        jobs.sweep(min_age_s=0)
        clean(settings, jobs)
    except Exception as exc:
        log("retention_failed", error=type(exc).__name__)
    threading.Thread(target=_hourly, args=(settings, jobs), daemon=True,
                     name="rentgen-retention").start()
    return None
