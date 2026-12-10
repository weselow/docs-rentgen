"""Job list in SQLite on the volume and the two background workers of the service: the heavy
one runs jobs that need MinerU on a GPU, the light one jobs of drawings and office files
(light()): office files go to MinerU with no card visible.

Layout on the volume (SERVICE.md): <data>/jobs.sqlite and <data>/jobs/<id>/ with in/f0.pdf…
(ASCII names; the real ones live only in the database and in the result), work/ (MinerU zips),
out/ (one folder per file) and, once done, result.zip only.

One process owns a data folder. A Jobs instance stamps the jobs its workers take with its own
owner token (one for both lanes): recover() touches only running jobs of other (dead) owners, and a worker whose job
was recovered meanwhile cannot finish or fail it any more.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from docs_rentgen import core
from docs_rentgen.service import engines as engine_module

STATES = ("queued", "running", "done", "failed", "deleted")
TIERS = ("basic", "standard", "advanced")
TEXT_OCR = ("paddle-vl", "rapidocr")
ATTEMPTS = 2  # a job a restart caught twice is failed, not queued again
MESSAGE_MAX = 300  # chars of a GPU-check error text in a log line
DETAIL_MAX = 1200  # chars of an exception text in a stderr WARNING (room for MinerU's tail)
MESSAGES = {  # the only text of a failed job's message: one fixed phrase per error code
    "no_free_gpu": "Свободной видеокарты не нашлось за отведённое время",
    "parse_failed": "Не удалось разобрать документ",
    "timeout": "Задание не уложилось в отведённое время",
    "result_failed": "Не удалось записать результат на диск",
    "restarted": "Сервис перезапустился во время задания",
}
JOB_ID = re.compile(r"[0-9a-f]{32}")  # secrets.token_hex(16)
STAMP = "%Y-%m-%dT%H:%M:%SZ"  # created, started and the other times of a job: UTC, whole seconds
SWEEP_AGE = 3600  # s; a folder without a record younger than this may be a submit in progress
BAD_NAME = re.compile(r"[\\/\x00-\x1f\x7f]")  # path separators and control characters
LIGHT = core.DRAWINGS | core.OFFICE  # need no GPU: MinerU reads office files the same without one (uax.3)
PROGRESS_S = 2  # s between progress writes of a job; a new stage or file is written at once
ADDED = ("box", "progress")  # TEXT columns a database made before them gets by ALTER TABLE
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,  -- queue order
    id TEXT NOT NULL UNIQUE,
    client TEXT NOT NULL,
    state TEXT NOT NULL,
    tier TEXT NOT NULL,
    text_ocr TEXT NOT NULL,
    box TEXT,                               -- JSON [x0, y0, x1, y1] of a drawing's model, or NULL
    files TEXT NOT NULL,                    -- JSON [{name, path, pages, blocks, doubts}]
    steps TEXT NOT NULL DEFAULT '{}',       -- JSON {wait_s, mineru_s, blocks_s, merge_s, run_s}
    progress TEXT,                          -- JSON progress of a running job (core.Progress keys, at), or NULL
    error TEXT,
    message TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    owner TEXT,
    gpu_since REAL,                         -- unix time of the first GPU check for this job
    created TEXT NOT NULL,
    started TEXT,
    finished TEXT,
    result_until TEXT,
    deleted TEXT
)"""


class QueueFull(Exception):
    """RENTGEN_MAX_QUEUE jobs are already waiting."""


class JobRunning(Exception):
    """A running job cannot be deleted."""


class JobTimeout(Exception):
    """The job ran past RENTGEN_JOB_TIMEOUT."""


class ResultError(Exception):
    """The result zip could not be written (disk full, no rights)."""


def log(event, **fields):
    """One JSON line per event on stdout; never keys, file names or document text."""
    print(json.dumps({"ts": iso(now()), "event": event, **fields}, ensure_ascii=False), flush=True)


def now():
    return datetime.now(timezone.utc)


def iso(moment):
    return moment.strftime(STAMP)


def unix(stamp):
    """An ISO time of iso() as unix time."""
    return datetime.strptime(stamp, STAMP).replace(tzinfo=timezone.utc).timestamp()


def check_files(files):
    """files: [(real name, path or bytes)]; the API checks first, this is the last guard."""
    if not files:
        raise ValueError("no files")
    names = [name for name, _ in files]
    for name in names:
        if (BAD_NAME.search(name) or name in ("", ".", "..") or ".." in name
                or Path(name).suffix.lower() not in core.SOURCES):
            raise ValueError("bad file name or extension")
    stems = [Path(name).stem for name in names]
    if len(set(stems)) != len(stems):
        raise ValueError("file names must differ without extension")


def write_zip(src, dst):
    """Zip the folder src into dst through dst.tmp and a rename: dst is whole or absent."""
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(Path(src).rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(src).as_posix())
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def drop(*paths):
    """Remove files and folders; a failure is logged and sweep() takes the rest later."""
    for path in paths:
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except OSError as exc:
            log("drop_failed", path=path.name, error=type(exc).__name__)


def detail(exc):
    """What stderr gets about a failed job: the exception type and, for the errors of external
    commands (RuntimeError) and of the disk (OSError.strerror), a few chars of the text. Never
    the text of other exceptions: it may quote the document. The client gets MESSAGES only."""
    cause = exc.__cause__ if isinstance(exc, ResultError) else exc
    if isinstance(cause, OSError):
        text = cause.strerror or ""
    else:
        text = str(cause) if isinstance(cause, RuntimeError) else ""
    return f"{type(cause).__name__}: {text}"[:DETAIL_MAX] if text else type(cause).__name__


def place(src, dst):
    """An upload into the job folder: bytes (MCP) are written, a temporary file is moved."""
    if isinstance(src, (bytes, bytearray)):
        dst.write_bytes(src)
    else:
        shutil.move(str(src), dst)


def count_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def unpack(row):
    """A database row with its JSON columns read."""
    job = dict(row)
    job["files"], job["steps"] = json.loads(job["files"]), json.loads(job["steps"])
    job["box"] = json.loads(job["box"]) if job["box"] else None
    job["progress"] = json.loads(job["progress"]) if job["progress"] else None
    return job


def public(job, position):
    """A job as the API, dashboard and MCP see it: no disk names, no owner."""
    keys = ("id", "client", "state", "created", "started", "finished", "tier", "text_ocr",
            "box", "error", "message", "result_until", "deleted", "attempts", "steps")
    files = [{k: f.get(k) for k in ("name", "pages", "blocks", "doubts")} for f in job["files"]]
    progress = job["progress"] if job["state"] == "running" else None  # an old row may keep a tail
    return {**{k: job[k] for k in keys}, "lane": lane(job), "position": position, "files": files,
            "progress": progress}


def light(job):
    """Whether every file of the job is of a LIGHT kind: the light worker's job, not the heavy's.
    The path on disk has the suffix in lower case (submit)."""
    return all(Path(f["path"]).suffix in LIGHT for f in job["files"])


def lane(job):
    """'light' or 'heavy': the worker, and so the queue, the job waits for."""
    return "light" if light(job) else "heavy"


def ends(hours):
    """finished and result_until of a job that ends now."""
    t = now()
    return {"finished": iso(t), "result_until": iso(t + timedelta(hours=hours))}


def recovery(job, folder, hours):
    """What a restart makes of a running job: (new columns, tails to drop; None: the folder).
    A whole result.zip (renamed, state not yet written) -> done; inputs still there and the
    first time -> queued; else failed 'restarted'."""
    inputs = all((folder / "in" / f["path"]).is_file() for f in job["files"])
    if (folder / "result.zip").is_file():
        return {"state": "done", "progress": None, **ends(hours)}, ("in", "work", "out", "result.zip.tmp")
    if inputs and job["attempts"] < ATTEMPTS:
        return ({"state": "queued", "owner": None, "started": None, "gpu_since": None, "progress": None},
                ("work", "out", "result.zip.tmp"))
    return {"state": "failed", "error": "restarted", "message": MESSAGES["restarted"],
            "progress": None, **ends(hours)}, None


class Jobs:
    """The job list: every read and delete of jobs for api, retention, dashboard and mcp, and
    the state changes of the worker. One SQLite connection shared by all threads under a lock."""

    def __init__(self, data, result_hours=24, max_queue=50):
        self.root = Path(data) / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.result_hours, self.max_queue = result_hours, max_queue
        self.owner = secrets.token_hex(8)  # stamps the jobs this process's worker takes
        self.workers = {}  # lane ("light" / "heavy") -> its one Worker of this list
        self._lock = threading.Lock()
        self._db = sqlite3.connect(Path(data) / "jobs.sqlite", timeout=30,
                                   isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(SCHEMA)
        self._migrate()

    def _migrate(self):
        """A database made before the ADDED columns gets them (ALTER TABLE; old jobs have NULL)."""
        have = {r["name"] for r in self._db.execute("PRAGMA table_info(jobs)")}
        for name in ADDED:
            if name not in have:
                self._db.execute(f"ALTER TABLE jobs ADD COLUMN {name} TEXT")

    def close(self):
        with self._lock:
            self._db.close()

    def dir(self, job_id):
        return self.root / job_id

    def _all(self, query, *args):
        with self._lock:
            return self._db.execute(query, args).fetchall()

    def _update(self, job_id, cols, where, *args):
        """UPDATE one job when where holds; True when it changed. cols are names from code."""
        sets = ", ".join(f"{name} = ?" for name in cols)
        with self._lock:
            cur = self._db.execute(f"UPDATE jobs SET {sets} WHERE id = ? AND {where}",
                                   (*cols.values(), job_id, *args))
            return cur.rowcount > 0

    # --- for the API and MCP ---------------------------------------------------------

    def submit(self, client, files, tier="advanced", text_ocr="paddle-vl", box=None):
        """files: [(real name, temporary path or bytes)]. box: [x0, y0, x1, y1] of a drawing's
        model, or None. Returns the job id."""
        check_files(files)
        if tier not in TIERS or text_ocr not in TEXT_OCR:
            raise ValueError("bad tier or text_ocr")
        if box is not None:
            box = core.parse_box(" ".join(map(str, box)))  # the last guard: ValueError
        if self._all("SELECT COUNT(*) FROM jobs WHERE state = 'queued'")[0][0] >= self.max_queue:
            raise QueueFull()
        job_id = secrets.token_hex(16)
        stored = [{"name": name, "path": f"f{i}{Path(name).suffix.lower()}"}
                  for i, (name, _) in enumerate(files)]
        try:
            (self.dir(job_id) / "in").mkdir(parents=True)
            for f, (_, src) in zip(stored, files):
                place(src, self.dir(job_id) / "in" / f["path"])
            self._insert(job_id, client, stored, tier, text_ocr, box)
        except BaseException:
            drop(self.dir(job_id))
            raise
        for worker in list(self.workers.values()):  # each its own signal: none clears another's
            worker.wake.set()
        log("job_queued", job=job_id, client=client, state="queued", files=len(files))
        return job_id

    def _insert(self, job_id, client, stored, tier, text_ocr, box):
        with self._lock:  # the count again: another submit may have filled the queue meanwhile
            if self._db.execute("SELECT COUNT(*) FROM jobs WHERE state = 'queued'"
                                ).fetchone()[0] >= self.max_queue:
                raise QueueFull()
            self._db.execute("INSERT INTO jobs (id, client, state, tier, text_ocr, box, files, created)"
                             " VALUES (?, ?, 'queued', ?, ?, ?, ?, ?)",
                             (job_id, client, tier, text_ocr, json.dumps(box) if box else None,
                              json.dumps(stored), iso(now())))

    def get(self, job_id):
        """The job as GET /jobs/{id} shows it, or None. Clients are filtered by the caller."""
        if not JOB_ID.fullmatch(job_id or ""):
            return None
        rows = self._all("SELECT * FROM jobs WHERE id = ?", job_id)
        if not rows:
            return None
        job = unpack(rows[0])
        position = None
        if job["state"] == "queued":  # the place among the queued jobs of its own lane
            ahead = self._all("SELECT files FROM jobs WHERE state = 'queued' AND seq <= ?", job["seq"])
            position = sum(lane({"files": json.loads(r["files"])}) == lane(job) for r in ahead)
        return public(job, position)

    def list(self, states=None, client=None):
        """Jobs in queue order, with their place in the queue of their lane (all clients)."""
        result, positions = [], {"heavy": 0, "light": 0}
        for row in self._all("SELECT * FROM jobs ORDER BY seq"):
            job = unpack(row)
            queued = job["state"] == "queued"
            positions[lane(job)] += queued
            if (states and job["state"] not in states) or (client and job["client"] != client):
                continue
            result.append(public(job, positions[lane(job)] if queued else None))
        return result

    def lanes(self):
        """Whether each lane has a running job: {"heavy": bool, "light": bool}."""
        running = {lane({"files": json.loads(r["files"])})
                   for r in self._all("SELECT files FROM jobs WHERE state = 'running'")}
        return {name: name in running for name in ("heavy", "light")}

    def result_path(self, job_id):
        """The result zip of a done job, or None."""
        job = self.get(job_id)
        path = self.dir(job_id) / "result.zip" if job else None
        return path if job and job["state"] == "done" and path.is_file() else None

    # --- for the API, retention and the dashboard ------------------------------------

    def delete(self, job_id):
        """Remove a job's files: 'deleted', or None for an unknown job; JobRunning if running."""
        if not JOB_ID.fullmatch(job_id or ""):
            return None
        with self._lock:
            row = self._db.execute("SELECT state, client FROM jobs WHERE id = ?",
                                   (job_id,)).fetchone()
            if row is None:
                return None
            if row["state"] == "running":
                raise JobRunning()
            self._db.execute("UPDATE jobs SET state = 'deleted', deleted = COALESCE(deleted, ?)"
                             " WHERE id = ?", (iso(now()), job_id))
        drop(self.dir(job_id))
        if row["state"] != "deleted":
            log("job_deleted", job=job_id, client=row["client"], state="deleted", was=row["state"])
        return "deleted"

    def purge(self, job_id):
        """Erase the record of a deleted job (RENTGEN_HISTORY_DAYS)."""
        with self._lock:
            cur = self._db.execute("DELETE FROM jobs WHERE id = ? AND state = 'deleted'", (job_id,))
            return cur.rowcount > 0

    def sweep(self, min_age_s=SWEEP_AGE):
        """Folders no live job owns: tails of a crash or of a failed delete."""
        states = {row["id"]: row["state"] for row in self._all("SELECT id, state FROM jobs")}
        for path in self.root.iterdir():
            state = states.get(path.name)
            if state in ("queued", "running"):
                continue
            if state == "done":
                drop(path / "in", path / "work", path / "out", path / "result.zip.tmp")
            elif state or time.time_ns() - path.stat().st_mtime_ns >= min_age_s * 10 ** 9:  # whole ns: float seconds of a new folder may lie a tick ahead
                drop(path)

    # --- for the worker --------------------------------------------------------------

    def next_queued(self, light_lane=False):
        """The oldest queued job of a lane: of drawings and office files alone for the light one,
        any other for the heavy one. Picked in Python: the queue holds at most max_queue jobs."""
        for row in self._all("SELECT * FROM jobs WHERE state = 'queued' ORDER BY seq"):
            job = unpack(row)
            if light(job) == light_lane:
                return job
        return None

    def gpu_wait(self, job_id):
        """When the GPU wait of a queued job began (unix time); None if it is not queued."""
        self._update(job_id, {"gpu_since": time.time()}, "state = 'queued' AND gpu_since IS NULL")
        rows = self._all("SELECT gpu_since FROM jobs WHERE id = ? AND state = 'queued'", job_id)
        return rows[0][0] if rows else None

    def claim(self, job_id, steps):
        """queued -> running for this owner; False when the job is gone or taken."""
        with self._lock:
            cur = self._db.execute(
                "UPDATE jobs SET state = 'running', started = ?, owner = ?, steps = ?, progress = NULL,"
                " attempts = attempts + 1 WHERE id = ? AND state = 'queued'",
                (iso(now()), self.owner, json.dumps(steps), job_id))
            return cur.rowcount > 0

    def save(self, job_id, files, steps):
        """Counts and step times of a running job, kept before its zip is written."""
        return self._update(job_id, {"files": json.dumps(files), "steps": json.dumps(steps)},
                            "state = 'running' AND owner = ?", self.owner)

    def progress(self, job_id, data):
        """The progress of an own running job (core.Progress keys) with the time it was written."""
        return self._update(job_id, {"progress": json.dumps({**data, "at": iso(now())}, ensure_ascii=False)},
                            "state = 'running' AND owner = ?", self.owner)

    def drop_inputs(self, job_id):
        drop(self.dir(job_id) / "in", self.dir(job_id) / "work")

    def finish(self, job_id, files, steps):
        cols = {"state": "done", "files": json.dumps(files), "steps": json.dumps(steps),
                "progress": None, **ends(self.result_hours)}
        done = self._update(job_id, cols, "state = 'running' AND owner = ?", self.owner)
        if done:
            drop(self.dir(job_id) / "out")
        return done

    def fail(self, job_id, code, message, steps, files=None):
        """A queued or own running job -> failed; its folder goes, there is no result."""
        cols = {"state": "failed", "error": code, "message": message,
                "steps": json.dumps(steps), "progress": None, **ends(self.result_hours)}
        if files is not None:
            cols["files"] = json.dumps(files)
        failed = self._update(job_id, cols,
                              "(state = 'queued' OR (state = 'running' AND owner = ?))", self.owner)
        if failed:
            drop(self.dir(job_id))
        return failed

    def recover(self):
        """Running jobs of a dead worker (a restart) by recovery(); their tails go."""
        rows = self._all("SELECT * FROM jobs WHERE state = 'running'"
                         " AND (owner IS NULL OR owner != ?)", self.owner)
        for row in rows:
            self._recover(unpack(row))

    def _recover(self, job):
        folder = self.dir(job["id"])
        cols, tails = recovery(job, folder, self.result_hours)
        if not self._update(job["id"], cols, "state = 'running' AND owner IS ?", job["owner"]):
            return  # another process recovered it first
        drop(*(folder / t for t in tails) if tails else (folder,))
        log("job_recovered", job=job["id"], client=job["client"], state=cols["state"],
            attempts=job["attempts"])


def places(pairs, paths):
    """MinerULog's files: each path given to MinerU with its place among all files of the job
    (drawings too) and its real name, as core.Progress tells them."""
    told = {Path(path): {"file": i + 1, "files": len(pairs), "name": name}
            for i, (path, name) in enumerate(pairs)}
    return [(path, told[Path(path)]) for path in paths]


class Throttle:
    """The progress(dict) the worker hands to core.rentgen and to MinerU's output reader
    (engines.MinerULog): written to the job at most every PROGRESS_S, a new stage, file or page
    count at once (a short stage would be lost, and so would the pages of a file MinerU starts
    right after telling the file). Called from the
    Ollama pool's threads too, under the reader's lock: it is quick and never raises. The first
    failed write is logged and the job writes no more progress; the job itself goes on."""

    def __init__(self, jobs, job_id, clock=time.monotonic):
        self.jobs, self.job_id, self.clock = jobs, job_id, clock
        self._lock = threading.Lock()
        self._last = None  # (stage, file, pages, monotonic time) of the last write
        self._broken = False

    def __call__(self, data):
        with self._lock:  # one write at a time: an older one never overwrites a newer
            if self._broken or not self._due(data):
                return
            try:
                self.jobs.progress(self.job_id, data)
            except Exception as exc:  # never into core: read_blocks catches RuntimeError only
                self._broken = True  # under the lock: a waiting call sees it, no second write
                log("progress_failed", job=self.job_id, error=type(exc).__name__)

    def _due(self, data):
        at, last = self.clock(), self._last
        key = (data.get("stage"), data.get("file"), data.get("pages"))
        if last and key == last[:3] and at - last[3] < PROGRESS_S:
            return False
        self._last = (*key, at)
        return True


@dataclass
class WorkerSettings:
    """What __main__ reads from the environment for the worker."""
    gpus: set[int] | None = None  # RENTGEN_GPUS; None: all
    min_free_mib: int = 8000  # RENTGEN_MIN_FREE_MIB
    job_timeout: float = 3600  # RENTGEN_JOB_TIMEOUT, s
    gpu_wait: float = 21600  # RENTGEN_GPU_WAIT, s
    poll_s: float = 30  # between GPU checks and idle looks at the queue
    dpi: int = 240


@dataclass
class Engines:
    """What the worker calls; tests put fakes here."""
    ocr: Any  # core.OCR(): RapidOCR
    vl: Any = None  # engines.OllamaVL; None: RapidOCR only
    free_gpu: Callable = engine_module.free_gpu
    parse: Callable = engine_module.mineru_parse
    dwg_to_dxf: Callable = engine_module.dwg_to_dxf  # LibreDWG: (path, folder, timeout) -> DXF path


class Worker:
    """A background worker of one lane: one job at a time, in the queue order of its lane. The
    heavy lane waits for a free GPU before each job; the light lane (light()) never looks."""

    def __init__(self, jobs, engines, settings=None, light=False):
        self.jobs, self.engines = jobs, engines
        self.settings = settings or WorkerSettings()
        self.light, self.lane = light, "light" if light else "heavy"
        self.wake = threading.Event()  # set on submit: the worker need not sleep out its poll
        self._stop = threading.Event()
        self._thread = None
        self._unsettled = None  # the last write of a job the database refused: (write, event, fields)

    def start(self):
        """Recover what a restart left running, then work in a daemon thread. recover() leaves
        the jobs of this process alone, so the second lane's start does no harm."""
        if self.jobs.workers.setdefault(self.lane, self) is not self:
            raise RuntimeError(f"this job list already has a {self.lane} worker")
        self.jobs.recover()
        self._thread = threading.Thread(target=self.run, name=f"rentgen-worker-{self.lane}",
                                        daemon=True)
        self._thread.start()

    def stop(self, timeout=None):
        """Stop between jobs; a job under way runs to its end."""
        self._stop.set()
        self.wake.set()
        self.join(timeout)

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def run(self):
        log("worker_started", lane=self.lane)
        while not self._stop.is_set():
            self.wake.clear()
            try:
                busy = self.step()
            except Exception as exc:  # e.g. the database: the worker must outlive it
                log("worker_error", error=type(exc).__name__)
                busy = False
            if not busy:
                self.wake.wait(self.settings.poll_s)
        log("worker_stopped", lane=self.lane)

    def step(self):
        """One look at the queue. True when a job ended (done or failed); False when there was
        nothing to run or the oldest job waits for a free GPU (heavy lane only)."""
        if self._unsettled:
            write, event, fields = self._unsettled
            self._unsettled = None
            self._settle(write, event, **fields)
            if self._unsettled:
                return False  # the database still refuses: no new job before this one is settled
        job = self.jobs.next_queued(self.light)
        if not job:
            return False
        if self.light:
            return self._start(job, None)  # drawings and office files: no GPU to wait for
        since = self.jobs.gpu_wait(job["id"])
        if not since:
            return False  # the job was deleted meanwhile
        gpu = self._free_gpu()
        gpu_waited = time.time() - since  # RENTGEN_GPU_WAIT counts from the first GPU check only
        if gpu is None and gpu_waited <= self.settings.gpu_wait:
            return False
        if gpu is None:
            waited = time.time() - unix(job["created"])
            if self.jobs.fail(job["id"], "no_free_gpu", MESSAGES["no_free_gpu"],
                              {"wait_s": int(waited)}):
                log("job_failed", job=job["id"], client=job["client"], state="failed",
                    error="no_free_gpu", duration_ms=round(waited * 1000))
            return True
        return self._start(job, gpu)

    def _start(self, job, gpu):
        """Claim the job and run it; False when another took it or it was deleted meanwhile."""
        waited = time.time() - unix(job["created"])  # the whole queue, the GPU wait included
        steps = {"wait_s": int(waited)}  # whole seconds, as created and started are
        if not self.jobs.claim(job["id"], steps):
            return False
        log("job_started", job=job["id"], client=job["client"], state="running", lane=self.lane,
            gpu=gpu, attempt=job["attempts"] + 1, duration_ms=round(waited * 1000))
        self._run(job, gpu, steps)
        return True

    def _free_gpu(self):
        try:
            return self.engines.free_gpu(self.settings.gpus, self.settings.min_free_mib)
        except RuntimeError as exc:  # counts as a busy card: the job waits, RENTGEN_GPU_WAIT holds
            log("gpu_check_failed", error=type(exc).__name__, message=str(exc)[:MESSAGE_MAX])
            return None

    def _run(self, job, gpu, steps):
        start = time.monotonic()
        deadline = start + self.settings.job_timeout
        files, who = job["files"], {"job": job["id"], "client": job["client"]}
        try:
            self._convert(job, gpu, deadline, files, steps)
            if not self.jobs.save(job["id"], files, steps):
                raise RuntimeError("the job was recovered by another process")
            self._result(job["id"])
        except Exception as exc:  # any failure of one job: failed with its code, queue goes on
            steps["run_s"] = round(time.monotonic() - start)
            code = self._failure(exc)
            print(f"WARNING: job {job['id']} failed ({code}): {detail(exc)}", file=sys.stderr,
                  flush=True)
            self._settle(lambda: self.jobs.fail(job["id"], code, MESSAGES[code], steps, files),
                         "job_failed", state="failed", error=code, exception=type(exc).__name__,
                         duration_ms=round((time.monotonic() - start) * 1000), **who)
            return
        steps["run_s"] = round(time.monotonic() - start)
        self._settle(lambda: self.jobs.finish(job["id"], files, steps), "job_done", state="done",
                     pages=sum(f.get("pages") or 0 for f in files),
                     duration_ms=round((time.monotonic() - start) * 1000), **who)

    def _settle(self, write, event, **fields):
        """The last write of a job (done or failed). When the database refuses it (disk full),
        the worker keeps it and repeats it at its next step: a job never stays running."""
        try:
            ended = write()
        except Exception as exc:
            log("settle_failed", job=fields["job"], error=type(exc).__name__)
            self._unsettled = (write, event, fields)
            return
        log(event if ended else "job_lost", **fields)

    def _convert(self, job, gpu, deadline, files, steps):
        """core.rentgen on the job's files; the inputs go right after, whatever happened."""
        folder = self.jobs.dir(job["id"])
        out, parsed = folder / "out", []
        steps["mineru_s"] = 0  # a job of drawings alone never starts MinerU
        pairs = [(folder / "in" / f["path"], f["name"]) for f in files]
        track = Throttle(self.jobs, job["id"])

        def parse(paths):
            began = time.monotonic()
            timeout = max(1, round(deadline - began))
            try:
                zips = self.engines.parse(paths, folder / "work", job["tier"], gpu, timeout,
                                          on_line=engine_module.MinerULog(track, places(pairs, paths)))
                parsed.append(time.monotonic())
                return zips
            except RuntimeError as exc:
                if time.monotonic() - began >= timeout:  # MinerU was killed at its time limit
                    raise JobTimeout() from exc
                raise
            finally:
                steps["mineru_s"] = round(time.monotonic() - began)

        def dwg_to_dxf(path, work_dir):
            began = time.monotonic()
            timeout = max(1, round(deadline - began))
            try:
                return self.engines.dwg_to_dxf(path, work_dir, timeout)
            except RuntimeError:
                if time.monotonic() - began >= timeout:  # dwg2dxf was killed at its time limit
                    raise JobTimeout() from None
                raise

        read = self.engines.vl.read if job["text_ocr"] == "paddle-vl" and self.engines.vl else None
        try:
            reports = core.rentgen(pairs, out, parse, read, self.engines.ocr, self.settings.dpi,
                                   dwg_to_dxf, job["box"], progress=track)
            for f, report in zip(files, reports):
                f.update(pages=report["pages"], doubts=len(report["review"]),
                         blocks=count_lines(out / Path(f["name"]).stem / "blocks.jsonl"))
                steps["blocks_s"] = report["blocks_s"]
                steps["merge_s"] = steps.get("merge_s", 0) + report["merge_s"]
                if time.monotonic() > deadline:
                    raise JobTimeout()
        finally:
            if parsed and "blocks_s" not in steps:  # the first file failed: time since the parse
                steps["blocks_s"] = round(time.monotonic() - parsed[0])
            self.jobs.drop_inputs(job["id"])

    def _result(self, job_id):
        folder = self.jobs.dir(job_id)
        try:
            write_zip(folder / "out", folder / "result.zip")
        except OSError as exc:
            raise ResultError("result zip not written") from exc

    @staticmethod
    def _failure(exc):
        """The error code by what raised: the deadline only counts when it raised the error."""
        if isinstance(exc, JobTimeout):
            return "timeout"
        return "result_failed" if isinstance(exc, ResultError) else "parse_failed"
