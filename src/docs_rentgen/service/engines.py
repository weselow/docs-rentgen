"""Local GPU, MinerU, and Ollama engines for the service worker."""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_rentgen import core

OCR_PROMPT = "OCR:"  # PaddleOCR-VL transcription instruction.
VL_MAX_TOKENS = 1024  # Maximum predicted tokens per crop.
MINERU_READY_PREFIX = ".ready-"  # Per-tier marker for locally downloaded MinerU models.
MINERU_TAIL = 5  # Lines of MinerU output in its error.
MINERU_DRAIN_S = 30  # s to wait for MinerU and its output readers after the kill.
MINERU_WINDOW = re.compile(r"Hybrid processing window \d+/\d+: pages (\d+)-\d+/(\d+)\b")  # a window starts
MINERU_FINISHED = re.compile(r"model_list infer finished, file_suffix=(\w+), pages=\d+")  # a file is ready
MINERU_AS_PDF = {"png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff", "jp2"}  # images MinerU parses as PDF


def free_gpu(gpus=None, min_free_mib=8000, timeout=30) -> int | None:
    """Choose the allowed GPU with most free memory, or wait when none qualifies."""
    cmd = ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
           "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"nvidia-smi unavailable: {type(exc).__name__}") from exc
    if result.returncode:
        raise RuntimeError(f"nvidia-smi exited with code {result.returncode}: "
                           f"{result.stderr[-200:].strip()}")
    try:
        rows = [tuple(int(field.strip()) for field in row.split(","))
                for row in result.stdout.splitlines()]
        if not rows or any(len(row) != 3 or row[1] < 0 or row[2] <= 0 or row[1] > row[2]
                           for row in rows):
            raise ValueError("invalid GPU row")
    except ValueError as exc:
        raise RuntimeError("nvidia-smi returned unrecognized GPU data") from exc
    choices = [(total - used, index) for index, used, total in rows
               if gpus is None or index in gpus]
    available = [item for item in choices if item[0] >= min_free_mib]
    return max(available)[1] if available else None


def _read_lines(stream, tail, on_line):
    """Read one pipe of MinerU to its end, line by line (text mode: \\r ends a line too, so a
    progress bar gives a line per step); keep the last lines for an error. A failing on_line is
    dropped with one warning: the pipe must be read on, or MinerU stalls on a full pipe."""
    try:
        for line in stream:
            line = line.rstrip("\n")
            tail.append(line)
            if on_line:
                try:
                    on_line(line)
                except Exception as exc:  # progress only: the parse goes on without it
                    on_line = None
                    print(f"WARNING: MinerU output reader stopped: {type(exc).__name__}",
                          file=sys.stderr)
    except (OSError, ValueError) as exc:  # the pipe broke or was closed under the reader
        print(f"WARNING: MinerU output not read to its end: {type(exc).__name__}", file=sys.stderr)
    finally:
        stream.close()  # read to its end: communicate closed the pipes as well


def _mineru_process(cmd, env, timeout, on_line=None):
    """Run MinerU, its two pipes read in threads, each line to on_line. Past timeout (the
    process, or a stray of its group that keeps the pipes open) the group is killed; the
    readers get MINERU_DRAIN_S and are left behind after that (daemon threads).

    Known limit: a child that left the group (setsid) survives killpg and may keep the pipes
    open; then its two reader threads stay blocked in read with both pipes open for as long as
    the service runs, and may still report progress of a job already failed (the write changes
    nothing). The pipes are not closed from here: closing a file under a thread blocked
    reading it is not safe in CPython. Rare: vLLM's engine process stays in the group."""
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8", errors="replace",
                                   env=env, start_new_session=True)
    except OSError as exc:
        raise RuntimeError(f"MinerU could not start: {type(exc).__name__}") from exc
    deadline = time.monotonic() + timeout
    tails = [deque(maxlen=MINERU_TAIL), deque(maxlen=MINERU_TAIL)]
    readers = [threading.Thread(target=_read_lines, args=(stream, tail, on_line),
                                name="mineru-output", daemon=True)
               for stream, tail in zip((process.stdout, process.stderr), tails)]
    for reader in readers:
        reader.start()
    try:
        process.wait(timeout=timeout)
        if not _joined(readers, deadline):  # a stray of the group still holds the pipes
            raise subprocess.TimeoutExpired(cmd, timeout)
    except subprocess.TimeoutExpired as exc:
        _kill(process, readers)
        raise RuntimeError(f"MinerU timed out after {timeout} s") from exc
    if process.returncode:
        tail = "\n".join([*tails[0], *tails[1]][-MINERU_TAIL:])[-1000:]
        raise RuntimeError(f"MinerU exited with code {process.returncode}: {tail}")


def _joined(readers, deadline):
    for reader in readers:
        reader.join(max(0, deadline - time.monotonic()))
    return not any(reader.is_alive() for reader in readers)


def _kill(process, readers):
    """Kill MinerU's process group; wait at most MINERU_DRAIN_S for it and its readers."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The process group exited after the timeout was reported.
    drain = time.monotonic() + MINERU_DRAIN_S
    try:
        process.wait(timeout=MINERU_DRAIN_S)
    except subprocess.TimeoutExpired:
        pass  # The process group was killed; do not wait indefinitely for it.
    _joined(readers, drain)


class MinerULog:
    """on_line of mineru_parse: the job's progress(dict) from two loguru lines of mineru-kit,
    by the keys of core.Progress. files: [(path, {file, files, name})], the parse's paths in
    order with their place among all files of the job. mineru-kit parses its files one by one
    in that order: a window line «pages a-b/P» tells page a of P of the file under way, «infer
    finished, file_suffix=s» moves to the next one (an image is told as pdf: MinerU turns it into
    one). A suffix other than the awaited file's means
    the order is not known: from then on only pages are told, no file or name. Other lines
    change nothing. Called from both reader threads."""

    def __init__(self, report, files):
        self.report, self.files = report, files
        self.done, self.lost = 0, False
        self._lock = threading.Lock()

    def __call__(self, line):
        with self._lock:
            if window := MINERU_WINDOW.search(line):
                self._tell(page=int(window[1]), pages=int(window[2]))
            elif ready := MINERU_FINISHED.search(line):
                self._finished(ready[1])

    def _current(self):
        return None if self.lost or self.done >= len(self.files) else self.files[self.done]

    def _tell(self, **pages):
        current = self._current()
        self.report({"stage": "mineru", **(current[1] if current else {}), **pages})

    def _finished(self, suffix):
        current = self._current()
        if current is None:
            return
        awaited = Path(current[0]).suffix.lower().lstrip(".")
        if ("pdf" if awaited in MINERU_AS_PDF else awaited) != suffix.lower():
            self.lost = True
            print("WARNING: MinerU output order not recognized: no file names in progress",
                  file=sys.stderr)
            return
        self.done += 1
        if self._current():
            self._tell()


def mineru_parse(paths, out_dir, tier, gpu, timeout, on_line=None) -> list[Path]:
    """Run MinerU locally and return zips in input order; on_line(line) gets each line of its
    output (MinerULog), from the reader threads.

    A GPU becoming busy after selection raises RuntimeError on MinerU failure;
    the worker decides whether and when to retry the job.
    """
    paths, out_dir = [Path(path) for path in paths], Path(out_dir)
    tier = core.mineru_tier(paths, tier)  # office-only batch: MinerU accepts flash only
    cmd = ["mineru-kit", "parse", *(str(path) for path in paths), "-o", str(out_dir),
           "--tier", tier, "-f", "zip", "--disable-image-analysis"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),  # None: no card
               MINERU_TELEMETRY_DISABLED="1")
    home = os.environ.get("MINERU_HOME")
    marker = Path(home) / f"{MINERU_READY_PREFIX}{tier}" if home else None
    if marker and marker.is_file() and "HF_HUB_OFFLINE" not in env:
        env["HF_HUB_OFFLINE"] = "1"
    start = time.monotonic()
    try:
        _mineru_process(cmd, env, timeout, on_line)
    finally:
        print(f"MinerU finished in {time.monotonic() - start:.1f} s", flush=True)
    zips = {path.stem: path for path in out_dir.rglob("*.zip")}
    missing = [path.name for path in paths if path.stem not in zips]
    if missing:
        raise RuntimeError(f"MinerU produced no zip for {missing}")
    if marker and not marker.is_file():
        try:
            marker.touch()
        except OSError as exc:
            print(f"WARNING: MinerU ready marker could not be created: {exc}", file=sys.stderr)
    return [zips[path.stem] for path in paths]


def dwg_to_dxf(path, out_dir, timeout) -> Path:
    """Convert a DWG to DXF with LibreDWG's dwg2dxf and return the DXF path.

    Errors carry only the tail of the program output: no client file names.
    """
    out = Path(out_dir) / "out.dxf"
    cmd = ["dwg2dxf", "-y", "-o", str(out), str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout)
    except OSError as exc:
        raise RuntimeError(f"dwg2dxf could not start: {type(exc).__name__}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"dwg2dxf timed out after {timeout} s") from exc
    if result.returncode or not out.is_file():
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-5:])[-1000:]
        tail = tail.replace(str(path), "<file>").replace(Path(path).name, "<file>")
        raise RuntimeError(f"dwg2dxf exited with code {result.returncode}: {tail}")
    return out


def dwg2dxf_version(timeout=10) -> str:
    """First line of dwg2dxf --version, or '' when LibreDWG is not installed."""
    try:
        result = subprocess.run(["dwg2dxf", "--version"], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    lines = (result.stdout or result.stderr).strip().splitlines()
    return lines[0].strip()[:100] if lines and not result.returncode else ""


def _failure_reason(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return "timeout"
    return type(exc).__name__


class OllamaVL:
    """Read PNG crops through Ollama while keeping the model ready in background."""

    def __init__(self, url, model, keep_alive="60s", num_ctx=4096, threads=8,
                 timeout=120, budget=900, log=None):
        self.log = log or (lambda event, **fields: None)  # jobs.log from __main__ (jobs imports this module)
        self.url = url.rstrip("/")
        self.model = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
        self.keep_alive, self.num_ctx = keep_alive, num_ctx
        self.threads, self.timeout, self.budget = threads, timeout, budget
        self._loading = threading.Event()

    def _open(self, path, body=None, timeout=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data,
                                         headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=timeout or self.timeout)

    def _chat(self, png):
        body = {"model": self.model, "stream": False, "keep_alive": self.keep_alive,
                "messages": [{"role": "user", "content": OCR_PROMPT,
                              "images": [base64.b64encode(png).decode("ascii")]}],
                "options": {"temperature": 0, "num_ctx": self.num_ctx,
                            "num_predict": VL_MAX_TOKENS}}
        with self._open("/api/chat", body) as response:
            result = json.load(response)
        content = result["message"]["content"]
        if result.get("done_reason") == "length":
            return None  # the caller logs it; the key goes on as None (rejected)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty response")
        return content

    def _read_one(self, item, deadline):
        """(key, text, late, cut): cut means the answer hit the token limit and was dropped."""
        key, png = item
        for attempt in range(2):
            if time.monotonic() >= deadline:
                return key, None, True, False
            try:
                text = self._chat(png)
                if text is None:  # cut at the token limit: half a text would replace RapidOCR's whole text
                    self.log("vl_truncated", block=key, limit=VL_MAX_TOKENS)
                return key, text, False, text is None
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
                reason = _failure_reason(exc)
                if attempt:
                    print(f"WARNING: Ollama block {key} failed: {reason}", file=sys.stderr)
        return key, None, False, False

    def read(self, crops: dict[str, bytes], done=None) -> dict[str, str | None]:
        """Retry each failed crop once; missing keys retain RapidOCR in Merger; a cut answer
        comes back as None (Merger keeps RapidOCR and raises a doubt). done(ready, all) after
        each crop, from the pool's threads: every crop counts once, failed, late or cut too."""
        if not crops:
            return {}
        start = time.monotonic()
        deadline = start + self.budget
        ready, lock = [0], threading.Lock()

        def one(item):
            result = self._read_one(item, deadline)
            if done:
                with lock:  # the counter and the calls in order: (1, n) … (n, n)
                    ready[0] += 1
                    done(ready[0], len(crops))
            return result

        try:
            with ThreadPoolExecutor(max_workers=self.threads) as pool:
                results = list(pool.map(one, crops.items()))
            skipped = sum(r[2] for r in results)
            if skipped:
                print(f"WARNING: Ollama read budget expired: {skipped} block(s) skipped",
                      file=sys.stderr)
            texts = {key: text for key, text, _, cut in results if text is not None or cut}
            if not texts:
                raise RuntimeError("Ollama did not read any blocks")
            return texts
        finally:
            print(f"Ollama read {len(crops)} block(s) in {time.monotonic() - start:.1f} s",
                  flush=True)

    def _models(self, timeout=None):
        with self._open("/api/tags", timeout=timeout) as response:
            tags = json.load(response)
        return {item["name"] for item in tags["models"]}

    def ensure_model(self):
        """Pull a missing model and consume the complete status stream."""
        self._loading.set()
        try:
            if self.model in self._models():
                return
            with self._open("/api/pull", {"model": self.model, "stream": True}) as response:
                completed = False
                for line in response:
                    event = json.loads(line)
                    if event.get("error"):
                        raise RuntimeError("Ollama model pull failed")
                    completed = event.get("status") == "success" or completed
            if not completed:
                raise RuntimeError("Ollama model pull ended without success")
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Ollama model check failed: {_failure_reason(exc)}") from exc
        finally:
            self._loading.clear()

    def status(self) -> str:
        """Return a quick model readiness status for the health endpoint."""
        if self._loading.is_set():
            return "loading"
        try:
            return "ok" if self.model in self._models(timeout=3) else "loading"
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            return "unreachable"
