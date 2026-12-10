"""Local GPU, MinerU, and Ollama engines for the service worker."""
from __future__ import annotations

import base64
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_rentgen import core

OCR_PROMPT = "OCR:"  # PaddleOCR-VL transcription instruction.
VL_MAX_TOKENS = 1024  # Maximum predicted tokens per crop.
MINERU_READY_PREFIX = ".ready-"  # Per-tier marker for locally downloaded MinerU models.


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


def _mineru_process(cmd, env, timeout):
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8", errors="replace",
                                   env=env, start_new_session=True)
    except OSError as exc:
        raise RuntimeError(f"MinerU could not start: {type(exc).__name__}") from exc
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # The process group exited after the timeout was reported.
        try:
            process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            pass  # The process group was killed; do not wait indefinitely for pipes.
        raise RuntimeError(f"MinerU timed out after {timeout} s") from exc
    if process.returncode:
        tail = "\n".join((stdout + stderr).splitlines()[-5:])[-1000:]
        raise RuntimeError(f"MinerU exited with code {process.returncode}: {tail}")


def mineru_parse(paths, out_dir, tier, gpu, timeout) -> list[Path]:
    """Run MinerU locally and return zips in input order.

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
        _mineru_process(cmd, env, timeout)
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
