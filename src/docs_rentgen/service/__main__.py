"""python -m docs_rentgen.service: reads the RENTGEN_* variables, starts the workers, the model
loading and the clean-up, and serves the API, dashboard and MCP on one port (docs/SERVICE.md).
One process, one uvicorn worker: nothing locks the data folder."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from docs_rentgen import core
from docs_rentgen.service import api, dashboard, mcp, retention
from docs_rentgen.service import engines as engine_module
from docs_rentgen.service.engines import OllamaVL
from docs_rentgen.service.jobs import Engines, Jobs, Worker, WorkerSettings, log

HOST, PORT = "0.0.0.0", 8080  # inside the container; Compose maps RENTGEN_PORT to it
MODEL_RETRY_FIRST, MODEL_RETRY_LAST = 30, 300  # s between tries to load the model, doubling
STOP_WAIT = 5  # s to wait for all workers together on stop


def number(environ, name, default, kind=float, minimum=1):
    """A numeric variable; ValueError names the variable, never its value."""
    text = environ.get(name, "").strip()
    try:
        value = kind(text) if text else default
    except ValueError:
        raise ValueError(f"{name}: нужно число") from None
    if value < minimum:
        raise ValueError(f"{name}: не меньше {minimum}")
    return value


def read_gpus(text):
    text = text.strip()
    if text in ("", "all"):
        return None
    try:
        return {int(item) for item in text.split(",")}
    except ValueError:
        raise ValueError("RENTGEN_GPUS: all или номера карт через запятую, например 0,2") from None


def read_settings(environ):
    """All variables of docs/SERVICE.md into api.Settings; ValueError when one is bad."""
    return api.Settings(
        keys=api.parse_keys(environ.get("RENTGEN_KEYS")),
        data=Path(environ.get("RENTGEN_DATA") or "/data"),
        dashboard_open=environ.get("RENTGEN_DASHBOARD_OPEN", "0").strip() == "1",
        ollama_url=environ.get("RENTGEN_OLLAMA_URL") or "http://ollama:11434",
        vl_model=environ.get("RENTGEN_VL_MODEL") or "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF",
        vl_keep_alive=environ.get("RENTGEN_VL_KEEP_ALIVE") or "60s",
        gpus=read_gpus(environ.get("RENTGEN_GPUS", "all")),
        min_free_mib=number(environ, "RENTGEN_MIN_FREE_MIB", 8000, int, 0),
        job_timeout=number(environ, "RENTGEN_JOB_TIMEOUT", 3600),
        gpu_wait=number(environ, "RENTGEN_GPU_WAIT", 21600),
        max_file_mb=number(environ, "RENTGEN_MAX_FILE_MB", 200, float, 0.001),
        max_files=number(environ, "RENTGEN_MAX_FILES", 20, int),
        max_queue=number(environ, "RENTGEN_MAX_QUEUE", 50, int),
        mcp_max_mb=number(environ, "RENTGEN_MCP_MAX_MB", 20, float, 0.001),
        result_hours=number(environ, "RENTGEN_RESULT_HOURS", 24),
        history_days=number(environ, "RENTGEN_HISTORY_DAYS", 30),
        version=environ.get("RENTGEN_VERSION") or "dev",
        dwg2dxf=engine_module.dwg2dxf_version())


def keep_model(vl, stop, first=MODEL_RETRY_FIRST, longest=MODEL_RETRY_LAST):
    """Load the model into Ollama; when Ollama is not up yet (or the pull fails) try again after
    a pause that doubles up to 5 minutes, until it works or the service stops. Without this
    /health would stay 'loading' for good when Ollama starts later than the service."""
    delay = first
    while not stop.is_set():
        try:
            vl.ensure_model()
        except Exception as exc:  # any failure: the thread must outlive it
            text = str(exc)[:200] if isinstance(exc, RuntimeError) else ""  # engines' own words
            log("model_load_failed", error=type(exc).__name__, message=text, retry_s=delay)
            if stop.wait(delay):
                return
            delay = min(delay * 2, longest)
        else:
            log("model_ready")
            return


@dataclass
class Service:
    """The parts of a running service."""
    settings: api.Settings
    jobs: Jobs
    workers: list[Worker]  # heavy (GPU, MinerU) and light (drawings and office files)
    vl: OllamaVL
    app: object
    stop_event: threading.Event

    def start(self):
        """The workers first (they recover jobs a restart left running), then the rest."""
        for worker in self.workers:
            worker.start()
        threading.Thread(target=keep_model, args=(self.vl, self.stop_event), daemon=True,
                         name="rentgen-model").start()
        retention.start(self.settings, self.jobs)

    def stop(self):
        """Tell every worker to stop first, then wait for them all within one limit: between jobs;
        a job under way is taken back after a restart."""
        self.stop_event.set()
        for worker in self.workers:
            worker.stop(timeout=0)
        deadline = time.monotonic() + STOP_WAIT
        for worker in self.workers:
            worker.join(max(0, deadline - time.monotonic()))


def build(settings):
    """Everything except the threads and the port."""
    jobs = Jobs(settings.data, settings.result_hours, settings.max_queue)
    incoming = settings.data / "incoming"  # uploads of a crashed process: no one will move them
    shutil.rmtree(incoming, ignore_errors=True)
    incoming.mkdir(parents=True, exist_ok=True)
    vl, gpu = OllamaVL(settings.ollama_url, settings.vl_model, settings.vl_keep_alive, log=log), api.GpuWatch()
    free_gpu = gpu.wrap(engine_module.free_gpu)  # the light worker never calls it
    worker_settings = WorkerSettings(
        gpus=settings.gpus, min_free_mib=settings.min_free_mib, job_timeout=settings.job_timeout,
        gpu_wait=settings.gpu_wait)
    # A RapidOCR of its own per worker: the two run at once and RapidOCR is not thread-safe;
    # OllamaVL only makes HTTP calls and is shared.
    workers = [Worker(jobs, Engines(ocr=core.OCR(), vl=vl, free_gpu=free_gpu), worker_settings,
                      light=light) for light in (False, True)]
    routes = [*api.routes(settings, jobs, api.health_report(vl, gpu, settings, jobs)),
              *dashboard.routes(settings, jobs), *mcp.routes(settings, jobs)]
    return Service(settings, jobs, workers, vl, api.make_app(routes), threading.Event())


def main(argv=None, environ=None):
    parser = argparse.ArgumentParser(prog="python -m docs_rentgen.service",
                                     description="docs-rentgen service: HTTP API, dashboard, MCP")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    try:
        settings = read_settings(os.environ if environ is None else environ)
    except ValueError as exc:
        print(f"Сервис не запущен. {exc}", file=sys.stderr)
        return 2
    import uvicorn  # here: the group service is needed only to run the service
    service = build(settings)
    service.start()
    try:
        uvicorn.run(service.app, host=args.host, port=args.port, access_log=False)
    finally:
        service.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
