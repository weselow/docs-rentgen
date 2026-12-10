"""HTTP API of the service (docs/SERVICE.md, "HTTP API"): jobs in, state, result zip out.

Also here: Settings (what __main__ reads from the environment and hands to every module) and
authenticate(), the one key check that the dashboard and MCP call too. Handlers only call Jobs;
every job is looked at through its owner: a client sees its own jobs, the others are "not found".
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from python_multipart import MultipartParser
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import parse_options_header
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from docs_rentgen import core
from docs_rentgen.service.jobs import BAD_NAME, TEXT_OCR, TIERS, QueueFull, JobRunning, log, now
from docs_rentgen.service.retention import expired

MB = 1024 * 1024
FIELD_MAX = 256  # bytes of a tier / text_ocr / box value
FIELDS_MAX = 16  # form fields besides the files
BODY_SLACK = MB  # multipart framing and fields on top of the files
NAME_MAX = 200  # chars of a file name
PATH_MAX = 200  # chars of a request path in a log line
VIEW = ("id", "state", "lane", "position", "created", "started", "finished", "tier", "text_ocr", "box",
        "files", "steps", "error", "message", "result_until", "progress")  # what GET /jobs/{id} shows


@dataclass
class Settings:
    """Every RENTGEN_* variable of the service, read by __main__ (modules never read the environment)."""
    keys: dict[str, str]  # RENTGEN_KEYS: client name -> key
    data: Path  # RENTGEN_DATA
    dashboard_open: bool = False  # RENTGEN_DASHBOARD_OPEN
    ollama_url: str = "http://ollama:11434"
    vl_model: str = "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF"
    vl_keep_alive: str = "60s"
    gpus: set[int] | None = None  # RENTGEN_GPUS; None: all
    min_free_mib: int = 8000
    job_timeout: float = 3600  # s
    gpu_wait: float = 21600  # s
    max_file_mb: float = 200
    max_files: int = 20
    max_queue: int = 50
    mcp_max_mb: float = 20
    result_hours: float = 24
    history_days: float = 30
    version: str = "dev"  # RENTGEN_VERSION, baked into the image
    dwg2dxf: str = ""  # dwg2dxf --version, read at start; '' when LibreDWG is absent

    @property
    def max_file_bytes(self):
        return int(self.max_file_mb * MB)


class ApiError(Exception):
    """An answer {"error": code, "message": ...} with this HTTP status."""

    def __init__(self, status, code, message, headers=None):
        super().__init__(code)
        self.status, self.code, self.message, self.headers = status, code, message, headers


class Json(JSONResponse):
    def render(self, content):
        return json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def error_response(exc):
    return Json({"error": exc.code, "message": exc.message}, exc.status, exc.headers)


# --- keys ---------------------------------------------------------------------------------

KEY_MIN = 16  # shortest accepted client key, characters
OPEN_CLIENT = "dashboard"  # client of jobs sent through the open dashboard: no key may take it


def parse_keys(text):
    """RENTGEN_KEYS "name=key,name=key" -> {name: key}. The errors name the problem, never a key."""
    keys = {}
    for item in (text or "").split(","):
        if not item.strip():
            continue
        name, sep, key = item.partition("=")
        name, key = name.strip(), key.strip()
        if not (sep and name and key):
            raise ValueError("RENTGEN_KEYS: нужно имя=ключ, через запятую")
        if len(key) < KEY_MIN:
            raise ValueError(f"RENTGEN_KEYS: ключ клиента {name} короче {KEY_MIN} знаков")
        if name in keys:
            raise ValueError(f"RENTGEN_KEYS: имя {name} повторяется")
        if name == OPEN_CLIENT:
            raise ValueError(f"RENTGEN_KEYS: имя {OPEN_CLIENT} занято открытым дашбордом, "
                             "возьмите другое")
        keys[name] = key
    if not keys:
        raise ValueError("RENTGEN_KEYS: нет ни одного ключа")
    if len(set(keys.values())) != len(keys):
        raise ValueError("RENTGEN_KEYS: у двух клиентов один ключ")
    return keys


def presented_key(authorization):
    """The key bytes of an Authorization header (Bearer, or Basic with the key as the password)."""
    scheme, _, rest = (authorization or "").strip().partition(" ")
    rest = rest.strip()
    if scheme.lower() == "bearer":
        value = rest.encode("latin-1", "replace")  # header text is latin-1: back to its bytes
    elif scheme.lower() == "basic":
        try:
            value = base64.b64decode(rest, validate=True).partition(b":")[2]  # the name is free
        except ValueError:
            return None
    else:
        return None
    return value or None


def authenticate(keys, authorization):
    """The client name of a valid key, else None. The one key check: API, dashboard and MCP.
    The digests of all keys are compared, with no early exit, so the time says nothing."""
    presented = presented_key(authorization)
    if presented is None:
        return None
    digest, found = hashlib.sha256(presented).digest(), None
    for name, key in keys.items():
        if hmac.compare_digest(digest, hashlib.sha256(key.encode("utf-8")).digest()):
            found = name
    return found


def client_of(request, settings):
    name = authenticate(settings.keys, request.headers.get("authorization"))
    if name is None:
        raise ApiError(401, "unauthorized", "Нужен ключ: заголовок Authorization: Bearer <ключ>",
                       {"WWW-Authenticate": "Bearer"})
    request.state.client = name
    return name


# --- checks of the input --------------------------------------------------------------------

def bad_request(message):
    return ApiError(400, "bad_request", message)


def check_name(name, stems):
    """A file name as a client sent it; stems: the names (without extension) seen so far."""
    if not name or len(name) > NAME_MAX:
        raise bad_request("Имя файла пустое или длиннее 200 знаков")
    if BAD_NAME.search(name) or ".." in name:
        raise bad_request("Имя файла — только имя: без «/», «\\», «..» и управляющих знаков")
    extension = Path(name).suffix.lower()
    if extension not in core.SOURCES:
        raise bad_request(f"Тип файла «{extension}» не поддерживается. Можно: "
                          + ", ".join(sorted(core.SOURCES)))
    stem = Path(name).stem.casefold()
    if stem in stems:
        raise bad_request("Имена файлов должны различаться без расширения")
    stems.add(stem)


def too_big(message):
    return ApiError(413, "too_big", message)


class Upload:
    """The multipart body of POST /jobs, read piece by piece into temporary files. The limits
    work as the pieces arrive: a file over its size ends the reading before it lies whole on
    the disk, and a bad name before its first byte is written."""

    def __init__(self, settings, folder):
        self.settings, self.folder = settings, folder
        self.files, self.fields = [], {}  # [(real name, temporary path)], {name: text}
        self.total = 0
        self.ended = False
        self.limit_total = settings.max_files * settings.max_file_bytes + BODY_SLACK
        self._part, self._header, self._value, self._disposition = None, b"", b"", b""
        self._stems, self._handles, self._ops = set(), [], []

    def callbacks(self):
        return {"on_part_begin": self.part_begin, "on_header_field": self.header_field,
                "on_header_value": self.header_value, "on_header_end": self.header_end,
                "on_headers_finished": self.headers_finished, "on_part_data": self.part_data,
                "on_part_end": self.part_end, "on_end": self.end}

    def part_begin(self):
        self._part = {"name": "", "handle": None, "size": 0, "data": bytearray()}
        self._header = self._value = self._disposition = b""

    def header_field(self, data, start, end):
        self._header += data[start:end]

    def header_value(self, data, start, end):
        self._value += data[start:end]

    def header_end(self):
        if self._header.lower() == b"content-disposition":
            self._disposition = self._value
        self._header = self._value = b""

    def headers_finished(self):
        _, options = parse_options_header(self._disposition)
        try:
            name = options.get(b"name", b"").decode("utf-8")
            filename = options[b"filename"].decode("utf-8") if b"filename" in options else None
        except UnicodeDecodeError:
            raise bad_request("Имена полей и файлов — в UTF-8") from None
        self._part["name"] = name
        if filename is None:
            if name == "file" or len(self.fields) >= FIELDS_MAX:
                raise bad_request("Поле file — это файл, остальных полей не больше "
                                  f"{FIELDS_MAX}")
            return
        if name != "file":
            raise bad_request("Файлы — в поле file")
        if len(self.files) >= self.settings.max_files:
            raise too_big(f"Файлов больше {self.settings.max_files}")
        check_name(filename, self._stems)
        fd, path = tempfile.mkstemp(dir=self.folder)
        self._part["handle"] = os.fdopen(fd, "wb")
        self._handles.append(self._part["handle"])
        self.files.append((filename, Path(path)))

    def part_data(self, data, start, end):
        part, size = self._part, end - start
        part["size"] += size
        if part["handle"] is None:
            if part["size"] > FIELD_MAX:
                raise bad_request("Значение поля слишком длинное")
            part["data"] += data[start:end]
        elif part["size"] > self.settings.max_file_bytes:
            raise too_big(f"Файл больше {self.settings.max_file_mb:g} МБ")
        else:
            self._ops.append((part["handle"], bytes(data[start:end])))

    def part_end(self):
        part = self._part
        if part["handle"] is not None:
            self._ops.append((part["handle"], None))  # close
        else:
            self.fields[part["name"]] = bytes(part["data"]).decode("utf-8", "replace")

    def end(self):
        self.ended = True

    @staticmethod
    def flush(ops):
        for handle, data in ops:
            handle.write(data) if data is not None else handle.close()

    async def read(self, request, boundary):
        parser = MultipartParser(boundary, self.callbacks())
        try:
            async for chunk in request.stream():
                self.total += len(chunk)
                if self.total > self.limit_total:
                    raise too_big("Запрос больше допустимого")
                parser.write(chunk)
                ops, self._ops = self._ops, []
                await run_in_threadpool(self.flush, ops)
            parser.finalize()
        except FormParserError:
            raise bad_request("Тело запроса не разобрать как multipart/form-data") from None
        if not self.ended:
            raise bad_request("Тело запроса оборвано")

    def cleanup(self):
        """Close and remove what is left: after a move into the job folder there is nothing."""
        for handle in self._handles:
            handle.close()
        for _, path in self.files:
            path.unlink(missing_ok=True)


# --- handlers -------------------------------------------------------------------------------

def view(job):
    return {key: job[key] for key in VIEW}


async def own_job(jobs, client, job_id):
    job = await run_in_threadpool(jobs.get, job_id)
    if job is None or job["client"] != client:  # another client's job looks like none
        raise ApiError(404, "not_found", "Такого задания нет")
    return job


def multipart_boundary(request):
    kind, params = parse_options_header(request.headers.get("content-type", "").encode("latin-1"))
    if kind.lower() != b"multipart/form-data" or not params.get(b"boundary"):
        raise bad_request("Нужен запрос multipart/form-data с полями file")
    return params[b"boundary"]


def check_before_reading(request, settings):
    """Everything that can be refused without the body: it is then not read at all. Returns the boundary."""
    length = request.headers.get("content-length", "")
    limit = settings.max_files * settings.max_file_bytes + BODY_SLACK
    if length.isdigit() and int(length) > limit:
        raise too_big("Запрос больше допустимого")
    return multipart_boundary(request)


def parse_box_field(value):
    """The box field of POST /jobs («x0 y0 x1 y1», model coordinates of a drawing) -> list, or None
    when it is absent or empty; a bad one is a 400."""
    if not value or not value.strip():
        return None
    try:
        return core.parse_box(value)
    except ValueError as exc:
        raise bad_request(f"box: {exc}") from None


async def accept(request, settings, jobs, client):
    """The one way a multipart body becomes a job: POST /jobs and the dashboard form. Checks
    before reading, the queue, the body, tier, text_ocr and box, then Jobs.submit for this client.
    Returns the job id; any refusal is an ApiError."""
    boundary = check_before_reading(request, settings)
    if len(await run_in_threadpool(jobs.list, ("queued",))) >= settings.max_queue:
        raise ApiError(503, "queue_full", "Очередь заполнена, попробуйте позже")
    folder = settings.data / "incoming"
    folder.mkdir(parents=True, exist_ok=True)
    upload = Upload(settings, folder)
    try:
        await upload.read(request, boundary)
        tier = upload.fields.get("tier", "advanced")
        text_ocr = upload.fields.get("text_ocr", "paddle-vl")
        box = parse_box_field(upload.fields.get("box"))
        if not upload.files:
            raise bad_request("Не приложено ни одного файла: поле file")
        if tier not in TIERS or text_ocr not in TEXT_OCR:
            raise bad_request("tier — одно из " + ", ".join(TIERS) + "; text_ocr — одно из " + ", ".join(TEXT_OCR))
        job_id = await run_in_threadpool(jobs.submit, client, upload.files, tier, text_ocr, box)
    except QueueFull:
        raise ApiError(503, "queue_full", "Очередь заполнена, попробуйте позже") from None
    except ValueError as exc:  # the last guard of Jobs.submit
        raise bad_request("Задание не принято: проверьте файлы, tier и text_ocr") from exc
    except ClientDisconnect:
        raise bad_request("Клиент оборвал передачу") from None
    finally:
        await run_in_threadpool(upload.cleanup)
    request.state.job = job_id
    return job_id


def make_submit(settings, jobs):
    async def submit(request: Request):
        client = client_of(request, settings)
        job_id = await accept(request, settings, jobs, client)
        job = await run_in_threadpool(jobs.get, job_id)
        return Json({"id": job_id, "state": "queued", "position": job and job["position"]}, 202)

    return submit


def make_state(settings, jobs):
    async def state(request: Request):
        client = client_of(request, settings)
        job = await own_job(jobs, client, request.path_params["job_id"])
        request.state.job = job["id"]
        return Json(view(job))

    return state


def make_result(settings, jobs):
    async def result(request: Request):
        client = client_of(request, settings)
        job = await own_job(jobs, client, request.path_params["job_id"])
        request.state.job = job["id"]
        if job["state"] == "deleted" or (job["state"] == "done" and expired(job, now())):
            raise ApiError(410, "gone", "Результат удалён")
        if job["state"] == "failed":
            raise ApiError(409, "not_ready", "Задание завершилось ошибкой, результата нет: "
                           + (job["message"] or ""))
        if job["state"] != "done":
            raise ApiError(409, "not_ready", "Результат ещё не готов")
        path = await run_in_threadpool(jobs.result_path, job["id"])
        try:
            stat = await run_in_threadpool(os.stat, path) if path else None
        except OSError:  # deleted this very moment
            stat = None
        if stat is None:
            raise ApiError(410, "gone", "Результат удалён")
        return FileResponse(path, media_type="application/zip", filename=job["id"] + ".zip",
                            stat_result=stat)  # streamed by pieces, never read whole

    return result


def make_delete(settings, jobs):
    async def delete(request: Request):
        client = client_of(request, settings)
        job = await own_job(jobs, client, request.path_params["job_id"])
        request.state.job = job["id"]
        try:
            state = await run_in_threadpool(jobs.delete, job["id"])
        except JobRunning:
            raise ApiError(409, "running", "Задание в работе, удалить его нельзя") from None
        if state is None:
            raise ApiError(404, "not_found", "Такого задания нет")
        return Json({"id": job["id"], "state": state})

    return delete


class GpuWatch:
    """What the worker's last GPU check said: 'unknown' before any, 'ok', 'check_failed'
    (nvidia-smi does not answer: the jobs then wait in the queue for hours)."""

    def __init__(self):
        self.status = "unknown"

    def wrap(self, check):
        def watched(*args, **kwargs):
            try:
                result = check(*args, **kwargs)
            except RuntimeError:
                self.status = "check_failed"
                raise
            self.status = "ok"  # no free card is no failure
            return result

        return watched


def health_report(vl, gpu, settings, jobs):
    """The answer of GET /health: model, GPU check, image version and running work, by lane."""
    def report():
        try:
            model = vl.status()
        except Exception:  # health must answer whatever the model client does
            model = "unreachable"
        try:  # busy: any lane at work (a deploy waits for it); lanes: which one
            lanes = jobs.lanes()  # one read: busy and lanes always agree
            busy = any(lanes.values())
        except Exception:  # health must answer even when the job database cannot be read
            busy = lanes = None
        answer = {"status": "ok", "vl": model, "gpu": gpu.status,
                  "version": settings.version, "busy": busy, "lanes": lanes}
        if settings.dwg2dxf:
            answer["dwg2dxf"] = settings.dwg2dxf
        return answer

    return report


def make_health(report):
    async def health(request: Request):
        return Json(await run_in_threadpool(report))

    return health


def routes(settings, jobs, report=None):
    """The routes of the API; report: the callable behind /health (health_report)."""
    return [Route("/jobs", make_submit(settings, jobs), methods=["POST"]),
            Route("/jobs/{job_id}", make_state(settings, jobs), methods=["GET"]),
            Route("/jobs/{job_id}", make_delete(settings, jobs), methods=["DELETE"]),
            Route("/jobs/{job_id}/result", make_result(settings, jobs), methods=["GET"]),
            Route("/health", make_health(report or (lambda: {"status": "ok"})), methods=["GET"])]


# --- the application --------------------------------------------------------------------------

class AccessLog:
    """One JSON line per request: method, path, status, duration, request id, client and job
    when known. Never the key, the query, the file names or the body. The id is ours (header
    X-Request-Id of the answer): what a client sends as its own is not taken."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        scope.setdefault("state", {})
        request_id, began, status = secrets.token_hex(8), time.monotonic(), 500

        async def stamped(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", []),
                                                  (b"x-request-id", request_id.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, stamped)
        finally:
            state = scope["state"]
            extra = {k: state[k] for k in ("client", "job") if k in state}
            log("http", method=scope["method"], path=scope["path"][:PATH_MAX], status=status,
                duration_ms=round((time.monotonic() - began) * 1000), request=request_id, **extra)


async def on_api_error(request, exc):
    return error_response(exc)


async def on_http_error(request, exc):
    if exc.status_code == 404:
        return error_response(ApiError(404, "not_found", "Такого адреса нет"))
    return error_response(ApiError(exc.status_code, "bad_request", "Так обращаться к сервису нельзя",
                                   getattr(exc, "headers", None)))


async def on_crash(request, exc):
    log("request_failed", error=type(exc).__name__)  # the type only: the text may quote a document
    return error_response(ApiError(500, "internal", "Внутренняя ошибка сервиса"))


def lifespan_of(route_list):
    """The lifespan of the application: every endpoint that has one (mcp's session manager) runs
    from the start of the application to its end."""
    parts = [route.endpoint.lifespan for route in route_list if hasattr(route.endpoint, "lifespan")]

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with contextlib.AsyncExitStack() as stack:
            for part in parts:
                await stack.enter_async_context(part())
            yield
    return lifespan


def make_app(route_list):
    """All routes (api, dashboard, mcp) behind the access log; every error answers in JSON."""
    return Starlette(routes=route_list, middleware=[Middleware(AccessLog)], lifespan=lifespan_of(route_list),
                     exception_handlers={ApiError: on_api_error, HTTPException: on_http_error,
                                         Exception: on_crash})
