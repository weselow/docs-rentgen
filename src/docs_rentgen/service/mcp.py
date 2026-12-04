"""MCP server of the service (docs/SERVICE.md, "MCP"): /mcp, Streamable HTTP, the same keys as the API.

Four tools for an agent: send a document (a link or a small file in the request), the state of a job,
document.md and review.md by pages (ten at most per call). Every job is looked at through its owner,
as in the API. The key is checked by api.client_of -> api.authenticate, the one function of the API.

A link is the one place where the server goes where a client tells it to, so it is the one place
that must not reach the inner network: every address the name resolves to has to be public, the
connection goes to that very address (the name is never resolved again), every redirect is checked
the same way, and the size and the time are cut while the answer is received.
"""
from __future__ import annotations

import base64
import binascii
import contextvars
import functools
import http.client
import ipaddress
import logging
import re
import socket
import ssl
import time
import zipfile
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote, unquote, urljoin, urlsplit

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.routing import Route

from docs_rentgen.service import api
from docs_rentgen.service.jobs import TEXT_OCR, TIERS, QueueFull, log

MB = 1024 * 1024
FETCH_TIMEOUT = 60  # s for the whole download of a link: connections, redirects, the body
MAX_REDIRECTS = 5
CHUNK = 64 * 1024  # bytes asked from the network at a time
PAGES_MAX = 10  # pages one read_document / read_review call gives
BODY_SLACK = 16 * 1024  # bytes of JSON-RPC envelope, file name and link on top of a base64 file
MEMBER_MAX = 64 * MB  # a document.md or review.md bigger than this is not read
HEAD_MAX = 20000  # chars of a document.md without page marks
REDIRECTS = (301, 302, 303, 307, 308)
FETCH_HEADERS = {"User-Agent": "docs-rentgen", "Accept": "*/*", "Accept-Encoding": "identity",
                 "Connection": "close"}  # nothing of ours goes out: no key, no cookies
PAGE_MARK = re.compile(r"^<!-- (?:стр\.|раздел|лист) (\d+) -->[ \t]*$", re.M)  # of document.md
REVIEW_ROW = re.compile(r"^\| (\d+) \|")  # a row of the table of review.md: the page is the first cell
CLIENT = contextvars.ContextVar("rentgen_mcp_client")  # who the request of the key is

logging.getLogger("mcp").setLevel(logging.WARNING)  # the SDK's INFO lines per request: ours are the JSON ones


# --- links: the address rule and the connection ----------------------------------------------

class FetchError(Exception):
    """A link that cannot be taken; the text is for the agent (Russian, never the link itself)."""


def embedded_v4(ip):
    """The IPv4 address inside an IPv6 one (mapped, 6to4, NAT64), or None."""
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    if ip in ipaddress.ip_network("64:ff9b::/96"):
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def is_public(text):
    """True for an address that is global, not multicast, not reserved; IPv6 forms of IPv4
    (mapped, 6to4, NAT64) by the IPv4 they carry. Anything that is not an address: False."""
    try:
        ip = ipaddress.ip_address(str(text).partition("%")[0])  # fe80::1%eth0 -> fe80::1
    except ValueError:
        return False
    inner = embedded_v4(ip) if ip.version == 6 else None
    if inner is not None:
        return is_public(str(inner))
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def resolve(host, port):
    """Every address of a name (the resolver; tests replace it)."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(info[4][0] for info in infos))


class PinnedHTTP(http.client.HTTPConnection):
    """Connects to ip, whatever the name says; the name only goes into the Host header."""

    def __init__(self, host, port, ip, timeout):
        super().__init__(host, port, timeout=timeout)
        self.ip = ip

    def connect(self):
        self.sock = socket.create_connection((self.ip, self.port), self.timeout)


class PinnedHTTPS(http.client.HTTPSConnection):
    """The same over TLS: the certificate is checked against the name, not the address."""

    def __init__(self, host, port, ip, timeout):
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self.ip = ip

    def connect(self):
        sock = socket.create_connection((self.ip, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def make_connection(scheme, host, ip, port, timeout):
    """A connection to the checked address ip (tests replace it)."""
    return (PinnedHTTPS if scheme == "https" else PinnedHTTP)(host, port, ip, timeout)


@dataclass
class Target:
    scheme: str
    host: str
    port: int
    path: str
    ips: list


def check_url(url, deadline):
    """The parts of a link whose scheme is http(s) and whose every address is public."""
    if time.monotonic() >= deadline:
        raise FetchError("Ссылка не загрузилась за отведённое время")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise FetchError("Ссылка не разобралась: нужен адрес вида https://...") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchError("Ссылка должна начинаться с http:// или https:// и называть сервер")
    if parts.username is not None or parts.password is not None:
        raise FetchError("В ссылке не должно быть имени и пароля")
    port = port or (443 if parts.scheme == "https" else 80)
    try:
        ips = resolve(parts.hostname, port)
    except (OSError, UnicodeError):
        raise FetchError("Имя сервера в ссылке не нашлось") from None
    if not ips or not all(is_public(ip) for ip in ips):
        raise FetchError("Ссылка ведёт во внутреннюю сеть или на служебный адрес: сервер ходит "
                         "только по публичным адресам")
    target = (parts.path or "/") + ("?" + parts.query if parts.query else "")
    return Target(parts.scheme, parts.hostname, port, quote(target, safe="/?=&%:@!$'()*+,;~-._[]"), ips)


def request_any(target, deadline):
    """(connection, response) from the first checked address that answers; a timeout ends it."""
    last = None
    for ip in target.ips:
        timeout = max(deadline - time.monotonic(), 0.1)
        conn = make_connection(target.scheme, target.host, ip, target.port, timeout)
        try:
            conn.request("GET", target.path, headers=FETCH_HEADERS)
            return conn, conn.getresponse()
        except TimeoutError:
            conn.close()
            raise
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            last = exc
    raise last or OSError("no address")


def read_limited(conn, response, limit, deadline):
    """The body, at most limit bytes: the announced size and then every piece are checked."""
    too_big = FetchError(f"Файл по ссылке больше {limit / MB:g} МБ: отправьте его через POST /jobs")
    announced = response.getheader("Content-Length") or ""
    if announced.isdigit() and int(announced) > limit:
        raise too_big
    data = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FetchError("Ссылка не загрузилась за отведённое время")
        if getattr(conn, "sock", None) is not None:
            conn.sock.settimeout(remaining)  # a slow drip does not stretch the limit
        chunk = response.read(min(CHUNK, limit + 1 - len(data)))
        if not chunk:
            return bytes(data)
        data += chunk
        if len(data) > limit:
            raise too_big


@dataclass
class Fetched:
    data: bytes
    url: str  # where the body came from, after the redirects
    disposition: str | None


def fetch(url, limit):
    """Take the file behind a link: public addresses only, redirects checked, size and time cut."""
    deadline = time.monotonic() + FETCH_TIMEOUT
    for _ in range(MAX_REDIRECTS + 1):
        target = check_url(url, deadline)
        try:
            conn, response = request_any(target, deadline)
        except TimeoutError:
            raise FetchError("Сервер по ссылке не ответил за отведённое время") from None
        except (OSError, http.client.HTTPException):
            raise FetchError("Сервер по ссылке не отвечает") from None
        try:
            if response.status in REDIRECTS:
                where = response.getheader("Location")
                if not where:
                    raise FetchError("Сервер перенаправил без адреса")
                url = urljoin(url, where)
                continue
            if response.status != 200:
                raise FetchError(f"Сервер по ссылке ответил кодом {response.status}")
            return Fetched(read_limited(conn, response, limit, deadline), url,
                           response.getheader("Content-Disposition"))
        except TimeoutError:
            raise FetchError("Ссылка не загрузилась за отведённое время") from None
        except (OSError, http.client.HTTPException):
            raise FetchError("Загрузка по ссылке оборвалась") from None
        finally:
            conn.close()
    raise FetchError(f"Больше {MAX_REDIRECTS} перенаправлений подряд")


def last_piece(name):
    return re.split(r"[\\/]", name or "")[-1]


def link_names(fetched):
    """Candidate names of a downloaded file: the answer's Content-Disposition, then the path of the link."""
    names = []
    if fetched.disposition:
        header = Message()
        header["content-disposition"] = fetched.disposition
        names.append(last_piece(header.get_filename()))
    names.append(last_piece(unquote(urlsplit(fetched.url).path)))
    return [name for name in names if name]


def pick_name(filename, fetched):
    """The file name of a link: the one the agent gave, else the first candidate we can process."""
    if filename:
        return filename
    for name in link_names(fetched):
        if Path(name).suffix.lower() in api.core.SOURCES:
            return name
    raise ToolError("По ссылке не видно имени файла с нужным расширением: добавьте filename, "
                    "например report.pdf. Можно: " + ", ".join(sorted(api.core.SOURCES)))


# --- reading the result by pages ---------------------------------------------------------------

def split_pages(text):
    """(text before the first page mark, {page number: its text with the mark})."""
    marks = list(PAGE_MARK.finditer(text))
    if not marks:
        return text, {}
    pages = {}
    for mark, following in zip(marks, marks[1:] + [None]):
        piece = text[mark.start():following.start() if following else len(text)]
        pages[int(mark.group(1))] = pages.get(int(mark.group(1)), "") + piece
    return text[:marks[0].start()], pages


def window(from_page, to_page):
    """(from, to) of a call; ToolError when it is not a window of PAGES_MAX pages at most."""
    if from_page < 1:
        raise ToolError("from_page — номер страницы, начиная с 1")
    to_page = from_page + PAGES_MAX - 1 if to_page is None else to_page
    if to_page < from_page:
        raise ToolError("to_page не может быть меньше from_page")
    if to_page - from_page + 1 > PAGES_MAX:
        raise ToolError(f"За один вызов — не больше {PAGES_MAX} страниц; читайте следующими вызовами")
    return from_page, to_page


def document_window(text, from_page, to_page):
    head, pages = split_pages(text)
    if not pages:  # no marks: the whole text is one page, cut short
        pages = {1: head[:HEAD_MAX]}
        head = ""
    total = max(pages)
    if from_page > total:
        raise ToolError(f"В файле всего {total} стр., страницы {from_page} нет")
    to_page = min(to_page, total)
    body = "".join(pages[n] for n in sorted(pages) if from_page <= n <= to_page)
    return {"from_page": from_page, "to_page": to_page, "total_pages": total,
            "text": (head if from_page <= min(pages) else "") + body}


def review_window(text, from_page, to_page):
    head, rows = [], []
    for line in text.splitlines(keepends=True):
        row = REVIEW_ROW.match(line)
        if row is None:
            head.append(line)
        elif from_page <= int(row.group(1)) <= to_page:
            rows.append(line)
    note = "" if rows else "На этих страницах сомнений нет.\n"
    return {"from_page": from_page, "to_page": to_page, "doubts": len(rows),
            "text": "".join(head + rows) + note}


def read_member(path, member):
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(member)
            if info.file_size > MEMBER_MAX:
                raise ToolError("Файл результата слишком велик для чтения здесь: заберите zip через GET /jobs/{id}/result")
            return archive.read(member).decode("utf-8", "replace")
    except (KeyError, OSError, zipfile.BadZipFile):
        raise ToolError("Результат задания не читается: возможно, он удалён") from None


def chosen_file(job, file):
    names = [f["name"] for f in job["files"]]
    if file is None and len(names) == 1:
        return names[0]
    if file is None:
        raise ToolError("В задании несколько файлов, укажите file: " + "; ".join(names))
    if file not in names:
        raise ToolError(f"В задании нет файла «{file[:100]}». Есть: " + "; ".join(names))
    return file


# --- the tools ----------------------------------------------------------------------------------

def audited(fn):
    """One log line per call: the tool, the client name, the outcome, the time. Never the link,
    the file name or the text."""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        began, ok = time.monotonic(), False
        try:
            result = await fn(*args, **kwargs)
            ok = True
            return result
        finally:
            log("mcp_call", tool=fn.__name__, client=CLIENT.get(None), ok=ok,
                duration_ms=round((time.monotonic() - began) * 1000))
    return wrapper


async def own_job(jobs, job_id):
    job = await run_in_threadpool(jobs.get, job_id)
    if job is None or job["client"] != CLIENT.get(None):  # another client's job looks like none
        raise ToolError("Такого задания нет")
    return job


async def finished_job(jobs, job_id):
    job = await own_job(jobs, job_id)
    if job["state"] == "deleted":
        raise ToolError("Результат удалён")
    if job["state"] == "failed":
        raise ToolError("Задание завершилось ошибкой, результата нет: " + (job["message"] or ""))
    if job["state"] != "done":
        raise ToolError("Результат ещё не готов: спросите job_status позже")
    return job


def read_pages(jobs, kind, reader):
    """The body of read_document and read_review: the right file of a done job, one window of it."""
    async def read(job_id, file, from_page, to_page):
        from_page, to_page = window(from_page, to_page)
        job = await finished_job(jobs, job_id)
        name = chosen_file(job, file)
        path = await run_in_threadpool(jobs.result_path, job["id"])
        if path is None:
            raise ToolError("Результат удалён")
        text = await run_in_threadpool(read_member, path, f"{Path(name).stem}/{kind}")
        return {"id": job["id"], "file": name, **reader(text, from_page, to_page)}
    return read


def check_given_name(name):
    try:
        api.check_name(name, set())
    except api.ApiError as exc:
        raise ToolError(exc.message) from None


def build_server(settings, jobs):
    limit = int(settings.mcp_max_mb * MB)
    too_big = ToolError(f"Файл больше {settings.mcp_max_mb:g} МБ: отправьте его через POST /jobs")
    server = MCPServer("docs-rentgen", instructions=(
        "Разбор документов (PDF, сканы, картинки, Word, Excel) в Markdown по страницам. "
        "Отправьте документ (submit_document), дождитесь state=done (job_status), "
        "читайте document.md и review.md по страницам (read_document, read_review)."))
    readers = {"document": read_pages(jobs, "document.md", document_window),
               "review": read_pages(jobs, "review.md", review_window)}

    @server.add_tool
    @audited
    async def submit_document(
            url: Annotated[str | None, Field(description="Ссылка http:// или https:// на файл. "
                           "Нужна либо она, либо content_base64.")] = None,
            content_base64: Annotated[str | None, Field(description="Содержимое небольшого файла "
                            "в base64. Вместе с filename.")] = None,
            filename: Annotated[str | None, Field(description="Имя файла с расширением, например "
                            "report.pdf. Обязательно с content_base64; для ссылки — когда по ней "
                            "имя не видно.")] = None,
            tier: Annotated[str, Field(description="Глубина разбора: basic, standard или advanced "
                            "(по умолчанию, самый точный и медленный).")] = "advanced",
    ) -> dict[str, Any]:
        """Отправить документ на разбор: по ссылке или небольшим файлом прямо в запросе (base64).
        Возвращает номер задания: дальше спрашивайте job_status, пока state не станет done, потом
        читайте текст через read_document и review. Файлы больше предела (по умолчанию 20 МБ)
        сюда не влезают: отправьте их через POST /jobs."""
        if bool(url) == bool(content_base64):
            raise ToolError("Нужно что-то одно: url, либо content_base64 вместе с filename")
        if tier not in TIERS:
            raise ToolError("tier — одно из " + ", ".join(TIERS))
        if url:
            try:
                fetched = await run_in_threadpool(fetch, url, limit)
            except FetchError as exc:
                raise ToolError(str(exc)) from None
            name, data = pick_name(filename, fetched), fetched.data
        else:
            name, data = filename, await run_in_threadpool(decode_base64, content_base64, limit, too_big)
        if not name:
            raise ToolError("С content_base64 нужен filename: имя файла с расширением")
        check_given_name(name)
        try:
            job_id = await run_in_threadpool(jobs.submit, CLIENT.get(), [(name, data)], tier, TEXT_OCR[0])
        except QueueFull:
            raise ToolError("Очередь заполнена, попробуйте позже") from None
        except ValueError:
            raise ToolError("Задание не принято: проверьте имя файла и tier") from None
        return {"id": job_id, "state": "queued"}

    @server.add_tool
    @audited
    async def job_status(id: Annotated[str, Field(description="Номер задания из submit_document.")]
                         ) -> dict[str, Any]:
        """Состояние задания: queued (в очереди), running (в работе), done (готово), failed (ошибка,
        причина в message), deleted (удалено). Для done видно файлы, страницы, число сомнений и
        срок хранения result_until. Видны только свои задания."""
        return api.view(await own_job(jobs, id))

    for name, kind, title in (("read_document", "document", "document.md — разобранный текст документа"),
                              ("read_review", "review", "review.md — таблица сомнений разбора")):
        server.add_tool(audited(reader_tool(name, title, readers[kind])))
    return server


def reader_tool(name, title, read):
    async def tool(
            id: Annotated[str, Field(description="Номер задания.")],
            file: Annotated[str | None, Field(description="Имя файла из задания; нужно, если в "
                            "задании несколько файлов.")] = None,
            from_page: Annotated[int, Field(description="Первая страница, с 1.")] = 1,
            to_page: Annotated[int | None, Field(description="Последняя страница; по умолчанию "
                            "from_page + 9.")] = None,
    ) -> dict[str, Any]:
        return await read(id, file, from_page, to_page)
    tool.__name__ = name
    tool.__doc__ = (f"Прочитать {title} — страницами, не больше {PAGES_MAX} за вызов (по "
                    "умолчанию с первой страницы). Страницы размечены метками вида <!-- стр. N -->. "
                    "Задание должно быть в состоянии done. Дальше читайте следующими вызовами: "
                    "from_page=11, 21 и так далее.")
    return tool


def decode_base64(text, limit, too_big):
    """The bytes of a base64 file; the size is judged by the length of the text, before decoding."""
    if len(text) > limit * 4 // 3 + 4:
        raise too_big
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ToolError("content_base64 — не base64") from None
    if not data or len(data) > limit:
        raise too_big if data else ToolError("Файл пустой")
    return data


# --- the route ----------------------------------------------------------------------------------

class Endpoint:
    """/mcp: the key first (a refusal is the API's 401), then one stateless MCP exchange per request
    with a plain JSON answer. The session manager of one request lives inside it: the application
    has no lifespan to hold a longer one, and nothing is kept between requests."""

    def __init__(self, settings, jobs):
        self.settings = settings
        self.server = build_server(settings, jobs)
        self.body_limit = int(settings.mcp_max_mb * MB) * 4 // 3 + BODY_SLACK

    async def __call__(self, scope, receive, send):
        client = api.client_of(Request(scope), self.settings)  # raises the 401 answer
        token = CLIENT.set(client)
        try:
            manager = StreamableHTTPSessionManager(
                self.server._lowlevel_server, json_response=True, stateless=True,
                max_request_body_size=self.body_limit)
            async with manager.run():
                await manager.handle_request(scope, receive, send)
        finally:
            CLIENT.reset(token)


def routes(settings, jobs):
    return [Route("/mcp", Endpoint(settings, jobs))]
