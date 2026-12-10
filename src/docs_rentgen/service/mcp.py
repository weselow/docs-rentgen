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
import threading
import time
import zipfile
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote, unquote, urljoin, urlsplit

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.routing import Route

from docs_rentgen import core
from docs_rentgen.service import api
from docs_rentgen.service.jobs import TEXT_OCR, TIERS, QueueFull, log, now
from docs_rentgen.service.retention import expired

MB = 1024 * 1024
FETCH_TIMEOUT = 60  # s for the whole download of a link: connections, redirects, the body
MAX_REDIRECTS = 5
CHUNK = 64 * 1024  # bytes asked from the network at a time
PAGES_MAX = 10  # pages one read_document / read_review call gives
BODY_SLACK = 16 * 1024  # bytes of JSON-RPC envelope, file name and link on top of a base64 file
MEMBER_MAX = 64 * MB  # a document.md or review.md bigger than this is not read
ANSWER_MAX = 100_000  # chars one read_document / read_review answer may carry
ALLOWED_PORTS = (80, 443)  # a link may name no other port: the server's own services sit on the others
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
    site_local = ip.version == 6 and ip.is_site_local  # fec0::/10: deprecated, still not public
    return ip.is_global and not ip.is_multicast and not ip.is_reserved and not site_local


TIMED_OUT = "Ссылка не загрузилась за отведённое время"


class Deadline:
    """One limit for a whole download: the name lookup, the connections, the headers, the body and
    every redirect. At the limit a watchdog shuts the sockets down from its own thread, so a read
    that is blocked in the middle of a slow answer ends at once (a timeout of the socket alone
    would count every read anew)."""

    def __init__(self, seconds):
        self.at = time.monotonic() + seconds
        self.expired = False
        self.socks = []
        self.lock = threading.Lock()
        self.timer = threading.Timer(max(seconds, 0), self.expire)
        self.timer.daemon = True
        self.timer.start()

    def left(self):
        return self.at - time.monotonic()

    def watch(self, sock):
        with self.lock:
            if not self.expired:
                self.socks.append(sock)
                return
        self.shut(sock)

    def expire(self):
        with self.lock:
            self.expired = True
            socks, self.socks = self.socks, []
        for sock in socks:
            self.shut(sock)

    @staticmethod
    def shut(sock):
        try:
            socket.socket.shutdown(sock, socket.SHUT_RDWR)  # the base method: also for a TLS socket
        except OSError:
            pass  # already closed

    def done(self):
        self.timer.cancel()


def resolve(host, port):
    """Every address of a name (the resolver; tests replace it)."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(info[4][0] for info in infos))


def resolve_in_time(host, port, deadline):
    """resolve under the deadline: a name server that does not answer cannot hold the call."""
    box = []

    def work():
        try:
            box.append(resolve(host, port))
        except Exception as exc:  # the answer to the agent is the same for every failure
            box.append(exc)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(max(deadline.left(), 0))
    if not box:
        raise FetchError(TIMED_OUT)
    if isinstance(box[0], Exception):
        raise FetchError("Имя сервера в ссылке не нашлось")
    return box[0]


class PinnedHTTP(http.client.HTTPConnection):
    """Connects to ip, whatever the name says; the name only goes into the Host header."""

    def __init__(self, host, port, ip, deadline):
        super().__init__(host, port, timeout=max(deadline.left(), 0.1))
        self.ip, self.deadline = ip, deadline

    def connect(self):
        self.sock = socket.create_connection((self.ip, self.port), max(self.deadline.left(), 0.1))
        self.deadline.watch(self.sock)


class PinnedHTTPS(http.client.HTTPSConnection):
    """The same over TLS: the certificate is checked against the name, not the address."""

    def __init__(self, host, port, ip, deadline):
        super().__init__(host, port, timeout=max(deadline.left(), 0.1), context=ssl.create_default_context())
        self.ip, self.deadline = ip, deadline

    def connect(self):
        sock = socket.create_connection((self.ip, self.port), max(self.deadline.left(), 0.1))
        try:  # the handshake is cut by the timeout of the socket: one call, one limit
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise
        self.deadline.watch(self.sock)


def make_connection(scheme, host, ip, port, deadline):
    """A connection to the checked address ip (tests replace it)."""
    return (PinnedHTTPS if scheme == "https" else PinnedHTTP)(host, port, ip, deadline)


@dataclass
class Target:
    scheme: str
    host: str
    port: int
    path: str
    ips: list


def check_url(url, deadline):
    """The parts of a link whose scheme is http(s), port 80 or 443, and whose every address is public."""
    if deadline.left() <= 0:
        raise FetchError(TIMED_OUT)
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise FetchError("Ссылка не разобралась: нужен адрес вида https://...") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchError("Ссылка должна начинаться с http:// или https:// и называть сервер")
    if parts.username is not None or parts.password is not None:
        raise FetchError("В ссылке не должно быть имени и пароля")
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    if port not in ALLOWED_PORTS:
        raise FetchError("В ссылке можно указать только порт " + " или ".join(map(str, ALLOWED_PORTS)))
    ips = resolve_in_time(parts.hostname, port, deadline)
    if not ips or not all(is_public(ip) for ip in ips):
        raise FetchError("Ссылка ведёт во внутреннюю сеть или на служебный адрес: сервер ходит "
                         "только по публичным адресам")
    target = (parts.path or "/") + ("?" + parts.query if parts.query else "")
    return Target(parts.scheme, parts.hostname, port, quote(target, safe="/?=&%:@!$'()*+,;~-._[]"), ips)


def request_any(target, deadline):
    """(connection, response) from the first checked address that answers."""
    for ip in target.ips:
        conn = make_connection(target.scheme, target.host, ip, target.port, deadline)
        try:
            conn.request("GET", target.path, headers=FETCH_HEADERS)
            return conn, conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            if deadline.expired or isinstance(exc, TimeoutError):
                raise
    raise FetchError("Сервер по ссылке не отвечает")


def read_limited(response, limit, deadline):
    """The body, at most limit bytes: the announced size and then every piece are checked."""
    too_big = FetchError(f"Файл по ссылке больше {limit / MB:g} МБ: отправьте его через POST /jobs")
    announced = response.getheader("Content-Length") or ""
    if announced.isdigit() and int(announced) > limit:
        raise too_big
    data = bytearray()
    while deadline.left() > 0:
        chunk = response.read(min(CHUNK, limit + 1 - len(data)))
        if not chunk:
            break
        data += chunk
        if len(data) > limit:
            raise too_big
    else:
        raise FetchError(TIMED_OUT)
    if deadline.expired:  # the watchdog shut the socket: the end of the body is not the end
        raise FetchError(TIMED_OUT)
    if announced.isdigit() and len(data) != int(announced):
        raise FetchError("Загрузка по ссылке оборвалась")
    return bytes(data)


@dataclass
class Fetched:
    data: bytes
    url: str  # where the body came from, after the redirects
    disposition: str | None


def follow(url, limit, deadline):
    """The redirects, one checked hop at a time, up to the body."""
    for _ in range(MAX_REDIRECTS + 1):
        target = check_url(url, deadline)
        conn, response = request_any(target, deadline)
        try:
            if response.status in REDIRECTS:
                where = response.getheader("Location")
                if not where:
                    raise FetchError("Сервер перенаправил без адреса")
                url = urljoin(url, where)
                continue
            if response.status != 200:
                raise FetchError(f"Сервер по ссылке ответил кодом {response.status}")
            return Fetched(read_limited(response, limit, deadline), url,
                           response.getheader("Content-Disposition"))
        finally:
            response.close()
            conn.close()
    raise FetchError(f"Больше {MAX_REDIRECTS} перенаправлений подряд")


def fetch(url, limit):
    """Take the file behind a link: public addresses only, redirects checked, size and time cut."""
    deadline = Deadline(FETCH_TIMEOUT)
    try:
        return follow(url, limit, deadline)
    except (OSError, http.client.HTTPException) as exc:
        timed_out = deadline.expired or isinstance(exc, TimeoutError)
        raise FetchError(TIMED_OUT if timed_out else "Загрузка по ссылке оборвалась") from None
    finally:
        deadline.done()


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


def take_pieces(pieces, budget):
    """(text, count, cut): the longest start of pieces [(page, text)] that fits the budget. When
    the first piece alone does not fit, its start is given instead and cut is True."""
    used, taken = 0, []
    for _, piece in pieces:
        if used + len(piece) > budget:
            if not taken:
                return piece[:budget], 1, True
            break
        taken.append(piece)
        used += len(piece)
    return "".join(taken), len(taken), False


def answer(lead, pieces, from_page, to_page, last):
    """One window of a file: the lead (the head of the file) and the pieces [(page, text)] of the
    pages from_page..to_page, at most ANSWER_MAX chars. Short of room it gives fewer pages and says
    where to go on (next_page, note); a page too long by itself is cut and the note says so.
    last is the last page the file has."""
    body, count, cut = take_pieces(pieces, max(ANSWER_MAX - len(lead), ANSWER_MAX // 2))
    reply = {"from_page": from_page, "to_page": to_page, "text": lead + body}
    if cut or count < len(pieces):
        reply["to_page"] = pieces[count - 1][0]
    reply["next_page"] = (pieces[count][0] if count < len(pieces) and not cut
                          else reply["to_page"] + 1 if reply["to_page"] < last else None)
    if cut:
        reply["note"] = (f"Страница {reply['to_page']} длиннее {ANSWER_MAX} знаков, дана её начальная часть. "
                         "Целиком — в zip через GET /jobs/{id}/result.")
    elif count < len(pieces):
        reply["note"] = (f"Ответ не больше {ANSWER_MAX} знаков: отданы страницы {from_page}–{reply['to_page']}, "
                         f"продолжайте с from_page={reply['next_page']}.")
    return reply


def document_window(text, from_page, to_page):
    head, pages = split_pages(text)
    if not pages:  # no marks: the whole text is one page; a long one is cut, and the answer says so
        pages, head = {1: head}, ""
    total = max(pages)
    if from_page > total:
        raise ToolError(f"В файле всего {total} стр., страницы {from_page} нет")
    to_page = min(to_page, total)
    pieces = [(n, pages[n]) for n in sorted(pages) if from_page <= n <= to_page]
    reply = answer(head if from_page <= min(pages) else "", pieces, from_page, to_page, total)
    return {**reply, "total_pages": total}


def review_window(text, from_page, to_page):
    head, by_page = [], {}
    for line in text.splitlines(keepends=True):
        row = REVIEW_ROW.match(line)
        if row is None:
            head.append(line)
        else:
            by_page[int(row.group(1))] = by_page.get(int(row.group(1)), "") + line
    pieces = [(n, by_page[n]) for n in sorted(by_page) if from_page <= n <= to_page]
    reply = answer("".join(head), pieces, from_page, to_page, max(by_page, default=0))
    doubts = sum(1 for line in reply["text"].splitlines() if REVIEW_ROW.match(line))
    if not pieces:
        reply["text"] += "На этих страницах сомнений нет.\n"
    return {**reply, "doubts": doubts}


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
    if job["state"] == "deleted" or (job["state"] == "done" and expired(job, now())):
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
    server = MCPServer("docs-rentgen", log_level="WARNING", instructions=(  # not the INFO of the whole process
        "Разбор документов (PDF, сканы, картинки, Word, Excel, чертежи DWG и DXF) в Markdown по страницам. "
        "Отправьте документ (submit_document), дождитесь state=done (job_status), "
        "читайте document.md и review.md по страницам (read_document, read_review)."))
    readers = {"document": read_pages(jobs, "document.md", document_window),
               "review": read_pages(jobs, "review.md", review_window)}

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
            box: Annotated[str | None, Field(description="Только для чертежей DWG и DXF: рамка "
                           "«x0 y0 x1 y1» в координатах модели. В опись и картинки модели попадают "
                           "объекты, чей габарит её пересекает. Листы не режутся.")] = None,
    ) -> dict[str, Any]:
        if bool(url) == bool(content_base64):
            raise ToolError("Нужно что-то одно: url, либо content_base64 вместе с filename")
        if tier not in TIERS:
            raise ToolError("tier — одно из " + ", ".join(TIERS))
        try:
            frame = core.parse_box(box) if box and box.strip() else None
        except ValueError as exc:
            raise ToolError(f"box: {exc}") from None
        if len(await run_in_threadpool(jobs.list, ("queued",))) >= settings.max_queue:  # as the API: before any download
            raise ToolError("Очередь заполнена, попробуйте позже")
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
            job_id = await run_in_threadpool(jobs.submit, CLIENT.get(), [(name, data)], tier, TEXT_OCR[0], frame)
        except QueueFull:
            raise ToolError("Очередь заполнена, попробуйте позже") from None
        except ValueError:
            raise ToolError("Задание не принято: проверьте имя файла и tier") from None
        return {"id": job_id, "state": "queued"}

    submit_document.__doc__ = (
        "Отправить документ на разбор: по ссылке или небольшим файлом прямо в запросе (base64). "
        "Возвращает номер задания: дальше спрашивайте job_status, пока state не станет done, потом "
        f"читайте текст через read_document и read_review. Файлы больше {settings.mcp_max_mb:g} МБ "
        "сюда не влезают: отправьте их через POST /jobs. В ссылке — только порты 80 и 443.")
    server.add_tool(audited(submit_document))

    @server.add_tool
    @audited
    async def job_status(id: Annotated[str, Field(description="Номер задания из submit_document.")]
                         ) -> dict[str, Any]:
        """Состояние задания: queued (в очереди), running (в работе), done (готово), failed (ошибка,
        причина в message), deleted (удалено). Для done видно файлы, страницы, число сомнений и
        срок хранения result_until. Видны только свои задания. lane — очередь задания: light (одни
        чертежи и офисные файлы, без видеокарты) или heavy (остальное, ждёт видеокарту); position —
        место в очереди своей полосы. progress — ход задания в работе (у других состояний null):
        stage — этап (mineru — разбор, blocks — чтение сомнительных блоков, merge — сборка), file и
        files — номер файла и сколько их (на этапе mineru files — сколько файлов идёт в MinerU, без
        чертежей), name — имя файла, page и pages — страница, blocks_done и
        blocks — прочитано блоков из всех; пустые ключи не передаются. at — когда ход записан (UTC,
        пишется не чаще раза в 2 секунды): если at давно не меняется, задание долго идёт одним шагом."""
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
    tool.__doc__ = (f"Прочитать {title} — страницами: не больше {PAGES_MAX} страниц и {ANSWER_MAX} знаков "
                    "за вызов (по умолчанию с первой страницы). Страницы размечены метками вида "
                    "<!-- стр. N -->. Задание должно быть в состоянии done. В ответе next_page — с какой "
                    "страницы читать дальше (пусто, когда конец), note — если ответ пришлось сократить: "
                    "там сказано, что и как дочитать.")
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
    with a plain JSON answer; nothing is kept between requests. One session manager serves every
    request: api.make_app runs it for the life of the application (lifespan)."""

    def __init__(self, settings, jobs):
        self.settings = settings
        server = build_server(settings, jobs)
        # The SDK's own app is not mounted (it has no key check): building it makes the session
        # manager, which is all /mcp needs. No Host checks: the service runs behind any name.
        server.streamable_http_app(
            json_response=True, stateless_http=True,
            max_request_body_size=int(settings.mcp_max_mb * MB) * 4 // 3 + BODY_SLACK,
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))
        self.manager = server.session_manager

    def lifespan(self):
        """The context the application runs in: the session manager is up inside it."""
        return self.manager.run()

    async def __call__(self, scope, receive, send):
        client = api.client_of(Request(scope), self.settings)  # raises the 401 answer
        token = CLIENT.set(client)
        try:
            await self.manager.handle_request(scope, receive, send)
        finally:
            CLIENT.reset(token)


def routes(settings, jobs):
    return [Route("/mcp", Endpoint(settings, jobs))]
