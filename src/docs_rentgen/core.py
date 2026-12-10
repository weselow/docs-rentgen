"""PDF, pictures, office files -> page-addressed Markdown with a list of doubts to check.

The command sends the files to the docs-rentgen service (docs/SERVICE.md) as one job
(--server; the client key comes from RENTGEN_KEY), waits and unpacks the result zip into
the output folder, a folder per file. The service runs this module's pipeline next to the
GPU: MinerU 4.3 lays out the page and reads tables with its VLM well, but its line OCR
knows only Chinese/English: Cyrillic text on scans comes back as ": 3". So:
- text blocks with no native text layer underneath are re-read by RapidOCR
  (the Cyrillic PP-OCRv5 model); blocks where it is unsure go to
  PaddleOCR-VL, unless that reading looks invented;
- numbers in every table are checked against an independent reading
  (native words or OCR lines inside the table box);
- text that MinerU left out of every block is appended to its page;
- chart "data" guessed by the VLM is dropped, charts and images become links.
Without the service, --mineru-zip assembles the folder of one file from a MinerU zip
that is already made (RapidOCR only: nothing here reads blocks with PaddleOCR-VL).
Sources are read only.
"""
from __future__ import annotations

import argparse
import base64
import bisect
import collections
import contextlib
import html
import io
import http.client
import importlib.metadata
import importlib.resources
import json
import math
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf as fitz
import xlrd

from . import __version__
from .ocr import OCR, page_info, render, sha256

KEY_ENV = "RENTGEN_KEY"  # the client key of the service; its address is --server, no variable
POLL_S = 5      # s between two looks at the job's state
POLL_FAILS = 3  # state requests without an answer in a row: the service is gone
TIMEOUT_S = 60  # s per request: to connect, and for every piece of the answer
REPO = "git+https://github.com/weselow/docs-rentgen"  # what uv tool install takes, @commit after it
COMMIT = re.compile(r"[0-9a-f]{7,40}")  # a git commit, as the deploy builds the image (RENTGEN_VERSION)
PROBE_JOB = "0" * 32  # GET /jobs/{this}: no such job; 404 means the key was taken, 401 that it was not
STATE_RU = {"queued": "в очереди", "running": "в работе", "done": "готово",
            "failed": "ошибка", "deleted": "удалено"}  # the states of docs/SERVICE.md
STAGES = {"mineru": "MinerU", "blocks": "чтение блоков", "merge": "сборка"}  # Progress stage -> words
VL_MAX_SIDE = 2000  # office pictures are halved to this long side (an A4 block at 240 dpi is ~1950 px)
VL_BELOW = 0.85  # PaddleOCR-VL re-reads a scan block whose weakest RapidOCR line is below this
VERSION = 1

PICTURES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}  # MinerU reads them; fitz opens as 1 page
OFFICE = {".docx", ".doc", ".xlsx", ".xls", ".odt", ".ods", ".odp"}            # MinerU reads them without OCR
DRAWINGS = {".dwg", ".dxf"}  # not MinerU: drawing.py lists the DXF model; a DWG goes through dwg_to_dxf first
SOURCES = {".pdf"} | PICTURES | OFFICE | DRAWINGS
DROP = {"page_number", "aside_text"}          # page numbers, the frame's side column
VISUAL = {"image", "chart"}
EDGE = {"header", "footer"}                   # repeated ones are kept once
NUM = re.compile(r"\d+(?:[.,]\d+)*")
DIGIT_RUN = re.compile(r"(?<![\d.,])\d{9,20}(?![.,]?\d)")
REQUISITE = {10: "ИНН", 12: "ИНН", 13: "ОГРН", 15: "ОГРНИП"}  # 9 and 20 digits: by label
INN_W = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
ACCOUNT_W = (7, 1, 3) * 8
LOOKALIKE = str.maketrans("ABCEHKMOPTXacekopxy", "АВСЕНКМОРТХасекорху")  # OCR: «KПП», «ИHH»
KPP_LABEL = re.compile(r"кпп\W{0,3}(?:\d{10,12}\s*/\s*)?$")             # also «ИНН/КПП a/b»
ID_LABEL = re.compile(r"(огрнип|огрн|инн)(?:\W{0,3}кпп)?\W{0,3}$")        # ИНН, ОГРН, ОГРНИП
ID_LENGTHS = {"инн": (10, 12), "огрн": (13,), "огрнип": (15,)}
ACCOUNT_LABEL = re.compile(r"(?:[рк]\s*/\s*сч?|расч\S*|корр?\S*|сч[её]т\S*)\W{0,3}$")
SOURCE = {"ocr": "RapidOCR", "ocr-vl": "PaddleOCR-VL", "table": "MinerU VLM"}
VL_CUT = "cut at the token limit"  # vl_rejected for an answer the reader did not finish
SUSPECT_RU = {VL_CUT: "оборван на пределе длины",
              "foreign letters": "чужие буквы",
              "Latin where RapidOCR reads Cyrillic": "латиница там, где RapidOCR читает кириллицу",
              "odd symbols": "знак замены или китайские скобки",
              "Latin and Cyrillic in one word": "латиница и кириллица в одном слове",
              "a phrase repeats": "одна фраза повторяется, модель зациклилась"}


# --- the service (docs/SERVICE.md) ---------------------------------------


class ServiceError(Exception):
    """The run cannot go on; the text is for the user and never holds the key. status: the
    HTTP status of a refusal, None when there was none."""

    def __init__(self, text, status=None):
        super().__init__(text)
        self.status = status


class Unavailable(ServiceError):
    """No answer from the service: connection, name, timeout, a 5xx. Worth another look."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A 30x is never followed: urllib would send the key to wherever Location points."""

    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


class Client:
    """The service for one run. The key is used in request() alone, in the Authorization
    header: it gets into no message, no exception and onto no screen (so no dataclass:
    its repr would show the key)."""

    def __init__(self, address, key):
        self.address, self.key = address.rstrip("/"), key

    def submit(self, files, fields):
        """POST /jobs with all the files: the new job {"id", "state", "position"}."""
        body, boundary = multipart(files, fields)
        return self.job(self.ask("POST", "/jobs", body, f"multipart/form-data; boundary={boundary}"))

    def state(self, job_id):
        """GET /jobs/{id}."""
        return self.job(self.ask("GET", f"/jobs/{job_id}"))

    def result(self, job_id, path):
        """GET /jobs/{id}/result: the zip is written to the file path piece by piece."""
        self.call(self.request("GET", f"/jobs/{job_id}/result"), save=path)

    def job(self, answer):
        """The answer as a job of docs/SERVICE.md: with an id and one of its states."""
        if not isinstance(answer.get("id"), str) or not answer["id"] \
                or answer.get("state") not in STATE_RU:
            raise ServiceError(f"Сервис {self.address} ответил тем, что не похоже на задание "
                               f"(id={answer.get('id')!r}, state={answer.get('state')!r})")
        return answer

    def ask(self, method, path, body=None, content_type=None):
        """A request whose answer must be a JSON object."""
        data = self.call(self.request(method, path, body, content_type))
        try:
            answer = json.loads(data)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise ServiceError(f"Сервис {self.address} ответил на {method} {path} не JSON: "
                               "это не сервис docs-rentgen или между ними другой сервер")
        return answer

    def request(self, method, path, body=None, content_type=None):
        """A ready request; the key goes into its header here and nowhere else."""
        headers = {"Authorization": f"Bearer {self.key}"}
        if content_type:
            headers["Content-Type"] = content_type
        return urllib.request.Request(self.address + path, data=body, method=method,
                                      headers=headers)

    def call(self, request, save=None):
        """Sends the request. Returns the body of the answer, or None when it is written to
        the file save. Unavailable: no answer, worth another try. ServiceError: the service
        refused, with its message."""
        try:
            with OPENER.open(request, timeout=TIMEOUT_S) as answer:
                if save is None:
                    return answer.read()
                with open(save, "wb") as f:
                    shutil.copyfileobj(answer, f)
                return None
        except urllib.error.HTTPError as exc:
            raise refused(exc, self.address) from None
        except (OSError, http.client.HTTPException) as exc:  # URLError wraps the first kind
            raise Unavailable(f"Сервис {self.address} недоступен: "
                              f"{getattr(exc, 'reason', exc)}") from exc


def multipart(files, fields):
    """The multipart/form-data body of POST /jobs and its boundary: the fields first, then
    the files, each under its own name."""
    boundary = "----docs-rentgen" + secrets.token_hex(16)
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
             .encode() for name, value in fields.items()]
    for path in files:
        name = path.name.replace("\\", "\\\\").replace('"', '\\"')  # a quoted-string of RFC 7578
        parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                  f'filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'
                  .encode("utf-8"), path.read_bytes(), b"\r\n"]
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), boundary


def answer_of(exc):
    """The JSON {"error", "message"} the service sent with an error status, or {}."""
    try:
        answer = json.loads(exc.read() or b"")
    except (OSError, ValueError):  # not JSON, or the body no longer comes
        return {}
    return answer if isinstance(answer, dict) else {}


def refused(exc, address):
    """The error for a refusal with a status: the service's own message when it sent its
    JSON (docs/SERVICE.md), else the HTTP reason. From 500 on it may pass (a restart behind
    another server): Unavailable, so that polling may look again."""
    answer = answer_of(exc)
    code = f" ({answer['error']})" if answer.get("error") else ""
    message = answer.get("message") or exc.reason
    if 300 <= exc.code < 400:  # never followed: the key must not leave for another address
        return ServiceError(f"Сервис {address} ответил перенаправлением на "
                            f"{exc.headers.get('Location', '(адрес не указан)')}, перенаправления "
                            "не поддерживаются — укажите адрес в --server точно")
    if exc.code == 401:  # a key is always sent: the service does not know this one
        return ServiceError(f"Сервис {address} не принял ключ из {KEY_ENV}: 401{code}. {message}", 401)
    text = f"Сервис {address} ответил {exc.code}{code}: {message}"
    return Unavailable(text, exc.code) if exc.code >= 500 else ServiceError(text, exc.code)


def parse_box(text):
    """The box of a job «x0 y0 x1 y1» (model coordinates of a drawing) -> [x0, y0, x1, y1], floats.
    Numbers are split by blanks; a decimal comma is read as a point. ValueError on anything else."""
    try:
        box = [float(v.replace(",", ".")) for v in str(text).split()]
    except ValueError:
        raise ValueError("рамка — четыре числа через пробел: x0 y0 x1 y1") from None
    if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("рамка — четыре числа x0 y0 x1 y1, где x0 меньше x1 и y0 меньше y1")
    return box


def own_version():
    """The command's version: the commit it was installed from (uv tool install git+…@commit
    writes it into direct_url.json), else the package version (an editable or wheel install)."""
    try:
        direct = json.loads(importlib.metadata.distribution("docs-rentgen").read_text("direct_url.json")
                            or "{}")
    except (importlib.metadata.PackageNotFoundError, ValueError):
        direct = {}
    vcs = direct.get("vcs_info") if isinstance(direct, dict) else None
    commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
    return commit if isinstance(commit, str) and commit else __version__


def versions_differ(own, service):
    """Whether the command and the service are built from different commits; None when one of
    them is no commit (a package version, an image built by hand: dev) and they cannot be compared.
    A short commit is the same as the full one it begins."""
    if not (isinstance(service, str) and COMMIT.fullmatch(own) and COMMIT.fullmatch(service)):
        return None
    return not (own.startswith(service) or service.startswith(own))


def update_hint(service):
    """How to put the command on the service's commit."""
    return f"uv tool install --force {REPO}@{service}"


def version_warning(client):
    """A WARNING in stderr when the command and the service differ; the run goes on. A command
    not installed from git has nothing to compare, so it does not ask. A /health that fails is
    left to the job request after it: that one says what is wrong."""
    own = own_version()
    if not COMMIT.fullmatch(own):
        return
    try:
        service = client.ask("GET", "/health").get("version")
    except ServiceError:
        return
    if versions_differ(own, service):
        print(f"WARNING: the command is {own[:12]}, the service is {service[:12]}; the result may "
              f"differ from what the docs say. Update the command: {update_hint(service)}",
              file=sys.stderr, flush=True)


def serve(args, key):
    """A run through the service: all the files in one job, then the job's zip into args.out,
    a folder per file, and a JSON line per file. The job is left on the service (the dashboard
    shows it; the term deletes it), so there is no DELETE."""
    client = Client(args.server, key)
    version_warning(client)
    fields = {"tier": args.tier, "text_ocr": args.text_ocr}
    if args.box:
        fields["box"] = " ".join(repr(v) for v in args.box)
    job = wait_job(client, client.submit(args.pdfs, fields))
    if job["state"] != "done":
        raise ServiceError(job_error(job))
    unpack(client, job["id"], args.out)
    print_lines(reports_of(args.pdfs, args.out))


def wait_job(client, job):
    """Waits for the job to end and returns it, printing each new state, the place in the
    queue and the progress of a running job included. A look that gets no answer is tried again after POLL_S with a WARNING;
    POLL_FAILS of them in a row end the wait."""
    shown, failures = None, 0
    while True:
        if (line := f"Задание {job['id']}: {state_ru(job)}") != shown:
            print(line, flush=True)
            shown = line
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(POLL_S)
        try:
            job = client.state(job["id"])
            failures = 0
        except Unavailable as exc:
            failures += 1
            if failures >= POLL_FAILS:
                raise ServiceError("Предел сбоев подряд при опросе состояния "
                                   f"({POLL_FAILS}) исчерпан. {exc}") from exc
            print(f"WARNING: no job state ({failures}/{POLL_FAILS} in a row), trying again "
                  f"in {POLL_S} s: {exc.__cause__ or exc}", file=sys.stderr, flush=True)


def state_ru(job):
    """«в очереди, место 2», «в работе · MinerU · 2 файла, 9 стр.», «готово»: the state of a job
    in words, with the progress of a running one (docs/SERVICE.md) but never its file's name."""
    text = STATE_RU.get(job["state"], job["state"])
    if job.get("position") is not None:
        return f"{text}, место {job['position']}"
    progress = job.get("progress")
    if job["state"] == "running" and isinstance(progress, dict):
        return " · ".join([text, *where(progress)])
    return text


def plural(n, one, few, many):
    """1 страница, 2 страницы, 5 страниц."""
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} {one}"
    return f"{n} {few}" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else f"{n} {many}"


def count(progress, key, least=1):
    """An int of progress not below least, or None: an old or foreign row may hold anything."""
    value = progress.get(key)
    return value if type(value) is int and value >= least else None


def of(k, n):
    """2 из 3, or 2 alone when the total is unknown."""
    return f"{k} из {n}" if n else str(k)


def file_part(progress, stage):
    """[файл 2 из 3]; on the stage of MinerU, one call for all the files: [их число, страницы]."""
    file, files, pages = count(progress, "file"), count(progress, "files"), count(progress, "pages")
    if file:
        return ["файл " + of(file, files)]
    if stage == "mineru" and files:
        return [plural(files, "файл", "файла", "файлов") + (f", {pages} стр." if pages else "")]
    return []


def where(progress):
    """The parts of a progress line before its age: the stage, the file, the page, the blocks.
    Each is said only when its keys are sound; the name of the file never."""
    stage = progress.get("stage")
    word = STAGES.get(stage) if isinstance(stage, str) else None
    page, pages = count(progress, "page"), count(progress, "pages")
    done, blocks = count(progress, "blocks_done", 0), count(progress, "blocks")
    parts = file_part(progress, stage)
    if page:
        parts.append("стр. " + of(page, pages))
    if done is not None and blocks:
        if stage == "blocks" and word:
            word += " " + of(done, blocks)  # чтение блоков 120 из 300
        else:
            parts.append("блоки " + of(done, blocks))
    return [word] + parts if word else parts


def job_error(job):
    """Why the job has no result: failed, with the service's code and message, or deleted."""
    text = f"Задание {job['id']}: {state_ru(job)}"
    return f"{text} ({job['error']}): {job['message']}" if job.get("error") else text


def unpack(client, job_id, out):
    """Fetches the result of the job into a temporary file and extracts it into out. A member that would land
    outside out makes the whole zip an error: nothing is written then."""
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "result.zip"
        client.result(job_id, archive)
        try:
            with zipfile.ZipFile(archive) as z:
                outside = [name for name in z.namelist() if not inside(name, out)]
                if outside:
                    raise ServiceError("Результат задания содержит путь вне папки вывода "
                                       f"({outside[0]!r}): ничего не распаковано")
                z.extractall(out)
        except zipfile.BadZipFile as exc:
            raise ServiceError(f"Результат задания {job_id} — не zip или повреждён: {exc}") from exc
        except OSError as exc:
            raise ServiceError(f"Не удалось распаковать результат в {out}: {exc}") from exc


def inside(name, out):
    """True when the zip member lands under out and nowhere else: its path is relative
    (no leading separator, no drive letter), has no "." or ".." part ("\" is a separator
    too) and resolves under out even through a symlink."""
    parts = name.replace("\\", "/").split("/")
    plain = all(part not in (".", "..") for part in parts)
    relative = not name.startswith(("/", "\\")) and not os.path.splitdrive(name)[0]
    return plain and relative and out.joinpath(*parts).resolve().is_relative_to(out.resolve())


def reports_of(pdfs, out):
    """report.json of every file of the command line, from out/<stem>/, in its order. A file
    without a readable one gets a WARNING and no line: nothing is made up for it."""
    found = []
    for pdf in pdfs:
        try:
            report = json.loads((out / pdf.stem / "report.json").read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as exc:
            print(f"WARNING: no readable report.json for {pdf.name!r}: {exc}; no line for it",
                  file=sys.stderr, flush=True)
        else:
            found.append(report)
    return found


def print_lines(reports):
    """One JSON line per report."""
    for report in reports:
        print(json.dumps(line_of(report), ensure_ascii=False), flush=True)


def line_of(report):
    """The JSON line of one file: what the report has and nothing made up. merge_s is in a
    local report only: the report.json of the service carries no step times."""
    line = {key: report[key] for key in ("source", "pages", "counts") if key in report}
    if "table_checks" in report:
        line["tables"] = len(report["table_checks"])
        line["tables_flagged"] = sum(bool(c["missing"] or c["extra"]) for c in report["table_checks"])
    for key, name in (("uncovered", "pages_uncovered"), ("review", "review")):
        if key in report:
            line[name] = len(report[key])
    if "merge_s" in report:
        line["merge_s"] = report["merge_s"]
    return line


# --- MinerU batch ---------------------------------------------------------

def mineru_tier(paths, tier):
    """MinerU 4.3 takes office files only at tier flash; a batch of office files alone gets it.
    A mixed batch keeps the chosen tier (office files pass inside it). The service's
    engines.py calls it too."""
    if paths and all(Path(p).suffix.lower() in OFFICE for p in paths):
        return "flash"
    return tier


# --- MinerU JSON helpers -------------------------------------------------

def spans_text(content):
    """Text of a block's spans; sub-blocks (with their own bbox) are skipped."""
    if isinstance(content, str):
        return content
    parts = []
    for el in content or []:
        if not isinstance(el, dict) or "bbox" in el:
            continue
        inner = el.get("content")
        if el.get("type") in ("equation_inline", "inline_equation") and isinstance(inner, str):
            parts.append(f"${inner}$")
        else:
            parts.append(spans_text(inner))
    return "".join(parts)


def sub_blocks(block):
    return [el for el in block.get("content") or [] if isinstance(el, dict) and "bbox" in el]


def numbers(text, decimals_only=False):
    """Comparable numbers: decimal ones or 2+ digits; 1,90 == 1.90.
    Against OCR only decimals count: OCR splits and merges short integers too often."""
    found = (m.replace(",", ".") for m in NUM.findall(text or ""))
    return collections.Counter(n for n in found if "." in n or (len(n) > 1 and not decimals_only))


LATEX_CMD = re.compile(r"\\(?:underline|overline|text|textbf|textit|mathrm|mathbf)\b\s*")
DOLLARS = re.compile(r"(\${1,2})([^$]+)\1")  # PaddleOCR-VL wraps a whole answer in `$…$`/`$$…$$`
GREEK_CMD = re.compile(r"\\(Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)(?![A-Za-z])")
GREEK_OF = {"Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
            "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω"}  # «\Lambda_KT»: a letter, not markup
GREEK_CAPS = str.maketrans("ΓΠΦΛ", "ГПФЛ")  # PaddleOCR-VL: «ΓΠ3У», «РΦ» in Russian lines
CYR = re.compile(r"[А-Яа-яЁё]")
NON_CYR = re.compile(r"[A-Za-zΑ-Ωα-ω]")


def clean_vl(text):
    """PaddleOCR-VL wraps some words in LaTeX (\\(\\underline\\text{info@...}\\)) and sometimes
    the whole answer in `$…$`, and writes Greek capitals for Cyrillic ones. Unwrap LaTeX and
    the dollars around everything (a `$` inside is a price: «100 $»), fix those capitals
    in Russian lines."""
    text = text or ""
    if m := DOLLARS.fullmatch(text.strip()):
        text = m.group(2)  # group 1 is the dollars themselves
    if "\\" in text:
        text = GREEK_CMD.sub(lambda m: GREEK_OF[m.group(1)], text)
        text = re.sub(r"[{}]", "", LATEX_CMD.sub("", text))
        text = re.sub(r"\\[()\[\]]", "", text)
    lines = []
    for ln in text.splitlines():
        fixed = ln.translate(GREEK_CAPS)
        if CYR.search(ln) and len(CYR.findall(fixed)) > len(NON_CYR.findall(fixed)):
            ln = fixed
        lines.append(" ".join(ln.split()))
    return "\n".join(lines).strip()


ALLOWED_LETTER = re.compile(r"[А-Яа-яЁёA-Za-zα-ω]")
LATIN = re.compile(r"[A-Za-z]")
ODD_SYMBOL = re.compile(r"[\ufffd\u3008-\u3011]")  # replacement char, CJK brackets «《》»
WORD_OF_LETTERS = re.compile(r"[^\W\d_]+")
TWINS = {chr(c) for pair in LOOKALIKE.items() for c in pair}  # «C» and «С» read the same
LOOP_SPAN, LOOP_TIMES = 12, 3  # a looping reader repeats a phrase: 2300 chars for 114


def mostly_cyrillic(text):
    letters = sum(c.isalpha() for c in text)
    return letters > 0 and len(CYR.findall(text)) >= 0.6 * letters


def mixed(word):
    """Latin and Cyrillic in one word, lookalike twins aside («кульty», not «Cт3»)."""
    rest = [c for c in word if c not in TWINS]
    return any(LATIN.match(c) for c in rest) and any(CYR.match(c) for c in rest)


def loops(vl, rapid):
    """A span of LOOP_SPAN chars with a letter that the answer repeats LOOP_TIMES times, at
    least twice as often as RapidOCR: the reader looped. A phrase of the text («в соответствии
    с» three times, one misread by RapidOCR), dot leaders and a repeating column stay."""
    vl, rapid = " ".join(vl.split()), " ".join(rapid.split())
    for i in range(len(vl) - LOOP_SPAN + 1):
        span = vl[i:i + LOOP_SPAN]
        times = vl.count(span)
        if times >= LOOP_TIMES and times >= 2 * rapid.count(span) and any(c.isalpha() for c in span):
            return True
    return False


def vl_suspect(vl, rapid):
    """Why PaddleOCR-VL's reading of a block is not to be trusted, or None.
    On stamps and bad scans it invents text: Mongolian or Thai letters
    («бүс сурсөн хөлс»), English («MALL ORTHOPEDICAL MEDICAL HOSPITAL»),
    Latin where RapidOCR sees Russian («ACCOUMAFFR» for «АССОЦИАЦИЯ», «NCTO» for «исто»),
    a word half Latin («кульty»), and it loops on a phrase."""
    if vl.translate(LOOKALIKE) == rapid.translate(LOOKALIKE):
        return None  # «pH» for «рН»: the same reading
    letters = [c for c in vl if c.isalpha()]
    if any(not ALLOWED_LETTER.match(c) for c in letters):
        return "foreign letters"
    if ODD_SYMBOL.search(vl):
        return "odd symbols"
    if mostly_cyrillic(rapid) and letters and len(LATIN.findall(vl)) > 0.6 * len(letters):
        return "Latin where RapidOCR reads Cyrillic"
    if any(mixed(w) for w in WORD_OF_LETTERS.findall(vl)):
        return "Latin and Cyrillic in one word"
    if loops(vl, rapid):
        return "a phrase repeats"
    return None


def weighted(digits, weights):
    return sum(int(d) * w for d, w in zip(digits, weights))


def checksum_ok(run):
    """ИНН 10/12 and ОГРН 13 / ОГРНИП 15 carry a control digit: a misread one rarely fits."""
    if len(run) == 10:
        return weighted(run, INN_W[2:]) % 11 % 10 == int(run[9])
    if len(run) == 12:
        return all(weighted(run[:n], INN_W[11 - n:]) % 11 % 10 == int(run[n]) for n in (10, 11))
    return int(run[:-1]) % (11 if len(run) == 13 else 13) % 10 == int(run[-1])


def account_ok(account, bik):
    """Central Bank key of a settlement (БИК tail) or correspondent (0 + БИК[4:6]) account."""
    return any(weighted(p + account, ACCOUNT_W) % 10 == 0 for p in (bik[-3:], "0" + bik[4:6]))


def requisite_name(run, before, biks):
    """КПП and accounts need their label (or a БИК they fit); ИНН and ОГРН a valid checksum."""
    label = before[-40:].translate(LOOKALIKE).lower()
    if len(run) == 9:
        return "КПП" if KPP_LABEL.search(label) else "БИК" if run.startswith("04") else None
    if len(run) == 20:
        fits = any(account_ok(run, b) for b in biks) or ACCOUNT_LABEL.search(label)
        return "счёт" if fits else None
    return REQUISITE[len(run)] if len(run) in REQUISITE and checksum_ok(run) else None


def requisites(text):
    """Bank and registry numbers: ИНН 10/12 digits, ОГРН 13, ОГРНИП 15, КПП 9, БИК 9
    starting with 04, accounts 20. Numbers split by spaces are not glued together.
    Both readers miss digits on stamps: such numbers are always checked against the PDF."""
    text = text or ""
    runs = [(m.group(), m.start()) for m in DIGIT_RUN.finditer(text)]
    biks = [r for r, _ in runs if len(r) == 9 and r.startswith("04")]
    found = []
    for run, at in runs:
        name = requisite_name(run, text[:at], biks)
        if name:
            found.append(f"{name} {run}")
    return found


def misread_requisites(text):
    """ИНН, ОГРН, ОГРНИП right after their label whose control digit does not fit:
    most likely a digit misread by OCR. Without the label such a number is not reported."""
    text = text or ""
    found = []
    for m in DIGIT_RUN.finditer(text):
        run = m.group()
        label = ID_LABEL.search(text[:m.start()][-40:].translate(LOOKALIKE).lower())
        if label and len(run) in ID_LENGTHS[label.group(1)] and not checksum_ok(run):
            found.append(f"{REQUISITE[len(run)]} {run}")
    return found


def requisite_reason(readings):
    """review.md reason for requisites in any reading {reader: text}, or None."""
    def unique(find):
        return list(dict.fromkeys(r for text in readings.values() for r in find(text)))

    parts = []
    if found := unique(requisites):
        parts.append(f"реквизиты: {', '.join(found)} — сверить по PDF")
    if misread := unique(misread_requisites):
        parts.append(f"{', '.join(misread)}: контрольная цифра не сходится — "
                     "вероятно, ошибка чтения, сверить по PDF")
    return "; ".join(parts) or None


def vl_doubt(extra):
    """(kind, reason) for review.md when PaddleOCR-VL was rejected or disagrees on numbers."""
    if "vl_rejected" in extra:
        return ("vl_rejected", f"ответ PaddleOCR-VL отброшен ({SUSPECT_RU[extra['vl_rejected']]}),"
                               " в тексте — RapidOCR")
    if "numbers_differ" in extra:
        d = extra["numbers_differ"]
        return ("numbers_differ", f"числа разошлись: PaddleOCR-VL {', '.join(d['vl']) or '—'}; "
                                  f"RapidOCR {', '.join(d['rapidocr']) or '—'}")
    return None


def block_key(page_no, bbox):
    return f"p{page_no:04d}_" + "_".join(f"{v:.4f}" for v in bbox)


def is_stamp(html_text):
    """The drawing frame's title block (Изм. Кол.уч Лист № Подпись Дата)."""
    return (all(w in html_text for w in ("Изм", "Подп", "Дата"))
            and html_text.count("<tr") <= 6)


# --- page geometry ---------------------------------------------------------

class Page:
    """One PDF page: native words and (lazily) OCR lines in normalised display coords."""

    def __init__(self, page, ocr, dpi, cache=None):
        self.page, self.ocr, self.dpi = page, ocr, dpi
        self.cache = {} if cache is None else cache  # {page number: OCR lines}, shared by passes
        self.info = page_info(page)
        w, h = page.rect.width, page.rect.height
        to_display = page.rotation_matrix
        self.words = []
        for x0, y0, x1, y1, text, *_ in page.get_text("words"):
            r = fitz.Rect(x0, y0, x1, y1) * to_display
            self.words.append(((r.x0 + r.x1) / 2 / w, (r.y0 + r.y1) / 2 / h, text,
                               (r.x0 / w, r.y0 / h, r.x1 / w, r.y1 / h)))
        self.ocr_ran = False

    @property
    def lines(self):
        """OCR lines [(cx, cy, height, x0, text, confidence)], one full-page pass per page."""
        n = self.page.number
        if n not in self.cache:
            self.cache[n] = ocr_lines(self.ocr, render(self.page, self.dpi))
        self.ocr_ran = True
        return self.cache[n]

    @staticmethod
    def inside(bbox, x, y):
        return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]

    def native_in(self, bbox):
        return [t for x, y, t, _ in self.words if self.inside(bbox, x, y)]

    def ocr_lines(self, bbox):
        return reading_order([ln for ln in self.lines if self.inside(bbox, ln[0], ln[1])])

    def ocr_in(self, bbox):
        return " ".join(ln[4] for ln in self.ocr_lines(bbox))

    def lost(self, free):
        """[(edges, text)] of words (text layer) or OCR lines (scans) whose centre is free."""
        if self.info["kind"] == "text_layer":
            return [(b, t) for x, y, t, b in self.words if free(x, y)]
        return [((ln[3], ln[1] - ln[2] / 2, 2 * ln[0] - ln[3], ln[1] + ln[2] / 2), ln[4])
                for ln in reading_order([ln for ln in self.lines if free(ln[0], ln[1])])]

    def ocr_confidence(self, bbox):
        """Weakest RapidOCR line in the box; 0 when RapidOCR found no line at all."""
        return min((ln[5] for ln in self.ocr_lines(bbox)), default=0.0)


def ocr_lines(ocr, pix):
    """OCR lines of a raster [(cx, cy, height, x0, text, confidence)], in shares of its size."""
    found = []
    for line in ocr.run(pix):
        xs = [p[0] / pix.width for p in line["polygon_px"]]
        ys = [p[1] / pix.height for p in line["polygon_px"]]
        found.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(ys) - min(ys),
                      min(xs), line["text"], line["confidence"]))
    return found


def reading_order(lines):
    """Rows top to bottom (a row = centres within half a line height), left to right."""
    rows = []
    for ln in sorted(lines, key=lambda ln: ln[1]):
        if rows and abs(ln[1] - rows[-1][0][1]) < max(ln[2], rows[-1][0][2]) / 2:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [ln for row in rows for ln in sorted(row, key=lambda ln: ln[3])]


# --- merge -----------------------------------------------------------------

class Merger:
    """Scan text blocks are read by RapidOCR; block_text {block_key: text} from
    PaddleOCR-VL replaces it where present. collect=True is a first pass: it only lists
    the scan blocks where RapidOCR is unsure (self.wanted), no tables, no leftovers.
    lines_cache carries RapidOCR lines from that pass to the real one."""
    PLACE, unit = "bbox", None  # unit None: pages with frames in review.md
    on_page = None  # on_page(page, pages) as merge() starts a MinerU page: the job's progress

    def __init__(self, pdf, mineru_dir, out, ocr, dpi=240, block_text=None, collect=False,
                 lines_cache=None):
        self.doc = self.open(pdf)
        self.mj = json.loads((mineru_dir / "middle_json.json").read_text(encoding="utf-8"))
        self.mineru_dir, self.out, self.ocr, self.dpi = mineru_dir, out, ocr, dpi
        self.block_text, self.collect = block_text or {}, collect
        self.lines_cache = {} if lines_cache is None else lines_cache
        self.md, self.records, self.checks, self.uncovered = [], [], [], []
        self.doubts = []  # everything to check against the PDF: review.md
        self.wanted = {}
        self.edge_seen = set()
        self.counts = collections.Counter()

    def open(self, pdf):
        return fitz.open(pdf)

    @property
    def page_count(self):
        return len(self.doc)

    def tick(self, mp):
        """Tell on_page that merge() starts MinerU page mp."""
        if self.on_page:
            self.on_page(mp["page_idx"] + 1, len(self.mj["pages"]))

    def doubt(self, page_no, place, kind, reason, readings):
        """One row per place (PLACE: a frame here, a picture or a sheet in an office file):
        a second doubt on the same place joins the row before it."""
        last = self.doubts[-1] if self.doubts else {}
        if last.get("page") == page_no and last.get(self.PLACE) == place:
            last["kind"] += f", {kind}"
            last["reason"] += f"; {reason}"
            last["readings"] = {**readings, **last["readings"]}
            return
        self.doubts.append({"page": page_no, "bbox": None, self.PLACE: place, "kind": kind,
                            "readings": readings, "reason": reason})

    def check_requisites(self, page_no, bbox, readings):
        """Requisites found in any reading of the box: {reader: text}."""
        reason = requisite_reason(readings)
        if reason:
            self.doubt(page_no, bbox, "requisite", reason, readings)

    def text_of(self, pg, block, page_no):
        """MinerU text where the text layer exists under the block, else OCR:
        PaddleOCR-VL if it re-read this block, RapidOCR lines otherwise."""
        bbox, mineru = block["bbox"], spans_text(block.get("content"))
        key, extra = block_key(page_no, bbox), {}
        if pg.native_in(bbox):
            text, source = mineru, "mineru"
        elif self.collect:
            if pg.ocr_confidence(bbox) < VL_BELOW:
                self.wanted[key] = (page_no, bbox)
            return ""
        elif key in self.block_text:
            text, source, extra = self.read_vl(self.block_text[key], pg.ocr_in(bbox), page_no, bbox)
        else:
            text, source = pg.ocr_in(bbox), "ocr"
            self.check_requisites(page_no, bbox, {SOURCE[source]: text})
        self.counts[source] += 1
        self.records.append({"page": page_no, "type": block["type"], "bbox": bbox,
                             "source": source, "text": text, "mineru_text": mineru, **extra})
        return text.strip()

    def read_vl(self, raw, rapid, page_no, place):
        """PaddleOCR-VL's reading of a scan block or an office picture unless it looks
        invented or was cut off; numbers checked against rapid, RapidOCR's text of the same place.
        Returns (text, source, extra for blocks.jsonl); doubts go to one review row."""
        vl = clean_vl(raw)  # raw is None when the reader's answer was cut off
        suspect = VL_CUT if raw is None else vl_suspect(vl, rapid)
        if suspect:
            text, source, extra = rapid, "ocr", {"vl_text": vl, "vl_rejected": suspect}
        else:
            text, source, extra = vl, "ocr-vl", {"rapidocr_text": rapid}
            # two independent readers disagree on a number: worth a look
            diff = numbers(vl) - numbers(rapid), numbers(rapid) - numbers(vl)
            if diff[0] or diff[1]:
                extra["numbers_differ"] = {"vl": sorted(diff[0].elements()),
                                           "rapidocr": sorted(diff[1].elements())}
        readings = {"PaddleOCR-VL": vl, "RapidOCR": rapid}
        doubt = vl_doubt(extra)
        if doubt:
            self.counts[doubt[0]] += 1
            self.doubt(page_no, place, *doubt, readings=readings)
        self.check_requisites(page_no, place, readings)
        return text, source, extra

    def check_table(self, pg, block, body, page_no):
        """Numbers of the VLM table vs an independent reading of the same box."""
        if self.collect:
            return None
        native = pg.native_in(block["bbox"])
        ref = numbers(" ".join(native) if native else pg.ocr_in(block["bbox"]), not native)
        # OCR misreads formula indices (E_{0,100-0,200}); the text layer has them exactly
        cells = body if native else re.sub(r"<eq>.*?</eq>", " ", body, flags=re.S)
        plain = re.sub(r"<[^>]+>", " ", cells)
        got = numbers(plain, not native)
        if not native:
            self.check_requisites(page_no, block["bbox"], {SOURCE["table"]: " ".join(plain.split())})
        missing, extra = ref - got, got - ref
        row = {"page": page_no, "bbox": block["bbox"], "reference": "native" if native else "ocr",
               "numbers": sum(ref.values()), "missing": sorted(missing.elements()),
               "extra": sorted(extra.elements())}
        self.checks.append(row)
        if not (missing or extra) or (native and not ref and all(set(n) <= set("0.") for n in extra)):
            return None  # VLM "000" where the exact text layer has no numbers: noise, not a misread
        found = (f"нет в таблице: {', '.join(row['missing'][:12]) or '—'}; лишние: "
                 f"{', '.join(row['extra'][:12]) or '—'}")
        ref_name = "текстовым слоем" if native else "OCR"
        self.doubt(page_no, block["bbox"], "table", f"сверка чисел с {ref_name}: {found}",
                   {"MinerU VLM": ", ".join(row["extra"]),
                    "текстовый слой" if native else "RapidOCR": ", ".join(row["missing"])})
        return f"> **Проверить таблицу (стр. {page_no}):** сверка чисел с {ref_name} — {found}"

    def visual(self, block, page_no, out_parts):
        if self.collect:
            return
        for sub in sub_blocks(block):
            if sub["type"].endswith("_body"):
                path = sub.get("image_path")
                if path and (self.mineru_dir / path).exists():
                    dest = self.out / "images" / Path(path).name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(self.mineru_dir / path, dest)
                    kind = "график" if block["type"] == "chart" else "рисунок"
                    out_parts.append(f"![{kind}, стр. {page_no}](images/{dest.name})")

    def block(self, pg, block, page_no):
        kind = block["type"]
        if kind in DROP:
            self.counts["dropped"] += 1
            return []
        if kind == "table":
            parts = []
            for sub in sub_blocks(block):
                if sub["type"] == "table_body":
                    body = sub.get("content") or ""
                    if is_stamp(body):
                        self.counts["stamp"] += 1
                        continue
                    note = self.check_table(pg, sub, body, page_no)
                    parts.append(body)
                    if note:
                        parts.append(note)
                else:  # caption, footnote
                    parts.append(self.text_of(pg, sub, page_no))
            return parts
        if kind in VISUAL:
            parts = []
            for sub in sub_blocks(block):  # captions stay; VLM "data" of charts does not
                if not sub["type"].endswith("_body"):
                    parts.append(self.text_of(pg, sub, page_no))
            self.visual(block, page_no, parts)
            return parts
        if kind == "list":
            return ["- " + self.text_of(pg, item, page_no) for item in sub_blocks(block)]
        return styled(kind, block, self.text_of(pg, block, page_no), self.edge_seen)

    def leftovers(self, pg, blocks, page_no):
        """Text under no MinerU block at all: native words if any, OCR on scans. Far-apart
        groups of it are separate frames; a scan frame where RapidOCR is unsure and that meets no
        block goes to PaddleOCR-VL too (key left_<block_key>, never a block's)."""
        boxes = [b["bbox"] for b in blocks]
        for b in blocks:
            boxes += [s["bbox"] for s in sub_blocks(b)]
        free = lambda x, y: not any(Page.inside(bx, x, y) for bx in boxes)
        lost = pg.lost(free)
        lost = [w for w in lost if any(ch.isalnum() for ch in w[1])]  # not lone dashes
        if len(lost) == 1 and lost[0][1].strip(" -–—.") == str(page_no):
            lost = []  # the page number MinerU left out
        if not lost:
            return []
        scan = pg.info["kind"] != "text_layer"
        # the text layer stays one group, as before; only scans split (the model reads each frame)
        groups = near_groups(lost) if scan else [lost]
        if not self.collect:
            self.uncovered.append({"page": page_no, "words": len(lost)})  # one entry per page
        return [line for group in groups
                for line in self.leftover_group(pg, group, free, boxes, page_no, scan)]

    def leftover_group(self, pg, group, free, boxes, page_no, scan):
        """One group of far-apart leftovers: its own frame, its own reader key, its own line."""
        bbox = [min(b[0] for b, _ in group), min(b[1] for b, _ in group),
                max(b[2] for b, _ in group), max(b[3] for b, _ in group)]
        key = "left_" + block_key(page_no, bbox)
        if self.collect:
            if scan and not any(overlap(bbox, bx) for bx in boxes):  # a frame over a block is not sent
                weakest = min(ln[5] for ln in pg.lines if Page.inside(bbox, ln[0], ln[1])
                              and free(ln[0], ln[1]) and any(ch.isalnum() for ch in ln[4]))
                if weakest < VL_BELOW:
                    self.wanted[key] = (page_no, bbox)
            return []
        text = " ".join(t for _, t in group)
        reader = "RapidOCR" if scan else "текстовый слой"
        self.doubt(page_no, bbox, "uncovered", f"текст вне блоков MinerU, слов: {len(group)}",
                   {reader: text})
        if scan and key in self.block_text:
            text = self.read_vl(self.block_text[key], text, page_no, bbox)[0].strip()
        elif scan:  # the text layer is exact; scans: stamps MinerU left out
            self.check_requisites(page_no, bbox, {reader: text})
        return [f"> **Вне разметки MinerU (стр. {page_no}):** {text}"]

    def merge(self):
        pages = self.mj["pages"]
        if len(pages) != len(self.doc):
            raise RuntimeError(f"MinerU pages {len(pages)} != PDF pages {len(self.doc)}")
        for mp in pages:
            self.tick(mp)
            page_no = mp["page_idx"] + 1
            pg = Page(self.doc[page_no - 1], self.ocr, self.dpi, self.lines_cache)
            self.md.append(f"<!-- стр. {page_no} -->")
            for block in mp["blocks"]:
                self.md.extend(p for p in self.block(pg, block, page_no) if p)
            self.md.extend(self.leftovers(pg, mp["blocks"], page_no))
            self.counts["ocr_pages"] += pg.ocr_ran
        return "\n\n".join(self.md) + "\n"


def overlap(a, b):
    """Do two [x0, y0, x1, y1] boxes share any area?"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def near_groups(found):
    """[(edges, text)] split into groups by height: a new group starts where the gap above is
    over two line heights. Each group keeps the order of the input; groups go top to bottom."""
    groups, bottom, tall = [], 0.0, 0.0
    for i in sorted(range(len(found)), key=lambda i: found[i][0][1]):
        top, low = found[i][0][1], found[i][0][3]
        height = low - top
        if groups and top - bottom <= 2 * max(height, tall):
            groups[-1].append(i)
            bottom, tall = max(bottom, low), max(tall, height)
        else:
            groups.append([i])
            bottom, tall = low, height
    return [[found[i] for i in sorted(g)] for g in groups]


def styled(kind, block, text, edge_seen):
    """Markdown of a text block; a repeated header or footer is kept once."""
    if kind in EDGE:
        if text in edge_seen:
            return []
        edge_seen.add(text)
    if kind == "doc_title":
        return [f"# {text}"]
    if kind in ("paragraph_title", "title"):
        return ["#" * min(4, 1 + int(block.get("level") or 1)) + " " + text]
    if kind in ("equation", "interline_equation"):
        return [f"$$\n{text}\n$$"]
    return [text]


def crop_png(page, bbox, dpi, pad=3):
    """PNG of a block: bbox is normalised to the displayed page; pad in points."""
    w, h = page.rect.width, page.rect.height
    rect = fitz.Rect(bbox[0] * w - pad, bbox[1] * h - pad, bbox[2] * w + pad, bbox[3] * h + pad)
    rect = rect & page.rect  # get_pixmap clip is in displayed (rotated) coordinates: no derotation
    if rect.is_empty:
        return None
    return page.get_pixmap(dpi=dpi, clip=rect, colorspace=fitz.csRGB, alpha=False).tobytes("png")


def shrunk_png(pix, side=VL_MAX_SIDE):
    """PNG of a pixmap, halved until its long side is at most side (the reader's input limit)."""
    while max(pix.width, pix.height) > side:
        pix.shrink(1)
    return pix.tobytes("png")


def block_crops(pdf, mineru_zip, ocr, dpi=240, lines_cache=None, on_page=None):
    """{block_key: png} of the scan text blocks, or of the pictures inside an office file,
    where RapidOCR is unsure (MinerU read the text of an office file itself).
    on_page: Merger.on_page of this first pass."""
    office = Path(pdf).suffix.lower() in OFFICE
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(mineru_zip) as z:
            z.extractall(tmp)
        probe = (OfficeMerger if office else Merger)(pdf, Path(tmp), None, ocr, dpi, collect=True,
                                                     lines_cache=lines_cache)
        probe.on_page = on_page
        probe.merge()
        crops = {}
        for k, want in probe.wanted.items():
            if office:
                crops[k] = want  # a picture is cut out by now: its png
                continue
            n, bbox = want
            png = crop_png(probe.doc[n - 1], bbox, dpi)
            if png is None:
                print(f"WARNING: block {k} is outside page {n}, skipped", file=sys.stderr)
                continue
            crops[k] = png
        if probe.doc:
            probe.doc.close()
    return crops


def read_blocks(jobs, reader, ocr, dpi=240, track=None):
    """One reader call for all PDFs (the server warms the model up once).
    jobs: [(pdf, mineru_zip, lines_cache)]; returns one {block_key: text} per PDF,
    or None per PDF when reading failed (RapidOCR text stays). track: the Progress that rentgen
    makes of its progress(dict); with it the reader is called as
    reader(crops, done=done(ready, all))."""
    crops = {}
    for i, (pdf, z, cache) in enumerate(jobs):
        on_page = track.on_page("blocks", track.docs[i]) if track else None
        crops.update({f"{i}_{k}": png for k, png in
                      block_crops(pdf, z, ocr, dpi, cache, on_page).items()})
    texts = [{} for _ in jobs]
    if not crops:
        return texts
    try:
        if track:
            track.blocks(0, len(crops))
            got = reader(crops, done=track.blocks)
        else:
            got = reader(crops)
    except RuntimeError as exc:
        print(f"WARNING: block OCR failed, RapidOCR text stays: {exc}", file=sys.stderr)
        return [None for _ in jobs]
    for name, text in got.items():
        i, key = name.split("_", 1)
        texts[int(i)][key] = text
    return texts


# --- office files ----------------------------------------------------------

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
X_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
ODF_OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
ODF_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
ODF_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
DATE_FORMATS = set(range(14, 23)) | set(range(45, 48))  # built-in Excel date and time formats
DATE_CODE = re.compile(r"[dmyhs]", re.I)
EXCEL_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?(?:E[+-]?\d+)?", re.I)  # «1.50E+10» too
PART_MAX = 100 * 2**20  # one XML part of a DOCX or XLSX, unpacked: a zip bomb stops here
BOOK_MAX = 500 * 2**20  # all parts of the file, unpacked
DATE_TIME = re.compile(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|\d{1,2}:\d{2}(?::\d{2})?")


def plain(text):
    """Letters and digits only, lower case: to find a MinerU block in Word's own text."""
    return "".join(ch for ch in (text or "").casefold() if ch.isalnum())


def block_words(block):
    """Text of a MinerU block of an office file, HTML tags of tables removed."""
    content = block.get("content")
    parts = [content] if isinstance(content, str) else [
        spans_text(el.get("content")) for el in content or [] if isinstance(el, dict)]
    return html.unescape(re.sub(r"<[^>]+>", " ", " ".join(parts)))


class OfficeFileError(ValueError):
    """An office file docs-rentgen does not read: a part is missing or broken, or too big."""


class OfficeTooBig(OfficeFileError):
    """Unpacks to more than PART_MAX or BOOK_MAX: a zip bomb, or nothing to read here."""


@contextlib.contextmanager
def office_parts(path):
    """Zip of an office file (DOCX, XLSX, ODT, ODS, ODP), refused when it unpacks to more than BOOK_MAX."""
    try:
        with zipfile.ZipFile(path) as z:
            total = sum(i.file_size for i in z.infolist())
            if total > BOOK_MAX:
                raise OfficeTooBig(f"распаковка {total} байт, предел {BOOK_MAX}")
            yield z
    except zipfile.BadZipFile as exc:
        raise OfficeFileError(f"не zip: {exc}") from exc


def read_part(z, name):
    """XML of one part; a part over PART_MAX unpacked is not read at all."""
    if name not in z.NameToInfo:
        raise OfficeFileError(f"нет части {name}")
    size = z.getinfo(name).file_size
    if size > PART_MAX:
        raise OfficeTooBig(f"{name}: распаковка {size} байт, предел {PART_MAX}")
    try:
        return ET.fromstring(z.read(name))
    except (zlib.error, zipfile.BadZipFile) as exc:
        raise OfficeFileError(f"часть {name} повреждена: {exc}") from exc
    except ET.ParseError as exc:
        raise OfficeFileError(f"{name}: {exc}") from exc


class WordPages:
    """Pages of a DOCX as Word laid them out on the author's computer: Word leaves
    w:lastRenderedPageBreak where a page ended. MinerU blocks are found in Word's text
    in order; a block not found (numbering, pictures) stays on the page before it."""

    def __init__(self, root):
        self.page, self.last, self.cursor = 1, 1, 0
        self.chars, self.pages = [], []
        self.walk(root)
        self.text = "".join(self.chars)

    @classmethod
    def read(cls, docx):
        """None when the file has no page marks; OfficeFileError when it cannot be read."""
        with office_parts(docx) as z:
            root = read_part(z, "word/document.xml")
        word = cls(root)
        return word if word.page > 1 else None

    def walk(self, el):
        for child in el:
            if child.tag == MC_FALLBACK:  # the same content once more, for old readers
                continue
            if child.tag == W_NS + "lastRenderedPageBreak":
                self.page += 1
            elif child.tag == W_NS + "t" and child.text:
                chunk = plain(child.text)
                self.chars.append(chunk)
                self.pages += [self.page] * len(chunk)
            self.walk(child)

    def page_of(self, text):
        """Page where the block starts; the search goes on after the block when Word's
        text has it whole, so the next block is not found inside this one."""
        whole = plain(text)
        key = whole[:40]
        at = self.text.find(key, self.cursor) if len(key) >= 4 else -1
        if at >= 0:
            self.last = self.pages[at]
            self.cursor = at + (len(whole) if self.text.startswith(whole, at) else len(key))
        return self.last


def date_styles(styles):
    """Indexes of cell styles that show a number as a date or time."""
    if styles is None:
        return set()
    custom = {int(f.get("numFmtId")): f.get("formatCode", "")
              for f in styles.iter(X_NS + "numFmt")}
    xfs = styles.find(X_NS + "cellXfs")
    found = set()
    for i, xf in enumerate([] if xfs is None else xfs.findall(X_NS + "xf")):
        fmt = int(xf.get("numFmtId", 0))
        code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", custom.get(fmt, ""))
        if fmt in DATE_FORMATS or (fmt in custom and DATE_CODE.search(code)):
            found.add(i)
    return found


def cell_value(c, strings, dates):
    """("n", number), ("t", text), ("f", address of a formula without a saved value),
    or (None, None) for a date or an empty cell."""
    v, kind = c.find(X_NS + "v"), c.get("t", "n")
    if kind == "inlineStr":
        return "t", "".join(t.text or "" for t in c.iter(X_NS + "t"))
    if v is None or v.text is None:
        return ("f", c.get("r")) if c.find(X_NS + "f") is not None else (None, None)
    if kind == "s":
        return "t", strings[int(v.text)]
    if kind == "str":
        return "t", v.text
    if kind == "n" and int(c.get("s", 0)) not in dates:
        number = float(v.text)
        return ("n", number) if math.isfinite(number) else (None, None)
    return None, None


def sheet_cells(root, strings, dates):
    """(numbers, texts, formulas without a saved value) of one sheet; dates left out."""
    found = {"n": [], "t": [], "f": []}
    for c in root.iter(X_NS + "c"):
        try:
            kind, value = cell_value(c, strings, dates)
        except (IndexError, ValueError) as exc:
            # the address and the type only: the log may hold no text of a document
            raise OfficeFileError(f"ячейка {c.get('r')}: {type(exc).__name__}") from exc
        if kind:
            found[kind].append(value)
    return found["n"], found["t"], found["f"]


def xlsx_sheets(path):
    """[(name, numbers, texts, formulas without value)] per sheet, in book order.
    Read from the XML itself: values Excel saved at the last recalculation.
    OfficeFileError when a part is missing, broken or too big."""
    with office_parts(path) as z:

        def part(name, optional=False):
            return None if optional and name not in z.NameToInfo else read_part(z, name)

        targets = {r.get("Id"): r.get("Target") or ""
                   for r in part("xl/_rels/workbook.xml.rels")}
        shared = part("xl/sharedStrings.xml", optional=True)
        strings = [] if shared is None else [
            "".join(t.text or "" for t in si.iter(X_NS + "t")) for si in shared]
        dates = date_styles(part("xl/styles.xml", optional=True))
        sheets = []
        for sh in part("xl/workbook.xml").iter(X_NS + "sheet"):
            target = targets.get(sh.get(R_ID), "")
            name = target.lstrip("/") if target.startswith("/") else "xl/" + target
            sheets.append((sh.get("name"), *sheet_cells(part(name), strings, dates)))
    return sheets


def xls_sheets(path):
    """The same as xlsx_sheets for an old .xls, read with xlrd. xlrd gives values only: no
    formulas, so the third list is always empty (the saved results of formulas come as numbers). Dates are left out as in XLSX.
    OfficeFileError when xlrd cannot read the file (the error type only: no cell text)."""
    try:  # logfile: xlrd would print its notes to stdout, and the service log is JSON lines
        book = xlrd.open_workbook(str(path), formatting_info=False, logfile=io.StringIO())
    except Exception as exc:  # xlrd raises XLRDError, but on junk also struct, Index, Key errors
        raise OfficeFileError(f"xlrd не прочитал файл: {type(exc).__name__}") from exc
    sheets = []
    for sh in book.sheets():
        numbers, texts = [], []
        for row in range(sh.nrows):
            for kind, value in zip(sh.row_types(row), sh.row_values(row)):
                if kind == xlrd.XL_CELL_NUMBER:
                    numbers.append(value)
                elif kind == xlrd.XL_CELL_TEXT:
                    texts.append(value)
        sheets.append((sh.name, numbers, texts, []))
    return sheets


ODS_CELLS_MAX = 5_000_000  # filled cells of an ODS with repeats counted: a repeat bomb stops here
BOOKS = (".xlsx", ".xls", ".ods")  # files whose sheets are checked against the file itself
ODS_NUMBER = {"float", "percentage", "currency"}  # value types whose office:value is a number
ODS_COMMA = re.compile(r"(?<=\d),(?=\d)")


def ods_decimal(text):
    """MinerU writes an ODS number cell as office:value with a decimal comma («13450,75»):
    a comma between digits is a decimal mark, not the thousands grouping of excel_numbers."""
    return ODS_COMMA.sub(".", text or "")


def ods_sheets(path):
    """The same as xlsx_sheets for an .ods, from content.xml: numbers are office:value, texts
    the string cells; dates and times are left out. Repeated cells and rows
    (table:number-columns-repeated, number-rows-repeated) count as often as they repeat, empty
    ones not at all; more than ODS_CELLS_MAX filled cells is OfficeTooBig.
    OfficeFileError when content.xml is missing, broken or too big."""
    with office_parts(path) as z:
        root = read_part(z, "content.xml")
    sheet_root = root.find(f"{ODF_OFFICE}body/{ODF_OFFICE}spreadsheet")
    if sheet_root is None:
        raise OfficeFileError("нет office:spreadsheet")
    sheets, total = [], 0
    for table in sheet_root.findall(ODF_TABLE + "table"):
        numbers, texts = [], []
        for row in table.iter(ODF_TABLE + "table-row"):
            try:
                row_times = max(1, int(row.get(ODF_TABLE + "number-rows-repeated") or 1))  # 0 or negative: no bypass
                for c in row.findall(ODF_TABLE + "table-cell"):
                    kind = c.get(ODF_OFFICE + "value-type")
                    if kind in ODS_NUMBER:
                        value = float(c.get(ODF_OFFICE + "value"))
                        if not math.isfinite(value):
                            continue
                        found, into = value, numbers
                    elif kind == "string":
                        found = c.get(ODF_OFFICE + "string-value")
                        if found is None:
                            found = " ".join("".join(p.itertext()) for p in c.iter(ODF_TEXT + "p"))
                        found, into = ods_decimal(found), texts
                    else:
                        continue
                    times = row_times * max(1, int(c.get(ODF_TABLE + "number-columns-repeated") or 1))
                    total += times
                    if total > ODS_CELLS_MAX:
                        raise OfficeTooBig(f"ячеек с повторами больше {ODS_CELLS_MAX}")
                    into.extend([found] * times)
            except (TypeError, ValueError) as exc:
                if isinstance(exc, OfficeFileError):
                    raise
                raise OfficeFileError(f"таблица «{table.get(ODF_TABLE + 'name')}»: "
                                      f"{type(exc).__name__}") from exc
        sheets.append((table.get(ODF_TABLE + "name"), numbers, texts, []))
    return sheets


def excel_numbers(text, lone=False):
    """Numbers as MinerU writes Excel values, «12,345.67» (the comma groups thousands),
    «1.50E+10»: [(value, decimals)], decimals of «1.50E+10» are 2 - 10 = -8. Dates and
    times are left out, lone digits too unless lone (a row number is no cell value)."""
    found = []
    for m in EXCEL_NUM.finditer(DATE_TIME.sub(" ", text or "")):
        token = m.group().rstrip(",").replace(",", "")
        mantissa, _, exp = token.upper().partition("E")
        whole, _, frac = mantissa.partition(".")
        if lone or frac or exp or len(whole) > 1:
            number = float(token)
            if math.isfinite(number):
                found.append((number, len(frac) - int(exp or 0)))
    return found


def tolerance(decimals):
    return 0.5 * 10 ** -decimals + 1e-9


def num_text(v):
    return f"{v:.6f}".rstrip("0").rstrip(".")


def sheet_diff(values, texts, words):
    """(missing, extra): cell numbers MinerU lost, numbers MinerU shows that no cell has.
    A shown number matches a cell rounded to the shown decimals, or a percent cell × 100;
    numbers inside text cells count as they are written."""
    got = sorted(excel_numbers(words, lone=True))  # «4» may be a cell of 3.7 in format «0»
    shown = [x for x, _ in got]
    reach = max((tolerance(d) for _, d in got), default=0)
    refs = sorted([abs(v) * k for v in values for k in (1, 100)]
                  + [x for t in texts for x, _ in excel_numbers(t)])

    def has_ref(x, decimals):
        i = bisect.bisect_left(refs, x - tolerance(decimals))
        return i < len(refs) and refs[i] <= x + tolerance(decimals)

    def is_shown(v):
        for t in (v, v * 100):
            i = bisect.bisect_left(shown, t - reach)
            while i < len(shown) and shown[i] <= t + reach:
                if abs(shown[i] - t) <= tolerance(got[i][1]):
                    return True
                i += 1
        return False

    lost = [abs(v) for v in values if not (abs(v) < 10 and v == int(v))]
    missing = [num_text(v) for v in lost if not is_shown(v)]
    extra = [num_text(x) for x, d in got if not (d == 0 and x < 10) and not has_ref(x, d)]
    return list(dict.fromkeys(missing)), list(dict.fromkeys(extra))


def picture_pixmap(path, data=None):
    """RGB raster on white of a picture MinerU took out of an office file, or None.
    EMF and WMF come from MinerU as SVG with a PNG inside."""
    data = path.read_bytes() if data is None else data
    if path.suffix.lower() == ".svg":
        m = re.search(rb"data:image/(?:png|jpe?g);base64,([A-Za-z0-9+/=\s]+)", data)
        if not m:
            return None
        data = base64.b64decode(m.group(1))
    try:
        pix = fitz.Pixmap(data)
        doc = fitz.open()
        page = doc.new_page(width=pix.width, height=pix.height)
        page.insert_image(page.rect, pixmap=pix)  # transparent parts become white
        rgb = page.get_pixmap(colorspace=fitz.csRGB, alpha=False)
        doc.close()
        return rgb
    except (RuntimeError, ValueError) as exc:
        print(f"WARNING: picture {path.name} not readable, no OCR: {exc}", file=sys.stderr)
        return None


class OfficeMerger(Merger):
    """DOCX, DOC, XLSX, XLS, ODT, ODS, ODP: MinerU reads the file itself, so its text is exact and there
    is no page image to OCR or to check tables against. Pictures inside go to RapidOCR,
    the unsure ones also to PaddleOCR-VL (collect=True lists them in self.wanted as pngs);
    DOCX gets Word's page marks, XLSX a check of numbers and formulas against the file,
    ODS a check of numbers against content.xml; ODT and ODP get section marks only."""
    PLACE = "where"  # no frame: rows are told apart by a picture or a sheet

    def open(self, src):
        self.src, self.word = Path(src), None
        self.suffix = self.src.suffix.lower()
        return None

    @property
    def page_count(self):
        return self.word.page if self.word else len(self.mj["pages"])

    @property
    def unit(self):
        if self.word:
            return "стр."
        return "лист" if self.suffix in BOOKS else "раздел"

    def merge(self):
        # pass one only collects picture crops: the warning and the doubt wait for pass two
        self.word = self.word_pages() if self.suffix == ".docx" and not self.collect else None
        self.sheet_words, page_no = [], 0
        for mp in self.mj["pages"]:
            self.tick(mp)  # a section or a sheet of MinerU, not a Word page
            if not self.word:
                page_no = mp["page_idx"] + 1
                self.md.append(f"<!-- {self.unit} {page_no} -->")
            words = []
            for block in mp["blocks"]:
                words.append(block_words(block))
                if self.word and self.word.page_of(words[-1]) != page_no:
                    page_no = self.word.last
                    self.md.append(f"<!-- стр. {page_no} -->")
                self.md.extend(p for p in self.office_block(block, page_no) if p)
            self.sheet_words.append(" ".join(words))
        if self.suffix in BOOKS and not self.collect:
            self.check_book()
        return "\n\n".join(self.md) + "\n"

    def word_pages(self):
        try:
            return WordPages.read(self.src)
        except OfficeFileError as exc:
            print(f"WARNING: {self.src.name}: no check against the file: {type(exc).__name__}",
                  file=sys.stderr)
            self.doubt(1, "файл", "office", f"файл не распакован, страницы Word не "
                       f"определены, сверка с файлом не сделана: {exc}", {})
            return None

    def office_text(self, el, page_no, kind):
        text = spans_text(el.get("content")).strip()
        self.counts["mineru"] += 1
        self.records.append({"page": page_no, "type": kind, "bbox": None, "source": "mineru",
                             "text": text})
        return text

    def office_block(self, block, page_no):
        kind = block["type"]
        if kind in DROP:
            return []
        items = [el for el in block.get("content") or [] if isinstance(el, dict)]
        if kind == "list":
            return ["- " + self.office_text(el, page_no, "list_item") for el in items]
        if kind != "table" and kind not in VISUAL:
            return styled(kind, block, self.office_text(block, page_no, kind), self.edge_seen)
        parts = []
        for el in items:
            if kind in VISUAL and el.get("type", "").endswith("_body"):
                parts += self.picture(el, page_no)
            else:  # table body: HTML from the file itself; captions, footnotes
                parts.append(self.office_text(el, page_no, el.get("type")))
        return parts

    def picture_lines(self, key, path):
        """RapidOCR lines of a picture file, cached by key (rasterised only on a miss)."""
        if key not in self.lines_cache:
            pix = picture_pixmap(path)
            self.lines_cache[key] = reading_order(ocr_lines(self.ocr, pix)) if pix else []
        return self.lines_cache[key]

    def picture(self, el, page_no):
        """Link to the picture and its text read by RapidOCR, or by PaddleOCR-VL where
        RapidOCR was unsure: MinerU leaves pictures inside office files unread (scans of
        passports, stamps)."""
        path = el.get("image_path")
        if not path or not (self.mineru_dir / path).exists():
            return []
        key = f"img_{Path(path).name}"
        if self.collect:
            lines = self.picture_lines(key, self.mineru_dir / path)
            if lines and min(ln[5] for ln in lines) < VL_BELOW:
                self.wanted[key] = shrunk_png(picture_pixmap(self.mineru_dir / path))
            return []
        dest = self.out / "images" / Path(path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.mineru_dir / path, dest)
        parts, where = [f"![рисунок](images/{dest.name})"], f"рисунок images/{dest.name}"
        lines = self.picture_lines(key, dest)
        text = " ".join(ln[4] for ln in lines)
        if not text:
            return parts
        weakest = min(ln[5] for ln in lines)
        extra, source = {"confidence": round(weakest, 3)}, "ocr"
        if key in self.block_text:
            text, source, more = self.read_vl(self.block_text[key], text, page_no, where)
            extra = {**extra, **more}
        else:
            if weakest < VL_BELOW:
                self.doubt(page_no, where, "picture", "текст рисунка прочитан RapidOCR, самая "
                           f"слабая строка {weakest:.2f}", {"RapidOCR": text})
            self.check_requisites(page_no, where, {"RapidOCR": text})
        self.counts[source] += 1
        self.records.append({"page": page_no, "type": "image", "bbox": None, "source": source,
                             "image": f"images/{dest.name}", "text": text, **extra})
        reader = "PaddleOCR-VL" if source == "ocr-vl" else "RapidOCR"
        return parts + [f"> **Текст на рисунке ({reader}):** {text}"]

    def check_book(self):
        kind = self.suffix[1:]
        try:
            sheets = {"xlsx": xlsx_sheets, "xls": xls_sheets, "ods": ods_sheets}[kind](self.src)
        except ValueError as exc:  # OfficeFileError, or a broken number format in styles
            print(f"WARNING: {self.src.name}: no check against the file: {type(exc).__name__}",
                  file=sys.stderr)
            self.doubt(1, "книга", kind, f"сверка с файлом не сделана: {exc}", {})
            return
        if len(sheets) != len(self.sheet_words):
            self.doubt(1, "книга", kind, f"листов в файле {len(sheets)}, у MinerU "
                       f"{len(self.sheet_words)}: сверка чисел пропущена", {})
            return
        for page_no, (sheet, words) in enumerate(zip(sheets, self.sheet_words), 1):
            words = ods_decimal(words) if kind == "ods" else words
            self.check_sheet(page_no, sheet, words, kind)

    def check_sheet(self, page_no, sheet, words, kind):
        name, values, texts, empty = sheet
        where = f"лист «{name}»"
        try:
            missing, extra = sheet_diff(values, texts, words)
        except (ValueError, OverflowError) as exc:
            print(f"WARNING: {self.src.name}: no number check for sheet {page_no}: "
                  f"{type(exc).__name__}", file=sys.stderr)
            self.doubt(page_no, where, kind,
                       f"сверка чисел с файлом не сделана: {type(exc).__name__}", {})
            return
        self.checks.append({"page": page_no, "bbox": None, "where": where, "reference": kind,
                            "numbers": len(values), "missing": missing, "extra": extra})
        reasons = []
        if missing or extra:
            reasons.append(f"сверка чисел с файлом: нет в выводе MinerU: "
                           f"{', '.join(missing[:12]) or '—'}; лишние: {', '.join(extra[:12]) or '—'}")
        if empty:
            reasons.append(f"формулы без сохранённого значения: {len(empty)} "
                           f"({', '.join(empty[:5])}) — файл не пересчитан в Excel, "
                           "значений нет ни в файле, ни у MinerU")
        if reasons:
            self.doubt(page_no, where, kind, "; ".join(reasons),
                       {"MinerU": ", ".join(extra), "файл": ", ".join(missing)})


def office_head(src, m, engine, doubts, name):
    """Head of document.md for an office file: what the marks mean, what was checked.
    name: the file's real name; src is read for its sha256 only."""
    meta = m.mj.get("metadata", {})
    marks = {"стр.": "страницы Word на компьютере автора (по меткам "
                     "`w:lastRenderedPageBreak`), могут сдвинуться на строку-две",
             "раздел": "разделы документа: у файла Word, ODT или ODP нет страниц, пока его не сверстали",
             "лист": "листы книги"}[m.unit]
    checked = (f"Листов сверено с файлом: {len(m.checks)}, с расхождениями: "
               f"{sum(bool(c['missing'] or c['extra']) for c in m.checks)}. "
               if m.suffix in BOOKS else "")
    if m.suffix == ".xls":
        checked += "У XLS сверяются только числа: формулы не сверяются, их сохранённые результаты сверяются как числа. "
    return [f"# {name}", "",
            f"Источник: `{name}`, sha256 `{sha256(Path(src))[:16]}…`. Разбор: MinerU "
            f"{meta.get('producer', {}).get('version', '?')} читает текст и таблицы из самого "
            f"файла, без OCR; текст рисунков — {engine}. Метки `<!-- {m.unit} N -->` — {marks}.",
            "", f"{checked}Сомнения разбора — [review.md](review.md): {rows_ru(len(doubts))}.", ""]


KIND_RU = {"office": "офисный файл слишком велик для распаковки",
           "picture": "текст рисунка из офисного файла: RapidOCR не уверена",
           "xlsx": "числа или формулы XLSX не сошлись с самим файлом",
           "ods": "числа ODS не сошлись с самим файлом",
           "xls": "числа XLS не сошлись с самим файлом (формулы у XLS не сверяются)",
           "numbers_differ": "PaddleOCR-VL и RapidOCR прочли разные числа",
           "vl_rejected": "ответ PaddleOCR-VL отброшен (выдумка или обрыв), оставлен RapidOCR",
           "table": "числа таблицы VLM не сошлись с текстовым слоем или OCR",
           "uncovered": "текст вне блоков MinerU, дописан в конец страницы",
           "requisite": "ИНН, ОГРН, КПП, БИК, счета: ошибаются обе модели",
           "audit": "чертёж: ezdxf исправил или не принял часть DXF при чтении",
           "unread": "чертёж: не прочитано — растр по ссылке, прокси-объект, внешняя ссылка",
           "garbled": "чертёж: текст похож на прочитанный не в той кодировке",
           "outside": "чертёж: объекты далеко от основной части модели, строка на слой",
           "stamp": "чертёж: штамп листа не найден или штамп модели не сопоставлен с листом",
           "image": "чертёж: картинка не нарисована (предел объектов или времени, формат рамки не прочитан)",
           "box": "чертёж: рамка задания не задела ни одного объекта модели — вероятно, перепутаны координаты"}


def cell(text, limit=300):
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[:limit] + "…"


def review_md(name, doubts, unit=None):
    """review.md: summary by kind, then one row per doubt, by page and top of the box.
    unit: marks of an office file («стр.», «раздел», «лист»), «чертёж» (sheets and the model);
    None — pages with frames."""
    where = ("рамка — доли ширины и высоты страницы (x0, y0, x1, y1)" if unit is None else
             "«Где» — лист, рисунок или весь файл")
    marks = ("`<!-- лист «имя» -->` и `<!-- модель -->`" if unit == "чертёж" else
             f"`<!-- {unit or 'стр.'} N -->`")
    column = "Лист" if unit == "чертёж" else (unit or "стр.").capitalize()
    head = [f"# Проверить по {'PDF' if name.lower().endswith('.pdf') else 'файлу'}: {name}", "",
            f"Всё, в чём разбор не уверен. {'Страница' if unit is None else column}"
            f" — как в метках {marks} document.md, {where}.", ""]
    if not doubts:
        return "\n".join(head + ["Сомнений нет.", ""])
    kinds = collections.Counter(k for d in doubts for k in d["kind"].split(", "))
    head += ["| Вид | Строк | Что это |", "|---|---|---|"]
    head += [f"| {k} | {kinds[k]} | {v} |" for k, v in KIND_RU.items() if kinds[k]]
    head += ["", f"| {column} | {'Рамка' if unit is None else 'Где'} "
                 "| Вид | Что прочитано | Причина |", "|---|---|---|---|---|"]
    for d in doubts:
        box = d.get("where") or ", ".join(f"{v:.2f}" for v in d["bbox"])
        read = "; ".join(f"{k}: «{cell(v)}»" if v else f"{k}: —"
                         for k, v in d["readings"].items()) or "—"
        head.append(f"| {d['page']} | {box} | {d['kind']} | {read} | {cell(d['reason'])} |")
    return "\n".join(head) + "\n"


def rows_ru(n):
    """«1 строка», «2 строки», «5 строк»."""
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} строка"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} строки"
    return f"{n} строк"


def document_head(pdf, m, engine, doubts, name):
    """Head of document.md: source, parser versions, check summary, link to review.md.
    name: the file's real name; pdf is read for its sha256 only."""
    meta = m.mj.get("metadata", {})
    tier = m.mj.get("extensions", {}).get("mineru", {}).get("tier")
    flagged = [c for c in m.checks if c["missing"] or c["extra"]]
    return [f"# {name}", "",
            f"Источник: `{name}`, sha256 `{sha256(Path(pdf))[:16]}…`, "
            f"страниц {m.page_count}. Разбор: MinerU "
            f"{meta.get('producer', {}).get('version', '?')} ({tier}) + {engine} для "
            f"текста сканов. Метки `<!-- стр. N -->` — страницы файла.", "",
            f"Таблиц сверено: {len(m.checks)}, с расхождениями: {len(flagged)}; "
            f"страниц с текстом вне разметки: {len(m.uncovered)}. "
            "Цифры для выпуска сверять с PDF.", "",
            f"Сомнения разбора — [review.md](review.md): {rows_ru(len(doubts))}.", ""]


def convert(pdf, mineru_zip, out, ocr=None, dpi=240, block_text=None, lines_cache=None, name=None,
            on_page=None):
    """block_text: {block_key: text} from read_blocks (PaddleOCR-VL); None = RapidOCR only.
    name: the file's real name in document.md, review.md and report.json when it is not
    the name of its path (the service keeps files as f0.pdf); default Path(pdf).name.
    Warnings keep the name of the path. on_page: Merger.on_page."""
    name = Path(pdf).name if name is None else name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mineru_zip, out / "mineru.zip")
    office = Path(pdf).suffix.lower() in OFFICE
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(mineru_zip) as z:
            z.extractall(tmp)
        m = (OfficeMerger if office else Merger)(pdf, Path(tmp), out, ocr or OCR(), dpi,
                                                 block_text=block_text, lines_cache=lines_cache)
        m.on_page = on_page
        body = m.merge()
    # an office head names the second model only when it read at least one picture
    read_by_vl = block_text is not None and (not office or any(
        r["source"] == "ocr-vl" or "vl_rejected" in r for r in m.records))
    engine = (f"RapidOCR, неуверенные {'рисунки' if office else 'блоки и текст вне блоков'} (< {VL_BELOW}) — PaddleOCR-VL"
              if read_by_vl else "RapidOCR")
    doubts = sorted(m.doubts, key=lambda d: (d["page"], d["bbox"][1] if d["bbox"] else 0))
    head = (office_head if office else document_head)(pdf, m, engine, doubts, name)
    (out / "document.md").write_text("\n".join(head) + "\n" + body, encoding="utf-8")
    (out / "review.md").write_text(review_md(name, doubts, m.unit), encoding="utf-8")
    with (out / "blocks.jsonl").open("w", encoding="utf-8") as f:
        for r in m.records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"schema_version": VERSION, "source": name, "sha256": sha256(Path(pdf)),
              "pages": m.page_count, "mineru": m.mj.get("metadata", {}).get("producer"),
              "tier": m.mj.get("extensions", {}).get("mineru", {}).get("tier"),
              "counts": dict(m.counts), "table_checks": m.checks, "uncovered": m.uncovered,
              "review": doubts}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    if m.doc:
        m.doc.close()
    return report


class Progress:
    """progress(dict) of a job (the service shows it): called in step, no rate limit; empty
    keys are left out. stage "mineru" | "blocks" | "merge"; file, files: the file's number
    among all files of the job (drawings too) and their count; name: its real name;
    page, pages: the MinerU page of the current Merger pass; blocks_done, blocks: crops read
    by PaddleOCR-VL of all."""

    def __init__(self, report, names, drawings):
        self.report, self.names = report, names
        self.docs = [i for i, d in enumerate(drawings) if not d]  # read_blocks job -> file

    def __call__(self, **fields):
        self.report({k: v for k, v in fields.items() if v is not None})

    def file(self, stage, i, page=None, pages=None):
        """File i of the job (0-based); a drawing has no pages."""
        self(stage=stage, file=i + 1, files=len(self.names), name=self.names[i], page=page,
             pages=pages)

    def on_page(self, stage, i):
        """Merger.on_page of file i."""
        return lambda page, pages: self.file(stage, i, page, pages)

    def blocks(self, ready, total):
        self(stage="blocks", blocks_done=ready, blocks=total)


def pdf_pages(paths):
    """Pages of the PDFs among paths, None when there is none to count. A broken PDF is not
    counted: MinerU tells about it."""
    counts = []
    for path in paths:
        if Path(path).suffix.lower() != ".pdf":
            continue  # an office file: only MinerU knows its pages
        try:
            with fitz.open(path) as doc:
                counts.append(len(doc))
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"WARNING: PDF pages not counted: {type(exc).__name__}", file=sys.stderr)
    return sum(counts) if counts else None


def rentgen(files, out, parse, read, ocr, dpi=240, dwg_to_dxf=None, box=None, progress=None):
    """files: [(path, name)], the file on disk and its real name (the service keeps f0.pdf).
    parse(paths) -> [mineru_zip], one per file, same order (another count: RuntimeError);
    read(crops) -> {block_key: text} from PaddleOCR-VL, or None: RapidOCR only. Writes
    out / Path(name).stem per file. Drawings (DRAWINGS) skip parse and read: drawing.convert
    lists their model; a DWG first goes through dwg_to_dxf(path, folder) -> dxf path (the
    service's LibreDWG; None: a DWG is an error), and a job of drawings alone never calls
    parse. Reports come in the order of files. A generator: yields each file's report right after its
    convert, so the caller prints a file's line before the next one starts. The report is
    convert's one plus the step times: mineru_s (one parse call for all files), blocks_s
    (read_blocks), merge_s (this file's convert). box: [x0, y0, x1, y1] in model coordinates, for
    drawings only (drawing.convert); other files ignore it. progress(dict): the job's progress,
    wrapped in a Progress (track) for the steps below; None: no page count, read gets the crops
    alone. Stage mineru is told only when there are files for MinerU."""
    drawings = [Path(name).suffix.lower() in DRAWINGS for _, name in files]
    docs = [f for f, d in zip(files, drawings) if not d]
    paths = [path for path, _ in docs]
    track = Progress(progress, [name for _, name in files], drawings) if progress else None
    if track and paths:
        track(stage="mineru", files=len(docs), pages=pdf_pages(paths))
    start = time.time()
    zips = parse(paths) if paths else []  # drawings alone: MinerU is not started
    if len(zips) != len(docs):  # zip() would drop the files past the zips silently
        raise RuntimeError(f"parse returned {len(zips)} MinerU zip(s) for {len(docs)} file(s)")
    steps = {"mineru_s": round(time.time() - start)}
    start = time.time()
    caches = [{} for _ in zips]
    jobs = list(zip(paths, zips, caches))
    texts = read_blocks(jobs, read, ocr, dpi, track) if read and jobs else [None] * len(jobs)
    steps["blocks_s"] = round(time.time() - start)
    done = iter(zip(zips, texts, caches))
    for i, ((path, name), drawing) in enumerate(zip(files, drawings)):
        start = time.time()
        if drawing:
            if track:
                track.file("merge", i)
            r = convert_drawing(path, out / Path(name).stem, name, dwg_to_dxf, box)
        else:
            z, block_text, cache = next(done)
            r = convert(path, z, out / Path(name).stem, ocr, dpi, block_text, cache, name=name,
                        on_page=track.on_page("merge", i) if track else None)
        yield {**r, **steps, "merge_s": round(time.time() - start)}


def convert_drawing(path, out, name, dwg_to_dxf, box=None):
    """drawing.convert of a DXF, or of the DXF that dwg_to_dxf makes of a DWG. Imported here:
    ezdxf belongs to the service group, a command without drawings does not need it."""
    from . import drawing
    is_dwg = Path(name).suffix.lower() == ".dwg"
    if is_dwg and dwg_to_dxf is None:
        raise RuntimeError("DWG is read only through the service (LibreDWG)")
    try:
        with tempfile.TemporaryDirectory() as folder:
            dxf = dwg_to_dxf(path, folder) if is_dwg else path
            return drawing.convert(dxf, out, name, source=path, box=box)  # sha256 of the client's file
    except (*drawing.READ_ERRORS, OSError, RuntimeError) as exc:  # JobTimeout is none of these
        reason = f"чертёж не прочитан: {exc if isinstance(exc, ValueError) else type(exc).__name__}"
        print(f"WARNING: {name}: {type(exc).__name__}", file=sys.stderr)
        return drawing.failed(path, out, name, reason)


def parser():
    """The command line of docs-rentgen."""
    ap = argparse.ArgumentParser(prog="docs-rentgen", description=__doc__.splitlines()[0],
                                 epilog="docs-rentgen setup --help: положить навык агенту")
    ap.add_argument("pdfs", nargs="+", type=Path, metavar="file",
                    help="PDF, picture (" + " ".join(sorted(PICTURES)) + ") or office file ("
                         + " ".join(sorted(OFFICE)) + ") or drawing ("
                         + " ".join(sorted(DRAWINGS)) + ", only with --server)")
    ap.add_argument("--out", type=Path, default=Path.cwd() / "docs-rentgen",
                    help="one subfolder per PDF (named by its stem)")
    ap.add_argument("--tier", default="advanced", choices=["basic", "standard", "advanced"])
    ap.add_argument("--box", nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="только для чертежей (с --server): рамка в координатах модели; в опись и "
                         "картинки модели попадают объекты, чей габарит её пересекает")
    ap.add_argument("--server", metavar="ADDRESS",
                    help="адрес сервиса, например http://gpu-host:8080; ключ клиента — "
                         f"из переменной {KEY_ENV}")
    ap.add_argument("--mineru-zip", type=Path,
                    help="reuse a MinerU zip (one PDF), skip the server")
    ap.add_argument("--dpi", type=int, default=240,
                    help="разрешение страниц для локального OCR (только с --mineru-zip)")
    ap.add_argument("--text-ocr", default=None, choices=["paddle-vl", "rapidocr"],
                    help="как читать неуверенные блоки сканов: paddle-vl — PaddleOCR-VL на сервисе "
                         "(по умолчанию с --server); rapidocr — один RapidOCR (по умолчанию "
                         "с --mineru-zip)")
    return ap


def check_files(ap, pdfs):
    """Only files MinerU reads, and with different stems: the folders are named by them."""
    for p in pdfs:
        if p.suffix.lower() not in SOURCES or not p.is_file():
            ap.error(f"not a PDF, picture, office file or drawing (.dwg, .dxf): {p}")
    stems = [p.stem for p in pdfs]
    if len(set(stems)) != len(stems):
        ap.error("file names must differ: output folders are named by stem")


def check_mode(ap, args):
    """One way to parse, and only one: the service, or a MinerU zip that is already made."""
    if args.server and args.mineru_zip:
        ap.error("--server и --mineru-zip не сочетаются: выберите одно")
    if not args.server and not args.mineru_zip:
        ap.error("не задано, чем разбирать файлы: --server <адрес сервиса> (разбор на сервисе, "
                 f"ключ — из переменной {KEY_ENV}) или --mineru-zip <zip> (один файл, разбор "
                 "MinerU уже готов, на этом компьютере)")
    if args.box:
        try:
            args.box = parse_box(" ".join(args.box))
        except ValueError as exc:
            ap.error(f"--box: {exc}")
        if not args.server:
            ap.error("--box работает только с --server: чертежи разбирает сервис")
    check_address(ap, args.server)
    if args.mineru_zip and len(args.pdfs) != 1:
        ap.error("--mineru-zip takes exactly one file")
    if args.mineru_zip and args.pdfs[0].suffix.lower() in DRAWINGS:
        ap.error("--mineru-zip не берёт чертежи (.dwg, .dxf): их разбирает сервис, "
                 "используйте --server")


def text_ocr_for(ap, args):
    """How unsure scan blocks are read, by the mode. With --server: whatever --text-ocr says,
    paddle-vl unless said otherwise. With --mineru-zip: rapidocr, since nothing on this
    computer reads blocks with PaddleOCR-VL — a said paddle-vl is an error, not a silent change."""
    if args.server:
        return args.text_ocr or "paddle-vl"
    if args.text_ocr == "paddle-vl":
        ap.error("с --mineru-zip блоки сканов читает только RapidOCR: уберите --text-ocr paddle-vl "
                 "или напишите --text-ocr rapidocr; PaddleOCR-VL есть только на сервисе (--server)")
    return "rapidocr"


def check_address(ap, address):
    """--server is an address with its scheme: urllib takes nothing else."""
    if address and "://" not in address:
        ap.error("--server: адрес с протоколом, например http://gpu-host:8080")


def key_of(ap):
    """The client key of RENTGEN_KEY, or ap.error. Checked here, before any request: a value
    http.client cannot put into a header comes back inside its own error, and that error
    quotes the whole value."""
    key = os.environ.get(KEY_ENV)
    if not key:
        ap.error(f"нет ключа сервиса: задайте переменную {KEY_ENV} (ключ клиента из RENTGEN_KEYS "
                 "на стороне сервиса)")
    if not all(33 <= ord(c) <= 126 for c in key):
        ap.error(f"ключ в {KEY_ENV} не годится для заголовка: нужны видимые знаки ASCII без "
                 "пробелов и переводов строки")
    return key


def local(args):
    """--mineru-zip: one file on this computer, from a MinerU zip that is already made."""
    (pdf,) = args.pdfs
    reports = rentgen([(pdf, pdf.name)], args.out, lambda paths: [args.mineru_zip], None,
                      OCR(), args.dpi)
    print_lines(reports)


SKILL = "docs-rentgen"  # the skill's folder: in the package (skills/) and at the agent
SKILL_HOMES = {  # --agent: (where from: the project or the home folder, the skills folder there)
    "claude": ("project", ".claude/skills"),
    "claude-global": ("home", ".claude/skills"),
    "codex": ("project", ".agents/skills"),
}


def setup_parser():
    """The command line of docs-rentgen setup."""
    ap = argparse.ArgumentParser(prog="docs-rentgen setup",
                                 description="Положить навык docs-rentgen туда, где его ищет агент")
    ap.add_argument("--agent", default="claude", choices=sorted(SKILL_HOMES),
                    help="claude — Claude Code в этом проекте (.claude/skills/), claude-global — "
                         "Claude Code во всех проектах (~/.claude/skills/), codex — Codex в этом "
                         "проекте (.agents/skills/); по умолчанию claude")
    ap.add_argument("--project", type=Path, default=None,
                    help="папка проекта; по умолчанию текущая")
    ap.add_argument("--server", metavar="ADDRESS",
                    help="ещё и проверить сервис: отвечает ли, принят ли ключ из "
                         f"{KEY_ENV}, та же ли у него версия, что у команды")
    return ap


def copy_tree(src, dest):
    """A package folder (importlib.resources: a real folder or inside a zip) into dest."""
    dest.mkdir(parents=True)
    for item in src.iterdir():
        if item.is_dir():
            copy_tree(item, dest / item.name)
        else:
            (dest / item.name).write_bytes(item.read_bytes())


def install_skill(dest):
    """The package's skill into dest, replacing that folder and nothing else. The new copy is
    made next to it first: a copy that fails leaves the old skill as it was."""
    src = importlib.resources.files("docs_rentgen") / "skills" / SKILL
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{SKILL}-", dir=dest.parent))
    try:
        copy_tree(src, work / SKILL)
        if dest.is_dir() and not dest.is_symlink():
            shutil.rmtree(dest)
        elif dest.exists() or dest.is_symlink():
            dest.unlink()
        (work / SKILL).rename(dest)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def key_hint():
    """Whether RENTGEN_KEY is set — never its value — and how to set it if not."""
    if os.environ.get(KEY_ENV):
        return f"Ключ: переменная {KEY_ENV} задана."
    return (f"Ключ: переменная {KEY_ENV} не задана. Задайте её до запуска агента:\n"
            f'  Windows (PowerShell, для новых окон): setx {KEY_ENV} "<ключ>"\n'
            f"  Linux, macOS (строкой в ~/.bashrc или ~/.zshrc): export {KEY_ENV}='<ключ>'")


def setup(argv):
    """docs-rentgen setup: the skill to the agent, a word about the key."""
    ap = setup_parser()
    args = ap.parse_args(argv)
    check_address(ap, args.server)
    base, folder = SKILL_HOMES[args.agent]
    root = Path.home() if base == "home" else (args.project or Path.cwd())
    dest = root / folder / SKILL
    try:
        install_skill(dest)
    except OSError as exc:
        print(f"WARNING: setup: {type(exc).__name__}", file=sys.stderr)
        ap.exit(1, f"{ap.prog}: навык не скопирован в {dest}: {exc.strerror or exc}\n")
    print(f"Навык {SKILL} — в {dest}")
    print(key_hint())
    if args.server:
        lines, ok = check_service(args.server, key_of(ap) if os.environ.get(KEY_ENV) else None)
        print("\n".join(lines))
        if not ok:
            ap.exit(1, f"{ap.prog}: проверка сервиса не прошла\n")


def check_service(address, key):
    """setup --server: (lines for the user, whether the service answers and takes the key).
    The version is only told: a command that differs still works."""
    client = Client(address, key or "")
    try:
        service = client.ask("GET", "/health").get("version")
    except ServiceError as exc:
        return [f"Сервис: {exc}"], False
    lines = [f"Сервис {client.address} отвечает, версия {service}."]
    taken = key_check(client) if key else f"Ключ не проверен: переменная {KEY_ENV} не задана."
    lines += [taken, version_line(own_version(), service)]
    return lines, taken == KEY_TAKEN


KEY_TAKEN = "Ключ принят."


def key_check(client):
    """GET /jobs/{PROBE_JOB}: changes nothing; 404 (no such job of this client) means the key
    was taken, a 401 that it was not."""
    try:
        client.state(PROBE_JOB)
    except ServiceError as exc:
        return KEY_TAKEN if exc.status == 404 else f"Ключ не проверен: {exc}"
    return KEY_TAKEN  # a job with that id, of this client: the key was taken all the same


def version_line(own, service):
    """The command's version against the service's, in words."""
    differ = versions_differ(own, service)
    if differ is None:
        return (f"Версии не сравнить: команда {own}, сервис {service}. Сравниваются коммиты: "
                "команда, поставленная из git, и сервис, собранный выкаткой.")
    if differ:
        return (f"Версия команды ({own[:12]}) не та, что у сервиса ({service[:12]}). "
                f"Обновите команду: {update_hint(service)}")
    return f"Версия команды совпадает с сервисом ({own[:12]})."


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["setup"]:  # a file to parse has a suffix, so "setup" is never one
        return setup(argv[1:])
    ap = parser()
    args = ap.parse_args(argv)
    check_files(ap, args.pdfs)
    check_mode(ap, args)
    args.text_ocr = text_ocr_for(ap, args)
    if not args.server:
        return local(args)
    try:
        serve(args, key_of(ap))
    except ServiceError as exc:
        ap.exit(1, f"{ap.prog}: error: {exc}\n")


if __name__ == "__main__":
    main()
