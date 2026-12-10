"""Dashboard of the service (docs/SERVICE.md, "Дашборд"): one page with every job of every
client, for the owner of the installation, and a form above the table that sends files as a job.
Closed by the same key as the API unless RENTGEN_DASHBOARD_OPEN=1. The page loads nothing from
anywhere and shows no document text.
Its three links, the result zip, review.md and document.md, always need a key, and the dashboard
serves them itself: the API only lets a client to its own jobs. Document text goes only by a link.
"""
from __future__ import annotations

import html
import os
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from starlette.routing import Route

from docs_rentgen import core
from docs_rentgen.service import api
from docs_rentgen.service.jobs import STAMP, now
from docs_rentgen.service.retention import expired

CHALLENGE = 'Basic realm="docs-rentgen"'  # the browser then asks for a name (free) and the key
NO_KEY = "Нужен ключ: в окне пароля введите его паролем, имя любое"
CSP = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'self'"
OPEN_CLIENT = api.OPEN_CLIENT  # the client of a job sent through the open dashboard without a key
INLINE = 'inline; filename="{}"'  # review.md, document.md: shown in the browser as text, never as a page
THEMES = ("light", "dark")  # the first is the default and the answer to anything unknown
THEME_COOKIE = "rentgen_theme"
YEAR_S = 365 * 24 * 3600  # how long the browser keeps the chosen theme
REFRESH_S = 15  # the page reloads itself this often while a job is queued or running
HIGH_DOUBTS = 5  # percent of doubtful blocks above which the share is shown in amber
STALE_S = 300  # s without a new progress of a running job after which its line says so in amber
SKEW_S = 60  # s a progress may be written "ahead" of the page and still be "только что"
STAGES = {"mineru": "MinerU", "blocks": "чтение блоков", "merge": "сборка"}  # core.Progress stage -> words
STATE_WORDS = (("queued", "в очереди", "в очереди", "в очереди"),
               ("running", "в работе", "в работе", "в работе"),
               ("done", "готово", "готово", "готово"),
               ("failed", "ошибка", "ошибки", "ошибок"),
               ("deleted", "удалено", "удалено", "удалено"))  # every state of jobs.STATES
GROUPS = (("В работе", ("running",), False), ("В очереди", ("queued",), False),
          ("Завершённые", ("done", "failed", "deleted"), True))  # title, states, newest first
STEP_WORDS = (("wait_s", "очередь"), ("mineru_s", "MinerU"), ("blocks_s", "блоки"),
              ("merge_s", "сборка"))  # the parts of the bar, k0..k3 in the style
MONTHS = ("янв.", "февр.", "марта", "апр.", "мая", "июня", "июля", "авг.", "сент.", "окт.",
          "нояб.", "дек.")
STYLE = (Path(__file__).with_name("dashboard.css")).read_text(encoding="utf-8")  # read once


# --- the page --------------------------------------------------------------------------------

def esc(value):
    """A value as HTML text: the <, >, &, quotes of what a client sent stay signs, not markup."""
    return html.escape(str(value), quote=True)


def plural(n, one, few, many):
    """1 страница, 2 страницы, 5 страниц."""
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} {one}"
    return f"{n} {few}" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else f"{n} {many}"


def moment(stamp):
    """A time of jobs.iso() as an aware datetime in UTC."""
    return datetime.strptime(stamp, STAMP).replace(tzinfo=timezone.utc)


def when(stamp, today):
    """17:31 on the day of the page, 8 дек. 17:31 on another day, with the year if not this one."""
    t = moment(stamp)
    if t.date() == today.date():
        return f"{t:%H:%M}"
    year = f" {t.year}" if t.year != today.year else ""
    return f"{t.day} {MONTHS[t.month - 1]}{year} {t:%H:%M}"


def page_count(f):
    return f", {plural(f['pages'], 'страница', 'страницы', 'страниц')}" if f.get("pages") is not None else ""


def files_html(job):
    """One file: its name and pages. Several: a fold with their count, all the pages, and a line
    per file inside."""
    files = job["files"]
    if len(files) == 1:
        return esc(files[0]["name"] + page_count(files[0]))
    counted = [f["pages"] for f in files if f.get("pages") is not None]
    total = page_count({"pages": sum(counted)}) if counted else ""
    lines = "<br>".join(esc(f["name"] + page_count(f)) for f in files)
    return (f"<details><summary>{esc(plural(len(files), 'файл', 'файла', 'файлов') + total)}"
            f"</summary>{lines}</details>")


def share(job):
    """(doubts, blocks, percent text) over the files of the job; None while nothing is counted."""
    blocks = sum(f.get("blocks") or 0 for f in job["files"])
    doubts = sum(f.get("doubts") or 0 for f in job["files"])
    if not blocks:
        return None
    return doubts, blocks, f"{100 * doubts / blocks:.1f}".replace(".", ",") + "%"  # 2,1%


def doubts_cell(job):
    """doubts of blocks with the share under them, amber above HIGH_DOUBTS percent. A queued job
    has nothing yet: an empty cell, hidden on a phone; a dash for the others."""
    found = share(job)
    if found is None:
        return '<td class="n none"></td>' if job["state"] == "queued" else '<td class="n dash">—</td>'
    doubts, blocks, percent = found
    cls = "n high" if 100 * doubts > HIGH_DOUBTS * blocks else "n"
    small = f"<small>{percent}</small>" if doubts else ""
    return f'<td class="{cls}">{doubts} из {blocks}{small}</td>'


def took(job, at):
    """(seconds the job took so far, whether it still runs): the wait and the run after it; a
    running job counts until the page, and never less than its steps saved so far (they are
    rounded, and saved before the zip is written)."""
    steps = job["steps"]
    if job["state"] == "running" and job["started"]:
        so_far = steps.get("wait_s", 0) + max(0, round((at - moment(job["started"])).total_seconds()))
        return max(so_far, sum(steps.get(name, 0) for name, _ in STEP_WORDS)), True
    if "run_s" in steps:
        return steps.get("wait_s", 0) + steps["run_s"], False
    return sum(steps.get(name, 0) for name, _ in STEP_WORDS), False


def width(seconds, scale):
    return f"{100 * seconds / scale:.1f}%"


def per_page(job):
    """2,0 с/стр.: run_s over the pages of the job's files; None while either is unknown or 0."""
    pages = sum(f.get("pages") or 0 for f in job["files"])
    if "run_s" not in job["steps"] or not pages:
        return None
    return f"{job['steps']['run_s'] / pages:.1f}".replace(".", ",") + " с/стр."


def run_words(job, at):
    """(распознавание N с [и идёт], or "" when the job never ran, the wait in seconds, live)."""
    total, live = took(job, at)
    wait = job["steps"].get("wait_s", 0)
    ran = live or any(name in job["steps"] for name, _ in STEP_WORDS[1:]) or "run_s" in job["steps"]
    tail = " и идёт" if live else ""
    return (f"распознавание {total - wait} с{tail}" if ran else ""), wait, live


def bar_cell(job, scale, at):
    """The steps as one bar on the common scale of the page; under it the recognition time, and
    smaller the wait and the seconds per page. Running: the time no step has reported yet is a
    dashed tail."""
    if job["state"] == "queued" or not job["steps"]:
        return '<td class="t none"></td>'
    total, _ = took(job, at)
    run, wait, live = run_words(job, at)
    parts = [(k, label, job["steps"][name]) for k, (name, label) in enumerate(STEP_WORDS)
             if name in job["steps"]]
    bar = "".join(f'<i class="k{k}" style="width:{width(s, scale)}" title="{label}: {s} с"></i>'
                  for k, label, s in parts)
    said = [f"{label} {s} с" for k, label, s in parts if k]  # the steps of the run
    if live:
        rest = max(0, total - sum(s for _, _, s in parts))
        bar += f'<i class="open" style="width:{width(rest, scale)}" title="идёт: {rest} с"></i>'
        said.append(f"идёт {rest} с")
    label = f"очередь {wait} с"
    if run:
        label += f", {run}" + (": " + ", ".join(said) if said else "")
    small = " · ".join(filter(None, (f"очередь {wait} с", per_page(job))))
    return (f'<td class="t"><span class="bar" role="img" aria-label="{label}">{bar}</span>'
            f'<span class="sec">{run}<small>{small}</small></span></td>')


def outcome(job, today):
    """The state in words and when, as HTML: the message of an error is escaped here."""
    state = job["state"]
    if state == "queued":
        where = "в очереди без видеокарты" if job.get("lane") == "light" else "в очереди"
        return f"{where}, место {job['position']}<small>подано в {when(job['created'], today)}</small>"
    if state == "running":
        return f"в работе с {when(job['started'], today)}{progress_line(job, today)}"
    if state == "done":
        return f"готово в {when(job['finished'], today)}"
    if state == "failed":
        return (f'<b class="err">Ошибка:</b> {esc(job["message"] or "причина неизвестна")}'
                f"<small>{esc(job['error'])}, {when(job['finished'], today)}</small>")
    return f"результат удалён {when(job['deleted'], today)}"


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
    Each is said only when its keys are sound; the name of the file never (it is in «Файлы»)."""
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


def age(progress, at):
    """How long ago the progress was written, as HTML; amber past STALE_S; "" when unknown."""
    try:
        seconds = int((at - moment(progress["at"])).total_seconds())
    except (KeyError, TypeError, ValueError):  # no time, or not a time of jobs.iso()
        return ""
    if seconds < -SKEW_S:  # written "later" than the page: the age is unknown
        return ""
    seconds = max(0, seconds)  # a clock a little ahead of the page
    if seconds > STALE_S:
        return f'<b class="stale">хода нет {ago(seconds)}</b>'
    if seconds < 5:
        return "только что"
    return f"{seconds} с назад" if seconds < 60 else f"{ago(seconds)} назад"


def ago(seconds):
    """A long time in words: 7 мин, 1 ч, 1 ч 15 мин."""
    hours, minutes = divmod(seconds // 60, 60)
    if not hours:
        return f"{minutes} мин"
    return f"{hours} ч {minutes} мин" if minutes else f"{hours} ч"


def progress_line(job, at):
    """<small> with the progress of a running job; "" while none is written or nothing is sound."""
    progress = job.get("progress")
    if not isinstance(progress, dict):
        return ""
    parts = [esc(part) for part in where(progress)] + [age(progress, at)]
    text = " · ".join(filter(None, parts))
    return f"<small>{text}</small>" if text else ""


def ended(job):
    """When the job ended, as its line says: the order of the finished jobs, newest on top."""
    return job["deleted"] or job["finished"] or ""


def links_cell(job, today):
    """The three links while the result lies, and until when; an empty cell for every other state.
    Only the id goes into the address."""
    if job["state"] != "done":
        return '<td class="l"></td>'
    base = esc(quote("/dashboard/jobs/" + job["id"] + "/", safe="/"))
    until = f"<small>хранится до {when(job['result_until'], today)}</small>" if job["result_until"] else ""
    return (f'<td class="l"><a href="{base}result">zip</a> <a href="{base}review">review.md</a> '
            f'<a href="{base}document">document.md</a>{until}</td>')


ROW_CLASS = {"queued": "queue", "running": "run", "done": "done", "failed": "fail", "deleted": "gone"}


def row(job, scale, at):
    return (f'<tr class="{ROW_CLASS[job["state"]]}"><td class="id" title="{esc(job["id"])}">{esc(job["id"][:8])}</td>'
            f"<td>{esc(job['client'])}</td><td>{files_html(job)}</td>{doubts_cell(job)}"
            f'{bar_cell(job, scale, at)}<td class="r">{outcome(job, at)}</td>'
            f"{links_cell(job, at)}</tr>\n")


def head():
    key = "".join(f'<span><i class="k{k}"></i>{label}</span>' for k, (_, label) in enumerate(STEP_WORDS))
    return ('<thead><tr><th>Задание</th><th>Клиент</th><th>Файлы</th><th class="n">Сомнения</th>'
            f'<th><span class="key">{key}</span></th><th>Итог</th><th></th></tr></thead>\n')


def table(jobs, at):
    """One table, a group of rows per state; groups without jobs are left out."""
    scale = max([took(job, at)[0] for job in jobs if job["steps"]] + [1])  # the longest job
    text = "<table>" + head()
    for title, states, newest_first in GROUPS:
        chosen = [job for job in jobs if job["state"] in states]
        if not chosen:
            continue
        # newest_first: by the time a job ended; the sort is stable, so jobs that ended in one
        # second keep the order of the reversed list, the later submitted on top.
        if newest_first:
            chosen = sorted(chosen[::-1], key=ended, reverse=True)
        text += (f'<tbody><tr class="g"><th colspan="7" scope="rowgroup">{title}'
                 f"<span>{len(chosen)}</span></th></tr>"
                 + "".join(row(job, scale, at) for job in chosen) + "</tbody>\n")
    return text + "</table>\n"


def summary(jobs):
    """2 в очереди, 1 в работе, 3 готово, 1 ошибка. States without jobs are left out."""
    counts = Counter(job["state"] for job in jobs)
    parts = [(state, plural(counts[state], *words)) for state, *words in STATE_WORDS if counts[state]]
    parts = [f'<span class="err">{p}</span>' if state == "failed" else p for state, p in parts]
    return ", ".join(parts) + "." if parts else "Заданий нет."


def switch(theme):
    """Тема: the current one in bold, the other a link that the server turns into a cookie."""
    words = {"light": "светлая", "dark": "тёмная"}
    return "Тема:" + "".join(f"<b>{words[t]}</b>" if t == theme else
                             f'<a href="/dashboard?theme={t}">{words[t]}</a>' for t in THEMES)


def choice(name, values, default):
    options = "".join(f'<option value="{v}"{" selected" if v == default else ""}>{v}</option>'
                      for v in values)
    return f'<select name="{name}">{options}</select>'


def form():
    """Files as one job, with the defaults of POST /jobs; the answer brings the browser back."""
    accept = ",".join(sorted(core.SOURCES))
    return ('<form class="up" method="post" action="/dashboard/jobs" enctype="multipart/form-data">'
            f'<label>Файлы<input type="file" name="file" multiple required accept="{accept}"></label>'
            f'<label>Уровень MinerU{choice("tier", api.TIERS, "advanced")}</label>'
            f'<label>Текст сканов{choice("text_ocr", api.TEXT_OCR, "paddle-vl")}</label>'
            '<label>Рамка чертежа: x0 y0 x1 y1 в координатах модели, необязательно'
            '<input type="text" name="box"></label>'
            "<button>Распознать</button></form>\n")


def frame(title, body, theme, refresh=""):
    """The page around a body: the head, the style, the theme."""
    dark = ' data-theme="dark"' if theme == "dark" else ""
    return (f'<!doctype html>\n<html lang="ru"{dark}>\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width,initial-scale=1">\n' + refresh
            + f"<title>{title}</title>\n<style>{STYLE}</style>\n</head>\n<body><main>\n"
            + body + "</main></body>\n</html>\n")


def page(jobs, theme="light"):
    """The whole dashboard: the upload form and every job of jobs.list() in one table; reloads
    itself while any job is queued or running."""
    at = now()
    live = any(job["state"] in ("queued", "running") for job in jobs)
    refresh = f'<meta http-equiv="refresh" content="{REFRESH_S}">\n' if live else ""
    update = (f"обновляется раз в {REFRESH_S} секунд, пока есть задания в работе или в очереди"
              if live else "сама не обновляется: заданий в работе и в очереди нет")
    return frame("Задания docs-rentgen",
                 f'<header><h1>Задания docs-rentgen</h1><p class="theme">{switch(theme)}</p></header>\n'
                 f'<p class="lead">{summary(jobs)}</p>\n'
                 f'<p class="meta">Время по UTC. Страница собрана в {at:%H:%M:%S}, {update}.</p>\n'
                 + form() + (table(jobs, at) if jobs else ""), theme, refresh)


def refusal(exc, theme="light"):
    """Why the form's files were not taken, as a page with the way back: the browser shows it."""
    return frame("Задание не принято",
                 "<header><h1>Задание не принято</h1></header>\n"
                 f'<p class="lead">{esc(exc.message)}</p>\n'
                 '<p><a href="/dashboard">Вернуться к заданиям</a></p>\n', theme)


# --- the routes ------------------------------------------------------------------------------

def key_name(request, settings):
    """The client behind the key of this request, or None; the name goes to the log line."""
    name = api.authenticate(settings.keys, request.headers.get("authorization"))
    if name is not None:
        request.state.client = name
    return name


async def need_key(request, settings, optional=False):
    """The client of the key, or None on the open page. Without a valid key: 401 and a question
    that makes the browser show its password window. optional: RENTGEN_DASHBOARD_OPEN lets the
    page and the form go without a key; the links never go."""
    name = key_name(request, settings)
    if name is None and not (optional and settings.dashboard_open):
        raise api.ApiError(401, "unauthorized", NO_KEY, {"WWW-Authenticate": CHALLENGE})
    return name


async def ready(request, settings, jobs):
    """The job of a link's request: the key shown, the job found, its result not deleted.
    Any client's job: the dashboard shows them all, the API only a client's own."""
    await need_key(request, settings)
    job = await run_in_threadpool(jobs.get, request.path_params["job_id"])
    if job is None:
        raise api.ApiError(404, "not_found", "Такого задания нет")
    request.state.job = job["id"]  # the log line of this request
    if job["state"] == "deleted" or (job["state"] == "done" and expired(job, now())):
        raise api.ApiError(410, "gone", "Результат удалён")
    if job["state"] == "failed":
        raise api.ApiError(409, "not_ready", "Задание завершилось ошибкой, результата нет: "
                           + (job["message"] or ""))
    if job["state"] != "done":
        raise api.ApiError(409, "not_ready", "Результат ещё не готов")
    return job


def result_file(jobs, job):
    """(path, os.stat) of the result zip of a done job; None when it is not there any more."""
    path = jobs.result_path(job["id"])
    try:
        return (path, os.stat(path)) if path else None
    except OSError:  # deleted this very moment
        return None


def texts(jobs, job, name):
    """name (review.md, document.md) of every file of a done job, in the job's order, as one
    text; None when the result is gone. Read from the zip: after the job nothing but result.zip
    stays on the disk."""
    found = result_file(jobs, job)
    if found is None:
        return None
    wanted = [f"{Path(f['name']).stem}/{name}" for f in job["files"]]
    with zipfile.ZipFile(found[0]) as z:
        names = set(z.namelist())
        parts = [z.read(part) for part in wanted if part in names]
    if not parts:
        raise RuntimeError(f"no {name} in the result zip")
    return b"\n".join(parts)


def theme_of(value):
    """light or dark; anything else is light."""
    return value if value in THEMES else THEMES[0]


def make_page(settings, jobs):
    async def dashboard(request: Request):
        await need_key(request, settings, optional=True)
        chosen = request.query_params.get("theme")
        if chosen is not None:  # a click on the switch: remember it and show the page clean
            response = RedirectResponse("/dashboard", status_code=303)
            response.set_cookie(THEME_COOKIE, theme_of(chosen), max_age=YEAR_S, path="/dashboard",
                                httponly=True, samesite="strict")
            return response
        items = await run_in_threadpool(jobs.list)
        theme = theme_of(request.cookies.get(THEME_COOKIE))
        return HTMLResponse(page(items, theme), headers={"Content-Security-Policy": CSP})

    return dashboard


def make_upload(settings, jobs):
    async def dashboard_upload(request: Request):
        client = await need_key(request, settings, optional=True)
        if client is None:  # the open dashboard: its jobs have a client of their own
            client = request.state.client = OPEN_CLIENT
        try:
            await api.accept(request, settings, jobs, client)
        except api.ApiError as exc:  # a person reads this one: a page, not JSON
            theme = theme_of(request.cookies.get(THEME_COOKIE))
            return HTMLResponse(refusal(exc, theme), exc.status, headers={"Content-Security-Policy": CSP})
        return RedirectResponse("/dashboard", status_code=303)

    return dashboard_upload


def make_zip(settings, jobs):
    async def dashboard_zip(request: Request):
        job = await ready(request, settings, jobs)
        found = await run_in_threadpool(result_file, jobs, job)
        if found is None:
            raise api.ApiError(410, "gone", "Результат удалён")
        path, stat = found
        return FileResponse(path, media_type="application/zip", filename=job["id"] + ".zip",
                            stat_result=stat)  # streamed by pieces, never read whole

    return dashboard_zip


def make_text(settings, jobs, name):
    """The link to name (review.md, document.md) of every file of a job, as plain text."""
    async def dashboard_text(request: Request):
        job = await ready(request, settings, jobs)
        text = await run_in_threadpool(texts, jobs, job, name)
        if text is None:
            raise api.ApiError(410, "gone", "Результат удалён")
        return PlainTextResponse(text, headers={"Content-Disposition": INLINE.format(name)})

    return dashboard_text


def routes(settings, jobs):
    """The routes of the dashboard: the page, its form and its three links, for any valid key."""
    return [Route("/dashboard", make_page(settings, jobs), methods=["GET"]),
            Route("/dashboard/jobs", make_upload(settings, jobs), methods=["POST"]),
            Route("/dashboard/jobs/{job_id}/result", make_zip(settings, jobs), methods=["GET"]),
            Route("/dashboard/jobs/{job_id}/review", make_text(settings, jobs, "review.md"),
                  methods=["GET"]),
            Route("/dashboard/jobs/{job_id}/document", make_text(settings, jobs, "document.md"),
                  methods=["GET"])]
