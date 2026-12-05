"""Dashboard of the service (docs/SERVICE.md, "Дашборд"): one read-only page with every job of
every client, for the owner of the installation. Closed by the same key as the API unless
RENTGEN_DASHBOARD_OPEN=1. The page loads nothing from anywhere and shows no document text.
Its two links, the result zip and review.md, always need a key, and the dashboard serves them
itself: the API only lets a client to its own jobs.
"""
from __future__ import annotations

import html
import os
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse
from starlette.routing import Route

from docs_rentgen.service import api
from docs_rentgen.service.jobs import iso, now
from docs_rentgen.service.retention import expired

CHALLENGE = 'Basic realm="docs-rentgen"'  # the browser then asks for a name (free) and the key
NO_KEY = "Нужен ключ: в окне пароля введите его паролем, имя любое"
CSP = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
INLINE_REVIEW = 'inline; filename="review.md"'  # shown in the browser as text, never as a page
STATE_WORDS = (("queued", "В очереди"), ("running", "В работе"), ("done", "Готово"),
               ("failed", "Ошибка"), ("deleted", "Удалено"))  # every state of jobs.STATES
GROUPS = (("В очереди", ("queued",), False), ("В работе", ("running",), False),
          ("Завершённые", ("done", "failed", "deleted"), True))  # title, states, newest first
COLUMNS = ("Задание", "Клиент", "Создано", "Файлы", "Страницы", "Сомнения", "Шаги, с", "Итог",
           "Результат")
STEP_WORDS = (("wait_s", "ожидание"), ("mineru_s", "MinerU"), ("blocks_s", "блоки"),
              ("merge_s", "сборка"), ("run_s", "всего"))
STYLE = """body{font:15px/1.45 system-ui,sans-serif;margin:1rem 1.5rem;color:#111}
h2{margin-top:1.5rem}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid #bbb;padding:2px 8px;text-align:left;vertical-align:top}
th{background:#eee}
.id{font-family:ui-monospace,Consolas,monospace}
.n{text-align:right;white-space:nowrap}
.s{white-space:nowrap}"""


# --- the page --------------------------------------------------------------------------------

def esc(value):
    """A value as HTML text: the <, >, &, quotes of what a client sent stay signs, not markup."""
    return html.escape(str(value), quote=True)


def plural(n, one, few, many):
    """1 страница, 2 страницы, 5 страниц."""
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} {one}"
    return f"{n} {few}" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else f"{n} {many}"


def file_lines(job):
    """One line per file: its name and, once the worker counted them, pages, blocks and doubts."""
    return [f["name"] if f.get("pages") is None else
            f"{f['name']}: {plural(f['pages'], 'страница', 'страницы', 'страниц')}, "
            f"{plural(f.get('blocks') or 0, 'блок', 'блока', 'блоков')}, "
            f"{plural(f.get('doubts') or 0, 'сомнение', 'сомнения', 'сомнений')}"
            for f in job["files"]]


def pages(job):
    """All the pages of the job; None until the worker counted them."""
    counted = [f["pages"] for f in job["files"] if f.get("pages") is not None]
    return str(sum(counted)) if counted else None


def share(job):
    """doubts / blocks over the files of the job; None while nothing is counted."""
    blocks = sum(f.get("blocks") or 0 for f in job["files"])
    doubts = sum(f.get("doubts") or 0 for f in job["files"])
    if not blocks:
        return None
    percent = f"{100 * doubts / blocks:.1f}".replace(".", ",") if doubts else "0"  # 2,1
    return f"{doubts} из {blocks} · {percent} %"


def steps_text(job):
    """The step times of the job in seconds on one line; None before the worker took it."""
    return " · ".join(f"{label} {job['steps'][name]}" for name, label in STEP_WORDS
                      if name in job["steps"]) or None


def outcome(job):
    """The lines of the text cell after the numbers: the state in words and when it happened."""
    state = job["state"]
    if state == "queued":
        return [f"В очереди, место {job['position']}"]
    if state == "running":
        return [f"В работе, начато {job['started']}"]
    if state == "done":
        return [f"Готово, {job['finished']}"]
    if state == "failed":
        return [f"Ошибка: {job['message'] or 'причина неизвестна'}",
                f"{job['error']}, {job['finished']}"]
    return [f"Удалено, {job['deleted']}"]


def ended(job):
    """When the job ended, as its line says: the order of the finished table, newest on top."""
    return job["deleted"] or job["finished"] or ""


def cell(*lines, cls=""):
    """A table cell of plain-text lines: they are escaped here and nowhere else."""
    kind = f' class="{cls}"' if cls else ""
    body = "<br>".join(esc(line) for line in lines if line not in (None, "")) or "—"
    return f"<td{kind}>{body}</td>"


def result_cell(job):
    """The last cell: both links while the result lies, and until when; a dash for every other
    state. The one place with markup around data: only the id goes into the address."""
    if job["state"] != "done":
        return cell()
    base = esc(quote("/dashboard/jobs/" + job["id"] + "/", safe="/"))
    links = f'<a href="{base}result">zip</a> · <a href="{base}review">review.md</a>'
    until = f"<br>до {esc(job['result_until'])}" if job["result_until"] else ""
    return f'<td class="s">{links}{until}</td>'


def row(job):
    return ("<tr>" + cell(job["id"], cls="id") + cell(job["client"]) + cell(job["created"])
            + cell(*file_lines(job)) + cell(pages(job), cls="n") + cell(share(job), cls="n")
            + cell(steps_text(job), cls="s") + cell(*outcome(job)) + result_cell(job) + "</tr>\n")


def section(title, jobs):
    """One table of the page under a heading with its count; a line when there is nothing."""
    head = f"<h2>{title}: {len(jobs)}</h2>\n"
    if not jobs:
        return head + "<p>Заданий нет.</p>\n"
    columns = "".join(f"<th>{name}</th>" for name in COLUMNS)
    return head + (f"<table>\n<thead><tr>{columns}</tr></thead>\n<tbody>\n"
                   + "".join(map(row, jobs)) + "</tbody>\n</table>\n")


def page(jobs):
    """The whole dashboard: every job of jobs.list(), in three tables."""
    counts = Counter(job["state"] for job in jobs)
    summary = " · ".join(f"{label}: {counts[state]}" for state, label in STATE_WORDS)
    text = ('<!doctype html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
            f"<title>Задания docs-rentgen</title>\n<style>{STYLE}</style>\n</head>\n<body>\n"
            f"<h1>Задания docs-rentgen</h1>\n<p>{summary}</p>\n"
            f"<p>Время — UTC. Страница собрана в {iso(now())} и сама не обновляется.</p>\n")
    for title, states, newest_first in GROUPS:
        chosen = [job for job in jobs if job["state"] in states]
        # newest_first: by the time a job ended; the sort is stable, so jobs that ended in one
        # second keep the order of the reversed list, the later submitted on top.
        text += section(title, sorted(chosen[::-1], key=ended, reverse=True) if newest_first
                        else chosen)
    return text + "</body>\n</html>\n"


# --- the routes ------------------------------------------------------------------------------

def key_name(request, settings):
    """The client behind the key of this request, or None; the name goes to the log line."""
    name = api.authenticate(settings.keys, request.headers.get("authorization"))
    if name is not None:
        request.state.client = name
    return name


async def need_key(request, settings, optional=False):
    """Without a valid key: 401 and a question that makes the browser show its password window.
    optional: RENTGEN_DASHBOARD_OPEN lets the page go without a key; the links never go."""
    if key_name(request, settings) is None and not (optional and settings.dashboard_open):
        raise api.ApiError(401, "unauthorized", NO_KEY, {"WWW-Authenticate": CHALLENGE})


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


def reviews(jobs, job):
    """review.md of every file of a done job, in the job's order, as one text; None when the
    result is gone. Read from the zip: after the job nothing but result.zip stays on the disk."""
    found = result_file(jobs, job)
    if found is None:
        return None
    wanted = [f"{Path(f['name']).stem}/review.md" for f in job["files"]]
    with zipfile.ZipFile(found[0]) as z:
        names = set(z.namelist())
        parts = [z.read(name) for name in wanted if name in names]
    if not parts:
        raise RuntimeError("no review.md in the result zip")
    return b"\n".join(parts)


def make_page(settings, jobs):
    async def dashboard(request: Request):
        await need_key(request, settings, optional=True)
        items = await run_in_threadpool(jobs.list)
        return HTMLResponse(page(items), headers={"Content-Security-Policy": CSP})

    return dashboard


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


def make_review(settings, jobs):
    async def dashboard_review(request: Request):
        job = await ready(request, settings, jobs)
        text = await run_in_threadpool(reviews, jobs, job)
        if text is None:
            raise api.ApiError(410, "gone", "Результат удалён")
        return PlainTextResponse(text, headers={"Content-Disposition": INLINE_REVIEW})

    return dashboard_review


def routes(settings, jobs):
    """The routes of the dashboard: the page and its two links, for any valid key."""
    return [Route("/dashboard", make_page(settings, jobs), methods=["GET"]),
            Route("/dashboard/jobs/{job_id}/result", make_zip(settings, jobs), methods=["GET"]),
            Route("/dashboard/jobs/{job_id}/review", make_review(settings, jobs), methods=["GET"])]
