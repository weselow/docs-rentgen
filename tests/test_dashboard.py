"""Dashboard of the service: the real Jobs and Worker on a temporary volume, a fake MinerU,
no server, no network."""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import shutil
import tempfile
import time
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

HAVE_SERVICE = all(importlib.util.find_spec(name) for name in
                   ("starlette", "uvicorn", "python_multipart", "httpx"))

if HAVE_SERVICE:  # an ImportError here is a failure, not a skip
    from starlette.testclient import TestClient

    from docs_rentgen.service import api, dashboard
    from docs_rentgen.service import jobs as jobs_module
    from docs_rentgen.service.jobs import Engines, Jobs, Worker, WorkerSettings

KEYS = {"proj": "key-proj-0123456789", "agent": "key-agent-9876543210"}
WRONG = "wrong-key-000000000"
BODY = b"office body"  # what an uploaded office file holds: the fake MinerU never reads it
DOC_TEXT = "Секретная строка из текста документа"  # of document.md only: never on the page
HOSTILE_NAMES = ['<script>alert("x").doc', "<img src=x onerror=alert(1)>.doc", "а&б <в> «г».doc"]
HOSTILE_CLIENT = "<b>клиент</b>&сын"
HOSTILE_MESSAGE = "причина <script>alert(1)</script> & ещё"
TAGS = {"html", "head", "meta", "title", "style", "body", "main", "header", "h1", "p", "table",
        "thead", "tbody", "tr", "th", "td", "br", "a", "b", "span", "i", "small", "details", "summary",
        "form", "label", "input", "select", "option", "button"}
ATTRS = {"lang", "data-theme", "charset", "name", "content", "http-equiv", "class", "href", "title",
         "style", "role", "aria-label", "colspan", "scope", "method", "action", "enctype", "type",
         "multiple", "required", "accept", "value", "selected"}  # no src: nothing to load, nothing to run


class FakeOCR:
    """RapidOCR stand-in: office files are never rendered, so it is never asked."""

    def run(self, pix):
        return []


def fake_parse(paths, out_dir, tier, gpu, timeout, on_line=None):
    """engines.mineru_parse stand-in: one minimal MinerU zip per input file."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    mj = {"metadata": {"producer": {"name": "mineru", "version": "4.3.0"}},
          "extensions": {"mineru": {"tier": tier}},
          "pages": [{"page_idx": 0, "blocks": [
              {"type": "text", "content": [{"type": "text", "content": DOC_TEXT}]}]}]}
    zips = []
    for path in paths:
        zip_path = Path(out_dir) / f"{Path(path).stem}.zip"
        with zipfile.ZipFile(zip_path, "w") as z:
            z.writestr("middle_json.json", json.dumps(mj, ensure_ascii=False))
        zips.append(zip_path)
    return zips


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def basic(user, key):
    """What the browser sends after its password window: the name is free, the key is the password."""
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()}


class Shape(HTMLParser):
    """What a browser finds in a page: tags, attribute names, links and the text a reader sees."""

    def __init__(self, text):
        super().__init__()
        self.tags, self.attrs, self.links, self.text = [], [], [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.extend(attrs)
        self.links.extend(value for name, value in attrs if name in ("href", "src"))

    def handle_data(self, data):
        self.text.append(data)


@unittest.skipUnless(HAVE_SERVICE, "group service is not installed")
class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stdout = mock.patch("sys.stdout", new_callable=io.StringIO).start()  # JSON log lines
        self.stderr = mock.patch("sys.stderr", new_callable=io.StringIO).start()  # WARNING: lines
        self.addCleanup(mock.patch.stopall)
        self.settings = api.Settings(keys=dict(KEYS), data=self.tmp / "data")
        self.jobs = Jobs(self.settings.data)
        self.addCleanup(self.jobs.close)
        self.app = api.make_app(dashboard.routes(self.settings, self.jobs))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        engines = Engines(ocr=FakeOCR(), free_gpu=lambda gpus, min_free: 0, parse=fake_parse)
        self.worker = Worker(self.jobs, engines, WorkerSettings(poll_s=0.01), light=True)  # office jobs

    def submit(self, *names, client="proj"):
        """A queued job straight in the list, as POST /jobs leaves it; returns its id."""
        return self.jobs.submit(client, [(name, BODY) for name in names])

    def run_job(self, *names, client="proj"):
        """A job the worker took and finished; returns its id."""
        job_id = self.submit(*names, client=client)
        self.assertTrue(self.worker.step())
        return job_id

    def fail_job(self, name="с ошибкой.doc"):
        """A job whose parse failed; returns its id. The fake MinerU works again afterwards."""
        job_id = self.submit(name)
        parse, self.worker.engines.parse = self.worker.engines.parse, mock.Mock(
            side_effect=RuntimeError("MinerU exited with code 1"))
        self.assertTrue(self.worker.step())
        self.worker.engines.parse = parse
        return job_id

    def page(self):
        response = self.client.get("/dashboard", headers=bearer(KEYS["proj"]))
        self.assertEqual(response.status_code, 200, response.text)
        return response.text

    def links(self, job_id):
        return (f"/dashboard/jobs/{job_id}/result", f"/dashboard/jobs/{job_id}/review",
                f"/dashboard/jobs/{job_id}/document")

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertEqual(set(body), {"error", "message"})
        self.assertEqual(body["error"], code)
        self.assertRegex(body["message"], "[а-яА-Я]")  # a message in Russian
        return body

    def assert_refused(self, response):
        """401 with the question that makes a browser show its password window."""
        body = self.assert_error(response, 401, "unauthorized")
        self.assertEqual(response.headers["www-authenticate"], 'Basic realm="docs-rentgen"')
        for key in KEYS.values():
            self.assertNotIn(key, response.text)
        return body

    def logs(self):
        return [json.loads(line) for line in self.stdout.getvalue().splitlines()
                if line.startswith("{")]

    # --- what the page shows ---------------------------------------------------------------

    def test_page_shows_jobs_in_all_states(self):
        done = self.run_job("скан.doc", "смета.doc")
        failed = self.fail_job()
        gone = self.run_job("бывший готовым.doc")
        self.assertEqual(self.jobs.delete(gone), "deleted")
        running = self.submit("в работе.doc")
        self.assertTrue(self.jobs.claim(running, {"wait_s": 4}))
        queued, second = self.submit("в очереди.doc"), self.submit("второй.doc")
        ready, broken = self.jobs.get(done), self.jobs.get(failed)
        text = self.page()
        at = dashboard.now()
        hhmm = lambda stamp: dashboard.when(stamp, at)                    # noqa: E731
        for heading in ('В работе<span>1</span>', 'В очереди<span>2</span>', 'Завершённые<span>3</span>',
                        '2 в очереди, 1 в работе, 1 готово, <span class="err">1 ошибка</span>, 1 удалено.'):
            self.assertIn(heading, text)
        for job_id in (done, failed, gone, running, queued, second):  # every job of every state
            self.assertIn(f'title="{job_id}">{job_id[:8]}<', text)
        self.assertIn("<summary>2 файла, 2 страницы</summary>скан.doc, 1 страница<br>смета.doc, 1 страница",
                      text)                                                # several files: a fold
        self.assertIn('<td class="n">0 из 2</td>', text)                   # doubts / blocks
        for label, seconds in (("очередь", ready["steps"]["wait_s"]), ("MinerU", ready["steps"]["mineru_s"])):
            self.assertIn(f'title="{label}: {seconds} с"', text)           # the parts of the bar
        self.assertIn('title="очередь: 4 с"', text)
        self.assertIn(" с и идёт<small>", text)                            # the running job
        self.assertLess(text.index("место 1"), text.index("место 2"))      # the queue in order
        self.assertIn("в очереди без видеокарты, место 1", text)        # .doc jobs: the light lane
        self.assertLess(text.index(running), text.index(queued))          # at work on top
        self.assertIn(f"в работе с {hhmm(self.jobs.get(running)['started'])}", text)
        self.assertIn(f"готово в {hhmm(ready['finished'])}", text)
        self.assertIn(f"хранится до {hhmm(ready['result_until'])}", text)  # links live until then
        self.assertIn('<b class="err">Ошибка:</b> Не удалось разобрать документ', text)
        self.assertIn(f"<small>parse_failed, {hhmm(broken['finished'])}</small>", text)
        self.assertIn(f"результат удалён {hhmm(self.jobs.get(gone)['deleted'])}", text)
        self.assertIn("бывший готовым.doc, 1 страница", text)              # the record stays
        for path in self.links(done):
            self.assertIn(f'href="{path}"', text)                           # ready: all three links
        for job_id in (failed, gone, running, queued):
            self.assertNotIn(f"/dashboard/jobs/{job_id}/", text)           # nothing to download

    def test_queued_light_job_says_it_waits_without_a_gpu(self):
        at = dashboard.now()
        job = {"state": "queued", "position": 3, "created": at.strftime(dashboard.STAMP)}
        self.assertTrue(dashboard.outcome({**job, "lane": "light"}, at).startswith(
            "в очереди без видеокарты, место 3<small>"))
        self.assertTrue(dashboard.outcome({**job, "lane": "heavy"}, at).startswith(
            "в очереди, место 3<small>"))                                   # the GPU queue as before

    def test_empty_list_says_so_once(self):
        text = self.page()
        self.assertEqual(text.count("Заданий нет."), 1)
        self.assertNotIn("<table", text)

    def test_hundreds_of_jobs_are_listed_finished_newest_first(self):
        self.jobs.max_queue = 10 ** 6
        first, second, third = [self.run_job(f"{n}.doc") for n in ("раз", "два", "три")]
        ids = [self.submit(f"файл {i}.doc") for i in range(300)]
        began, text = time.monotonic(), self.page()
        self.assertLess(time.monotonic() - began, 5)                       # a page, not a wait
        for job_id in ids:                                                # queued: the cell only
            self.assertEqual(text.count(job_id), 1, job_id)
        for job_id in (first, second, third):                             # done: the cell and three links
            self.assertEqual(text.count(job_id), 4, job_id)
        places = [text.index(job_id) for job_id in ids]
        self.assertEqual(places, sorted(places))                           # the queue in order
        ended = [text.index(job_id) for job_id in (first, second, third)]
        self.assertEqual(ended, sorted(ended, reverse=True))               # the latest on top
        self.assertLess(len(text), 300 * 2000)                             # about a page per row

    def test_finished_jobs_are_sorted_by_when_they_ended(self):
        """Not by when they came: a job that waited for a card for hours is still news when it ends."""
        slow = self.submit("ждал карту.doc")
        self.assertTrue(self.jobs.claim(slow, {"wait_s": 5}))
        fast = self.run_job("быстрый.doc")                                  # came later, ended earlier
        hours_later = datetime.now(timezone.utc) + timedelta(hours=6)
        with mock.patch.object(jobs_module, "now", return_value=hours_later):
            self.assertTrue(self.jobs.fail(slow, "timeout", jobs_module.MESSAGES["timeout"],
                                           {"wait_s": 5, "run_s": 1}))
        text = self.page()
        self.assertLess(text.index(slow), text.index(fast))                 # the later end on top

    def test_every_state_of_a_job_has_its_place_on_the_page(self):
        """jobs.STATES is the truth: a new state there must show up here, not vanish."""
        states = set(jobs_module.STATES)
        self.assertEqual({state for state, *_ in dashboard.STATE_WORDS}, states)  # the summary line
        self.assertEqual({s for _, group, _ in dashboard.GROUPS for s in group}, states)  # tables
        self.assertEqual(len(dashboard.GROUPS), 3)

    def test_page_refreshes_itself_only_while_jobs_wait_or_run(self):
        refresh = '<meta http-equiv="refresh" content="15">'
        done = self.run_job("готово.doc")
        self.assertRegex(self.page(), r"Время по UTC\. Страница собрана в \d\d:\d\d:\d\d, сама не обновляется")
        self.assertNotIn("http-equiv", self.page())                        # only finished jobs
        queued = self.submit("ждёт.doc")
        self.assertIn(refresh, self.page())
        self.assertIn("обновляется раз в 15 секунд", self.page())
        self.assertTrue(self.jobs.claim(queued, {"wait_s": 1}))
        self.assertIn(refresh, self.page())                                # running
        self.assertTrue(self.jobs.finish(queued, [{**f, "path": "f0.doc"} for f in self.jobs.get(done)["files"]],
                                         {"wait_s": 1, "run_s": 1}))
        self.assertNotIn("http-equiv", self.page())

    def test_theme_is_light_by_default_and_kept_in_a_cookie(self):
        text = self.page()
        self.assertIn('<html lang="ru">', text)                            # light: no data-theme
        self.assertIn('<b>светлая</b><a href="/dashboard?theme=dark">тёмная</a>', text)
        response = self.client.get("/dashboard?theme=dark", headers=bearer(KEYS["proj"]),
                                   follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/dashboard")
        cookie = response.headers["set-cookie"]
        for part in ("rentgen_theme=dark", "Path=/dashboard", "SameSite=strict", "Max-Age=31536000",
                     "HttpOnly"):
            self.assertIn(part.lower(), cookie.lower())
        dark = self.page()                                                 # the client keeps the cookie
        self.assertIn('<html lang="ru" data-theme="dark">', dark)
        self.assertIn('<a href="/dashboard?theme=light">светлая</a><b>тёмная</b>', dark)
        for odd in ("blue", "", "<b>"):                                    # anything else is light
            response = self.client.get("/dashboard", params={"theme": odd}, headers=bearer(KEYS["proj"]),
                                       follow_redirects=False)
            self.assertIn("rentgen_theme=light", response.headers["set-cookie"])
        self.client.cookies.set("rentgen_theme", "<script>", path="/dashboard")
        self.assertIn('<html lang="ru">', self.page())

    def test_theme_link_needs_the_key_like_the_page(self):
        self.assert_refused(self.client.get("/dashboard?theme=dark", follow_redirects=False))
        self.settings.dashboard_open = True
        self.assertEqual(self.client.get("/dashboard?theme=dark", follow_redirects=False).status_code, 303)

    def test_step_bars_share_one_scale(self):
        def job(state, steps, started=None):
            return {"id": "0" * 32, "client": "c", "state": state, "steps": steps, "started": started,
                    "files": [{"name": "a.pdf"}]}

        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        long = job("done", {"wait_s": 20, "mineru_s": 100, "blocks_s": 60, "merge_s": 4, "run_s": 180})
        short = job("done", {"wait_s": 2, "mineru_s": 10, "run_s": 10})
        live = job("running", {"wait_s": 10}, started="2026-12-05T11:59:00Z")  # 60 s so far
        scale = 200                                                        # wait + run of the longest
        self.assertEqual(dashboard.took(long, at), (200, False))
        self.assertEqual(dashboard.took(live, at), (70, True))
        cell = dashboard.bar_cell(long, scale, at)
        for k, width in ((0, "10.0%"), (1, "50.0%"), (2, "30.0%"), (3, "2.0%")):
            self.assertIn(f'class="k{k}" style="width:{width}"', cell)
        self.assertIn('aria-label="очередь 20 с, распознавание 180 с: MinerU 100 с, блоки 60 с, '
                      'сборка 4 с"', cell)
        self.assertIn('<span class="sec">распознавание 180 с<small>очередь 20 с</small></span>', cell)
        self.assertIn('style="width:5.0%"', dashboard.bar_cell(short, scale, at))
        cell = dashboard.bar_cell(live, scale, at)
        self.assertIn('class="open" style="width:30.0%"', cell)           # 60 s no step reported yet
        self.assertIn("распознавание 60 с и идёт<small>очередь 10 с</small>", cell)  # since started
        self.assertIn('aria-label="очередь 10 с, распознавание 60 с и идёт: идёт 60 с"', cell)
        self.assertIn('"t none"', dashboard.bar_cell(job("queued", {}), scale, at))

    def test_time_says_recognition_apart_from_the_queue(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)

        def cell(state, steps, pages=(None,)):
            job = {"id": "0" * 32, "client": "c", "state": state, "steps": steps, "started": None,
                   "files": [{"name": f"{n}.pdf", "pages": p} for n, p in enumerate(pages)]}
            return dashboard.bar_cell(job, 100, at)

        done = cell("done", {"wait_s": 3, "mineru_s": 40, "run_s": 50}, pages=(10, 15))
        self.assertIn("распознавание 50 с<small>очередь 3 с · 2,0 с/стр.</small>", done)  # 50 / 25
        third = cell("done", {"wait_s": 0, "mineru_s": 9, "run_s": 10}, pages=(3,))
        self.assertIn("<small>очередь 0 с · 3,3 с/стр.</small>", third)    # one digit after the comma
        for pages in ((None,), (0,), (None, None)):                       # no pages: no rate
            self.assertNotIn("с/стр.", cell("done", {"wait_s": 3, "run_s": 50}, pages=pages))
        failed = cell("failed", {"wait_s": 2, "mineru_s": 7, "run_s": 8}, pages=(4,))
        self.assertIn("распознавание 8 с<small>очередь 2 с · 2,0 с/стр.</small>", failed)
        # No free card: failed before the run, nothing but the wait was counted.
        no_gpu = cell("failed", {"wait_s": 600})
        self.assertIn('<span class="sec"><small>очередь 600 с</small></span>', no_gpu)
        self.assertNotIn("распознавание", no_gpu)
        self.assertIn('aria-label="очередь 600 с"', no_gpu)
        # A crash between the steps and run_s: the steps saved stand for the run.
        cut = cell("failed", {"wait_s": 1, "mineru_s": 20, "blocks_s": 5})
        self.assertIn("распознавание 25 с<small>очередь 1 с</small>", cut)
        self.assertNotIn("с/стр.", cell("running", {"wait_s": 1, "mineru_s": 20}, pages=(5,)))

    def test_document_link_gives_every_document_md_in_order(self):
        job_id = self.run_job("скан.doc", "смета.doc")
        self.assertIn(f'href="/dashboard/jobs/{job_id}/document">document.md</a>', self.page())
        response = self.client.get(self.links(job_id)[2], headers=basic("x", KEYS["agent"]))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "text/plain; charset=utf-8")  # never HTML
        self.assertIn('inline; filename="document.md"', response.headers["content-disposition"])
        with zipfile.ZipFile(self.jobs.result_path(job_id)) as z:
            expected = b"\n".join([z.read("скан/document.md"), z.read("смета/document.md")])
        self.assertEqual(response.content, expected)                      # both files, in order
        self.assertIn(DOC_TEXT, response.text)

    def test_running_tail_is_never_negative(self):
        # Steps saved, the zip still being written: the rounded steps outrun the time since start.
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        live = {"id": "0" * 32, "client": "c", "state": "running", "started": "2026-12-05T11:58:20Z",
                "steps": {"wait_s": 5, "mineru_s": 60, "blocks_s": 40, "merge_s": 3},  # 108 s > 105 s
                "files": [{"name": "a.pdf"}]}
        self.assertEqual(dashboard.took(live, at), (108, True))           # not less than the steps
        cell = dashboard.bar_cell(live, 108, at)
        self.assertNotRegex(cell, r"-\d")                                  # no negative seconds or width
        self.assertIn("идёт 0 с", cell)
        self.assertIn("распознавание 103 с и идёт", cell)                 # 108 s less the wait

    def running(self, progress, started="2026-12-05T11:00:00Z"):
        """A running job of the page's list with this progress, as jobs.public gives it."""
        return {"id": "0" * 32, "client": "c", "state": "running", "started": started,
                "steps": {"wait_s": 1}, "files": [{"name": "a.pdf"}], "progress": progress}

    def test_progress_line_says_the_stage_and_where_it_is(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        fresh = "2026-12-05T11:59:58Z"                                     # 2 s before the page

        def line(**progress):
            return dashboard.outcome(self.running({**progress, "at": fresh}), at)

        self.assertEqual(line(stage="mineru", files=3, pages=180),
                         "в работе с 11:00<small>MinerU · 3 файла, 180 стр. · только что</small>")
        self.assertIn("<small>MinerU · 1 файл · только что</small>", line(stage="mineru", files=1))
        self.assertIn("<small>чтение блоков · файл 2 из 3 · стр. 14 из 40 · только что</small>",
                      line(stage="blocks", file=2, files=3, name="b.pdf", page=14, pages=40))
        self.assertIn("<small>чтение блоков 120 из 300 · только что</small>",
                      line(stage="blocks", blocks_done=120, blocks=300))
        self.assertIn("<small>чтение блоков 0 из 300 · только что</small>",
                      line(stage="blocks", blocks_done=0, blocks=300))   # nothing read yet is a count
        self.assertIn("<small>сборка · файл 2 из 3 · стр. 14 из 40 · только что</small>",
                      line(stage="merge", file=2, files=3, name="b.pdf", page=14, pages=40))
        self.assertIn("<small>сборка · файл 1 из 1 · только что</small>",
                      line(stage="merge", file=1, files=1, name="план.dxf"))  # a drawing: no pages
        # After 4w8.5 MinerU tells its file and window too: the same parts, no dashboard change.
        self.assertIn("<small>MinerU · файл 1 из 2 · стр. 21 из 90 · только что</small>",
                      line(stage="mineru", file=1, files=2, name="a.pdf", page=21, pages=90))

    def test_progress_line_never_names_the_file(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        cell = dashboard.outcome(self.running({"stage": "merge", "file": 1, "files": 1,
                                               "name": HOSTILE_NAMES[0], "at": "2026-12-05T11:59:59Z"}), at)
        self.assertNotIn("script", cell)                                   # the name is in «Файлы»
        self.assertIn("сборка · файл 1 из 1", cell)

    def test_progress_age_turns_amber_when_nothing_moves(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)

        def age(stamp):
            return dashboard.outcome(self.running({"stage": "merge", "at": stamp}), at)

        self.assertIn("сборка · только что</small>", age("2026-12-05T11:59:57Z"))
        self.assertIn("сборка · 42 с назад</small>", age("2026-12-05T11:59:18Z"))
        self.assertIn("сборка · 4 мин назад</small>", age("2026-12-05T11:55:30Z"))
        self.assertIn("сборка · 5 мин назад</small>", age("2026-12-05T11:55:00Z"))  # STALE_S: not yet
        stale = age("2026-12-05T11:52:40Z")                                # 7 min 20 s
        self.assertIn('сборка · <b class="stale">хода нет 7 мин</b></small>', stale)
        self.assertNotIn("stale", age("2026-12-05T11:55:00Z"))
        self.assertIn("только что", age("2026-12-05T12:00:09Z"))          # a clock ahead of the page
        self.assertIn("сборка · только что</small>", age("2026-12-05T12:01:00Z"))  # a minute ahead: still skew

    def test_progress_age_from_the_future_is_not_said(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        for stamp in ("2026-12-05T12:01:01Z", "2026-12-05T13:00:00Z", "2099-01-01T00:00:00Z"):
            line = dashboard.outcome(self.running({"stage": "merge", "at": stamp}), at)
            self.assertIn("<small>сборка</small>", line)                # the age is unknown, not "только что"

    def test_progress_age_past_an_hour_is_in_hours(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)

        def age(stamp):
            return dashboard.outcome(self.running({"stage": "merge", "at": stamp}), at)

        self.assertIn("хода нет 59 мин</b>", age("2026-12-05T11:00:30Z"))
        self.assertIn("хода нет 1 ч</b>", age("2026-12-05T11:00:00Z"))
        self.assertIn("хода нет 1 ч 15 мин</b>", age("2026-12-05T10:44:50Z"))
        self.assertIn("хода нет 26 ч</b>", age("2026-12-04T10:00:00Z"))   # a day: hours, no minutes
        self.assertEqual(dashboard.ago(3 * 3600 + 120), "3 ч 2 мин")       # the same words before "назад"
        self.assertEqual(dashboard.STALE_S, 300)
        self.assertIn(".stale{color:var(--doubt)", dashboard.STYLE)       # the amber of HIGH_DOUBTS

    def test_running_job_without_progress_says_only_since_when(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        self.assertEqual(dashboard.outcome(self.running(None), at), "в работе с 11:00")
        job = self.running(None)
        del job["progress"]                                                # a list without the field
        self.assertEqual(dashboard.outcome(job, at), "в работе с 11:00")

    def test_odd_progress_leaves_out_what_it_cannot_say(self):
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)

        def cell(progress):
            return dashboard.outcome(self.running(progress), at)

        for junk in ("text", 5, [], {}, {"stage": None}, {"stage": ["merge"]}, {"at": "вчера"},
                     {"stage": "unknown"}, {"file": "2", "files": "3"}, {"page": -1, "pages": 0},
                     {"blocks_done": True, "blocks": 3}, {"at": None}, {"at": 7}):
            self.assertEqual(cell(junk), "в работе с 11:00", junk)          # nothing to say: no line
        self.assertIn("<small>файл 2 из 3 · только что</small>",
                      cell({"stage": "later", "file": 2, "files": 3, "at": "2026-12-05T11:59:59Z"}))
        self.assertIn("<small>сборка · файл 2</small>", cell({"stage": "merge", "file": 2, "files": "x"}))
        self.assertIn("<small>сборка · стр. 4</small>", cell({"stage": "merge", "page": 4, "pages": None}))
        self.assertIn("<small>сборка</small>", cell({"stage": "merge", "at": "2026-13-45T99:00:00Z"}))
        self.assertIn("<small>MinerU · 2 файла</small>", cell({"stage": "mineru", "files": 2, "pages": 0}))

    def test_progress_line_is_escaped_and_on_the_page(self):
        job_id = self.submit("скан.doc")
        self.assertTrue(self.jobs.claim(job_id, {"wait_s": 1}))
        self.jobs.progress(job_id, {"stage": "<b>merge</b>", "file": 1, "files": 1, "name": HOSTILE_NAMES[1]})
        page = self.page()
        self.assertIn("в работе с ", page)
        self.assertIn("<small>файл 1 из 1 · только что</small>", page)   # the odd stage is left out
        self.assertNotIn("onerror", page)
        self.assertNotIn("<b>merge", page)

    def test_russian_numbers_and_shares(self):
        one, few, many = "страница", "страницы", "страниц"
        self.assertEqual([dashboard.plural(n, one, few, many) for n in (0, 1, 2, 5, 11, 21, 22, 25)],
                         ["0 страниц", "1 страница", "2 страницы", "5 страниц", "11 страниц",
                          "21 страница", "22 страницы", "25 страниц"])

        def job(blocks, doubts):
            return {"files": [{"blocks": b, "doubts": d} for b, d in zip(blocks, doubts)]}

        self.assertEqual(dashboard.share(job([340], [7])), (7, 340, "2,1%"))
        self.assertEqual(dashboard.share(job([100, 100], [3, 2])), (5, 200, "2,5%"))
        self.assertEqual(dashboard.share(job([3], [4])), (4, 3, "133,3%"))  # counts as they are
        for blocks in ([], [0], [None]):
            self.assertIsNone(dashboard.share(job(blocks, [0])))            # nothing counted yet

        def cell(blocks, doubts, state="done"):
            return dashboard.doubts_cell({"state": state, **job(blocks, doubts)})

        self.assertEqual(cell([340], [7]), '<td class="n">7 из 340<small>2,1%</small></td>')
        self.assertEqual(cell([100], [5]), '<td class="n">5 из 100<small>5,0%</small></td>')  # 5% is fine
        self.assertEqual(cell([100], [6]), '<td class="n high">6 из 100<small>6,0%</small></td>')
        self.assertEqual(cell([12], [0]), '<td class="n">0 из 12</td>')
        self.assertEqual(cell([], [], "queued"), '<td class="n none"></td>')
        self.assertEqual(cell([], [], "failed"), '<td class="n dash">—</td>')

    def test_times_are_short_on_the_day_of_the_page(self):
        at = datetime(2026, 12, 5, 18, tzinfo=timezone.utc)
        self.assertEqual(dashboard.when("2026-12-05T07:05:09Z", at), "07:05")
        self.assertEqual(dashboard.when("2026-12-08T17:31:00Z", at), "8 дек. 17:31")
        self.assertEqual(dashboard.when("2025-05-01T00:00:00Z", at), "1 мая 2025 00:00")

    # --- what came from a client stays text ----------------------------------------------------

    def test_file_names_clients_and_errors_are_shown_as_text(self):
        self.submit(*HOSTILE_NAMES, client=HOSTILE_CLIENT)
        broken = self.submit("с ошибкой.doc")
        self.assertTrue(self.jobs.claim(broken, {"wait_s": 1}))
        self.assertTrue(self.jobs.fail(broken, "parse_failed", HOSTILE_MESSAGE, {"wait_s": 1, "run_s": 2}))
        response = self.client.get("/dashboard", headers=bearer(KEYS["proj"]))
        found = Shape(response.text)
        self.assertLessEqual(set(found.tags), TAGS)                       # nothing smuggled in
        self.assertLessEqual({name for name, _ in found.attrs}, ATTRS)
        self.assertEqual(found.links, ["/dashboard?theme=dark"])           # no done job: no other link
        self.assertIn("<details><summary>3 файла</summary>&lt;script&gt;", response.text)  # in the fold too
        text = "".join(found.text)
        for hostile in (*HOSTILE_NAMES, HOSTILE_CLIENT, HOSTILE_MESSAGE):  # a reader sees it whole
            self.assertIn(hostile, text)
        for markup in ("<script", "<img", "<b>клиент"):                     # signs, not tags
            self.assertNotIn(markup, response.text)

    def test_a_name_cannot_close_a_tag(self):
        """The first wall is Jobs.submit: no slash in a name, so no closing tag in it."""
        for name in ("</td></tr>.doc", "a/b.doc", "a\\b.doc"):
            with self.assertRaises(ValueError):
                self.submit(name)

    def test_page_loads_nothing_and_runs_nothing(self):
        self.run_job("скан.doc")
        response = self.client.get("/dashboard", headers=bearer(KEYS["proj"]))
        rules = {rule.split()[0]: rule for rule in response.headers["content-security-policy"].split(";")}
        self.assertEqual(rules["default-src"].strip(), "default-src 'none'")  # nothing from anywhere
        self.assertNotIn("script-src", rules)                             # so no script at all
        self.assertEqual(rules["form-action"].strip(), "form-action 'self'")  # the form posts only here
        self.assertTrue(all("'unsafe-inline'" not in rule for name, rule in rules.items()
                            if name != "style-src"), rules)               # styles only, no script
        found = Shape(response.text)
        self.assertLessEqual(set(found.tags), TAGS)                      # no script, img, link, iframe
        self.assertLessEqual({name for name, _ in found.attrs}, ATTRS)
        self.assertEqual(len(found.links), 4)                             # only our own: the theme and three
        self.assertEqual(found.links[0], "/dashboard?theme=dark")
        for link in found.links[1:]:
            self.assertRegex(link, r"^/dashboard/jobs/[0-9a-f]{32}/(result|review|document)$")
        for style in (value for name, value in found.attrs if name == "style"):
            self.assertRegex(style, r"^width:\d+\.\d%$")                     # bar widths, nothing else

    # --- the upload form ------------------------------------------------------------------------

    def upload(self, *names, headers=None, **fields):
        """POST /dashboard/jobs as the browser sends the form; the answer is not followed."""
        return self.client.post("/dashboard/jobs", files=[("file", (name, BODY)) for name in names],
                                data=fields, headers=headers or {}, follow_redirects=False)

    def test_page_has_the_upload_form_above_the_table(self):
        self.run_job("скан.doc")
        text = self.page()
        self.assertIn('<form class="up" method="post" action="/dashboard/jobs" '
                      'enctype="multipart/form-data">', text)
        self.assertIn('<input type="file" name="file" multiple required', text)
        self.assertIn('<option value="advanced" selected>advanced</option>', text)   # the API default
        self.assertIn('<option value="paddle-vl" selected>paddle-vl</option>', text)
        for value in (*api.TIERS, *api.TEXT_OCR):
            self.assertIn(f'<option value="{value}"', text)
        self.assertIn("<button>Распознать</button>", text)
        self.assertLess(text.index("<form"), text.index("<table"))
        self.settings.dashboard_open = True
        self.assertIn("<form", self.client.get("/dashboard").text)          # the open page has it too

    def test_form_has_the_box_field_and_passes_it_to_the_job(self):
        self.run_job("скан.doc")
        self.assertIn('<input type="text" name="box">', self.page())
        self.assertEqual(self.upload("план.dxf", headers=bearer(KEYS["proj"]), box="1 2 30,5 40").status_code, 303)
        self.assertEqual(self.jobs.list()[-1]["box"], [1.0, 2.0, 30.5, 40.0])

    def test_form_upload_makes_a_job_of_the_key_client(self):
        response = self.upload("скан.doc", "смета.doc", headers=basic("x", KEYS["agent"]),
                               tier="basic", text_ocr="rapidocr")
        self.assertEqual(response.status_code, 303, response.text)
        self.assertEqual(response.headers["location"], "/dashboard")      # back to the list
        [job] = self.jobs.list()
        self.assertEqual((job["client"], job["tier"], job["text_ocr"], job["state"]),
                         ("agent", "basic", "rapidocr", "queued"))
        self.assertEqual([f["name"] for f in job["files"]], ["скан.doc", "смета.doc"])
        [line] = [line for line in self.logs() if line["event"] == "http"]
        self.assertEqual((line["method"], line["status"], line["client"], line["job"]),
                         ("POST", 303, "agent", job["id"]))
        self.assertEqual(self.upload("а.doc", headers=bearer(KEYS["proj"])).status_code, 303)
        self.assertEqual(self.jobs.list()[-1]["tier"], "advanced")       # the defaults of the API

    def test_open_dashboard_uploads_without_a_key_as_dashboard(self):
        self.settings.dashboard_open = True
        self.assertEqual(self.upload("а.doc").status_code, 303)
        self.assertEqual(self.upload("б.doc", headers=bearer(KEYS["proj"])).status_code, 303)
        self.assertEqual([job["client"] for job in self.jobs.list()], ["dashboard", "proj"])

    def test_closed_dashboard_refuses_an_upload_without_a_key(self):
        for headers in ({}, bearer(WRONG), basic("x", WRONG)):
            self.assert_refused(self.upload("а.doc", headers=headers))
        self.assertEqual(self.jobs.list(), [])

    def test_upload_errors_are_html_pages_with_their_status(self):
        key = bearer(KEYS["proj"])
        cases = [(lambda: self.upload("а.<b>x", headers=key), 400, "«.&lt;b&gt;x»"),  # escaped
                 (lambda: self.upload(headers=key), 400, "multipart/form-data"),  # no file: no form
                 (lambda: self.upload("а.doc", headers=key, tier="huge"), 400, "tier — одно из")]
        for make, status, said in cases:
            with self.subTest(said=said):
                response = make()
                self.assertEqual(response.status_code, status, response.text)
                self.assertTrue(response.headers["content-type"].startswith("text/html"))
                self.assertIn(said, response.text)
                self.assertIn('<a href="/dashboard">', response.text)       # the way back
                self.assertNotIn("<b>x", response.text)
                self.assertIn("form-action 'self'", response.headers["content-security-policy"])
                found = Shape(response.text)
                self.assertLessEqual(set(found.tags), TAGS)
        self.settings.max_file_mb = 0.000001
        response = self.upload("а.doc", headers=key)
        self.assertEqual(response.status_code, 413)
        self.assertIn("Файл больше", response.text)
        self.settings.max_file_mb, self.settings.max_queue = 200, 0
        response = self.upload("а.doc", headers=key)
        self.assertEqual(response.status_code, 503)
        self.assertIn("Очередь заполнена", response.text)
        self.assertEqual(self.jobs.list(), [])
        self.assertEqual(list((self.settings.data / "incoming").iterdir()), [])  # nothing left behind

    # --- the key --------------------------------------------------------------------------------

    def test_page_is_closed_without_a_key(self):
        self.run_job("скан.doc")
        for headers in ({}, bearer(WRONG), bearer(KEYS["proj"][:-1]), {"Authorization": KEYS["proj"]},
                        basic("x", WRONG), {"Authorization": "Basic !!!"}, {"Authorization": "Bearer"}):
            self.assert_refused(self.client.get("/dashboard", headers=headers))
        self.assertEqual(self.page().count("скан.doc"), 1)
        for user in ("", "любое имя", "x"):                             # the name is free (no colon in it)
            self.assertEqual(self.client.get("/dashboard", headers=basic(user, KEYS["agent"])).status_code, 200)

    def test_open_variable_opens_the_page_but_not_the_links(self):
        self.settings.dashboard_open = True
        job_id = self.run_job("скан.doc")
        self.assertEqual(self.client.get("/dashboard").status_code, 200)
        self.assertIn("скан.doc", self.client.get("/dashboard").text)
        self.assertEqual(self.client.get("/dashboard", headers=bearer(WRONG)).status_code, 200)  # open is open
        for path in self.links(job_id):
            for headers in ({}, bearer(WRONG), basic("x", WRONG)):
                self.assert_refused(self.client.get(path, headers=headers))
            self.assertEqual(self.client.get(path, headers=bearer(KEYS["agent"])).status_code, 200)
            self.assertEqual(self.client.get(path, headers=basic("любое имя", KEYS["proj"])).status_code, 200)

    def test_key_is_asked_before_the_job_is_looked_up(self):
        job_id = self.run_job("скан.doc")
        for path in (f"/dashboard/jobs/{'0' * 32}/result", f"/dashboard/jobs/{job_id}/review",
                     f"/dashboard/jobs/{job_id}/document"):
            self.assert_refused(self.client.get(path))                    # not 404: nothing is told
            self.assert_refused(self.client.get(path, headers=bearer(WRONG)))

    def test_any_key_opens_the_links_of_any_clients_job(self):
        job_id = self.run_job("скан.doc", client="agent")                  # the API would say 404
        for path in self.links(job_id):
            self.assertEqual(self.client.get(path, headers=bearer(KEYS["proj"])).status_code, 200)

    # --- the links ------------------------------------------------------------------------------

    def test_links_give_the_zip_and_the_reviews_of_a_done_job(self):
        job_id = self.run_job("скан.doc", "смета.doc")
        zip_response = self.client.get(self.links(job_id)[0], headers=basic("x", KEYS["proj"]))
        self.assertEqual(zip_response.status_code, 200, zip_response.text[:200])
        self.assertEqual(zip_response.headers["content-type"], "application/zip")
        self.assertIn(f'filename="{job_id}.zip"', zip_response.headers["content-disposition"])
        self.assertEqual(zip_response.content, self.jobs.result_path(job_id).read_bytes())
        review = self.client.get(self.links(job_id)[1], headers=bearer(KEYS["agent"]))
        self.assertEqual(review.status_code, 200)
        self.assertEqual(review.headers["content-type"], "text/plain; charset=utf-8")  # never HTML
        self.assertIn('inline; filename="review.md"', review.headers["content-disposition"])
        with zipfile.ZipFile(self.jobs.result_path(job_id)) as z:
            expected = b"\n".join([z.read("скан/review.md"), z.read("смета/review.md")])
        self.assertEqual(review.content, expected)                        # both files, in order
        self.assertLess(review.text.index("по файлу: скан.doc"), review.text.index("по файлу: смета.doc"))

    def test_review_of_one_file_is_that_file(self):
        job_id = self.run_job("скан.doc")
        with zipfile.ZipFile(self.jobs.result_path(job_id)) as z:
            expected = z.read("скан/review.md")
        response = self.client.get(self.links(job_id)[1], headers=bearer(KEYS["proj"]))
        self.assertEqual(response.content, expected)

    def test_no_link_to_a_deleted_result(self):
        job_id = self.run_job("скан.doc")
        self.assertIn(self.links(job_id)[0], self.page())
        self.assertEqual(self.jobs.delete(job_id), "deleted")
        text = self.page()
        self.assertIn(job_id, text)                                        # the record stays
        self.assertIn(f"результат удалён {dashboard.when(self.jobs.get(job_id)['deleted'], dashboard.now())}", text)
        self.assertNotIn(f"/dashboard/jobs/{job_id}/", text)
        for path in self.links(job_id):                                    # a stale bookmark too
            self.assert_error(self.client.get(path, headers=bearer(KEYS["proj"])), 410, "gone")
        self.settings.dashboard_open = True
        self.assertNotIn(f"/dashboard/jobs/{job_id}/", self.client.get("/dashboard").text)

    def test_result_that_went_between_page_and_click_is_gone(self):
        job_id = self.run_job("скан.doc")
        self.assertIn(self.links(job_id)[0], self.page())
        self.jobs.result_path(job_id).unlink()                             # e.g. the clean-up, mid-way
        self.assertEqual(self.jobs.get(job_id)["state"], "done")           # the record says nothing yet
        for path in self.links(job_id):
            self.assert_error(self.client.get(path, headers=bearer(KEYS["proj"])), 410, "gone")

    def test_deadline_blocks_zip_and_review_before_retention_runs(self):
        job_id = self.run_job("скан.doc")
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        with mock.patch.object(dashboard, "now", return_value=at):
            for until, expected in ((at + timedelta(seconds=1), 200),
                                    (at - timedelta(seconds=1), 410)):
                self.jobs._update(job_id, {"result_until": until.isoformat()}, "1 = 1")
                for path in self.links(job_id):
                    with self.subTest(result_until=until, path=path):
                        response = self.client.get(path, headers=bearer(KEYS["proj"]))
                        if expected == 410:
                            self.assert_error(response, 410, "gone")
                            self.assertEqual(response.json()["message"], "Результат удалён")
                        else:
                            self.assertEqual(response.status_code, 200)
                        self.assertEqual(self.jobs.get(job_id)["state"], "done")

    def test_links_of_jobs_without_a_result_answer_not_ready(self):
        failed = self.fail_job()                                          # the oldest queued job goes first
        queued = self.submit("а.doc")
        running = self.submit("б.doc")
        self.assertTrue(self.jobs.claim(running, {"wait_s": 1}))
        for job_id in (queued, running):
            for path in self.links(job_id):
                self.assert_error(self.client.get(path, headers=bearer(KEYS["proj"])), 409, "not_ready")
        for path in self.links(failed):
            body = self.assert_error(self.client.get(path, headers=bearer(KEYS["proj"])), 409, "not_ready")
            self.assertIn("Не удалось разобрать документ", body["message"])

    def test_page_has_no_document_text(self):
        job_id = self.run_job("скан.doc")
        with zipfile.ZipFile(self.jobs.result_path(job_id)) as z:
            document = z.read("скан/document.md").decode("utf-8")
        self.assertIn(DOC_TEXT, document)                                 # the result does hold it…
        text = self.page()
        self.assertNotIn(DOC_TEXT, text)                                  # …the page never does
        self.assertIn(f'href="/dashboard/jobs/{job_id}/document">document.md</a>', text)  # a link only

    def test_unknown_and_odd_ids_are_not_found(self):
        for path in self.links("0" * 32):                                  # a well-shaped id, no job
            body = self.assert_error(self.client.get(path, headers=bearer(KEYS["proj"])), 404, "not_found")
            self.assertEqual(body["message"], "Такого задания нет")
        for job_id in ("A" * 32, "..", "x" * 5000, "%00", ""):
            for path in self.links(job_id):
                self.assert_error(self.client.get(path, headers=bearer(KEYS["proj"])), 404, "not_found")

    def test_wrong_method_and_address_answer_in_json(self):
        self.assert_error(self.client.post("/dashboard", headers=bearer(KEYS["proj"])), 405, "bad_request")
        self.assert_error(self.client.post(self.links("0" * 32)[0], headers=bearer(KEYS["proj"])),
                          405, "bad_request")
        self.assert_error(self.client.get("/dashboard/nothing", headers=bearer(KEYS["proj"])), 404, "not_found")

    # --- logs and failures ----------------------------------------------------------------------

    def test_logs_have_no_keys_names_or_texts(self):
        name = "секретное-имя-заказчика.doc"  # must never reach a log line
        job_id = self.run_job(name)
        self.page()
        self.client.get("/dashboard")                                     # no key: names nobody
        self.client.get("/dashboard/jobs/" + job_id + "/result", headers=basic("x", KEYS["agent"]))
        text = self.stdout.getvalue() + self.stderr.getvalue()
        for secret in (*KEYS.values(), WRONG, name, "секретное-имя", DOC_TEXT):
            self.assertNotIn(secret, text)
        https = [line for line in self.logs() if line["event"] == "http"]
        self.assertEqual([(line["method"], line["status"]) for line in https],
                         [("GET", 200), ("GET", 401), ("GET", 200)])
        self.assertEqual([line["path"] for line in https],
                         ["/dashboard", "/dashboard", f"/dashboard/jobs/{job_id}/result"])
        self.assertEqual([line.get("client") for line in https], ["proj", None, "agent"])
        self.assertNotIn("job", https[0])
        self.assertEqual(https[2]["job"], job_id)

    def test_a_key_sent_to_the_open_page_is_logged_by_name(self):
        self.settings.dashboard_open = True
        self.client.get("/dashboard")
        self.client.get("/dashboard", headers=basic("x", KEYS["agent"]))
        self.assertEqual([line.get("client") for line in self.logs() if line["event"] == "http"],
                         [None, "agent"])

    def test_a_crash_is_a_json_500_without_details(self):
        with mock.patch.object(self.jobs, "list", side_effect=OSError("диск: секретный путь")):
            response = self.client.get("/dashboard", headers=bearer(KEYS["proj"]))
        self.assert_error(response, 500, "internal")
        self.assertNotIn("секретный", response.text + self.stdout.getvalue())

    def test_a_broken_result_zip_is_a_500_not_a_lie(self):
        job_id = self.run_job("скан.doc")
        self.jobs.result_path(job_id).write_bytes(b"not a zip")
        self.assert_error(self.client.get(self.links(job_id)[1], headers=bearer(KEYS["proj"])), 500, "internal")
        self.assertEqual([line["event"] for line in self.logs() if line["event"] != "http"],
                         ["job_queued", "job_started", "job_done", "request_failed"])


if __name__ == "__main__":
    unittest.main()
