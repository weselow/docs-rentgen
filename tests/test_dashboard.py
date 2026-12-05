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
TAGS = {"html", "head", "meta", "title", "style", "body", "h1", "h2", "p", "table", "thead", "tbody",
        "tr", "th", "td", "br", "a"}
ATTRS = {"lang", "charset", "class", "href"}  # no src, no style: nothing to load, nothing to run


class FakeOCR:
    """RapidOCR stand-in: office files are never rendered, so it is never asked."""

    def run(self, pix):
        return []


def fake_parse(paths, out_dir, tier, gpu, timeout):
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
        self.worker = Worker(self.jobs, engines, WorkerSettings(poll_s=0.01))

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
        return f"/dashboard/jobs/{job_id}/result", f"/dashboard/jobs/{job_id}/review"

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
        for heading in ("<h2>В очереди: 2</h2>", "<h2>В работе: 1</h2>", "<h2>Завершённые: 3</h2>",
                        "В очереди: 2 · В работе: 1 · Готово: 1 · Ошибка: 1 · Удалено: 1"):
            self.assertIn(heading, text)
        for job_id in (done, failed, gone, running, queued, second):  # every job of every state
            self.assertIn(job_id, text)
        self.assertIn('<td class="n">2</td>', text)                        # pages of the whole job
        self.assertIn("скан.doc: 1 страница, 1 блок, 0 сомнений", text)    # per file
        self.assertIn("0 из 2 · 0 %", text)                                # doubts / blocks
        labels = {"wait_s": "ожидание", "mineru_s": "MinerU", "blocks_s": "блоки", "merge_s": "сборка",
                  "run_s": "всего"}                                        # the steps, in seconds
        self.assertIn(" · ".join(f"{labels[k]} {v}" for k, v in ready["steps"].items()), text)
        self.assertIn("ожидание 4", text)
        self.assertLess(text.index("место 1"), text.index("место 2"))      # the queue in order
        self.assertIn(f"начато {self.jobs.get(running)['started']}", text)
        self.assertIn(f"Готово, {ready['finished']}", text)
        self.assertIn(f"до {ready['result_until']}", text)                 # links live until then
        self.assertIn("Ошибка: Не удалось разобрать документ", text)
        self.assertIn(f"parse_failed, {broken['finished']}", text)
        self.assertIn(f"Удалено, {self.jobs.get(gone)['deleted']}", text)
        self.assertIn("бывший готовым.doc: 1 страница, 1 блок, 0 сомнений", text)  # the record stays
        for path in self.links(done):
            self.assertIn(f'href="{path}"', text)                           # ready: both links
        for job_id in (failed, gone, running, queued):
            self.assertNotIn(f"/dashboard/jobs/{job_id}/", text)           # nothing to download

    def test_empty_list_says_so_three_times(self):
        text = self.page()
        self.assertEqual(text.count("Заданий нет."), 3)
        self.assertIn("В очереди: 0 · В работе: 0 · Готово: 0 · Ошибка: 0 · Удалено: 0", text)
        self.assertNotIn("<table", text)

    def test_hundreds_of_jobs_are_listed_finished_newest_first(self):
        self.jobs.max_queue = 10 ** 6
        first, second, third = [self.run_job(f"{n}.doc") for n in ("раз", "два", "три")]
        ids = [self.submit(f"файл {i}.doc") for i in range(300)]
        began, text = time.monotonic(), self.page()
        self.assertLess(time.monotonic() - began, 5)                       # a page, not a wait
        for job_id in ids:                                                # queued: the cell only
            self.assertEqual(text.count(job_id), 1, job_id)
        for job_id in (first, second, third):                             # done: the cell and two links
            self.assertEqual(text.count(job_id), 3, job_id)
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
        self.assertEqual({state for state, _ in dashboard.STATE_WORDS}, states)  # the summary line
        self.assertEqual({s for _, group, _ in dashboard.GROUPS for s in group}, states)  # tables
        self.assertEqual(len(dashboard.GROUPS), 3)

    def test_time_is_utc_and_the_page_does_not_refresh_itself(self):
        self.assertRegex(self.page(), r"Время — UTC\. Страница собрана в \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
        self.assertNotIn("http-equiv", self.page())

    def test_russian_numbers_and_shares(self):
        one, few, many = "страница", "страницы", "страниц"
        self.assertEqual([dashboard.plural(n, one, few, many) for n in (0, 1, 2, 5, 11, 21, 22, 25)],
                         ["0 страниц", "1 страница", "2 страницы", "5 страниц", "11 страниц",
                          "21 страница", "22 страницы", "25 страниц"])

        def job(blocks, doubts):
            return {"files": [{"blocks": b, "doubts": d} for b, d in zip(blocks, doubts)]}

        self.assertEqual(dashboard.share(job([340], [7])), "7 из 340 · 2,1 %")
        self.assertEqual(dashboard.share(job([100, 100], [3, 2])), "5 из 200 · 2,5 %")
        self.assertEqual(dashboard.share(job([12], [0])), "0 из 12 · 0 %")
        self.assertEqual(dashboard.share(job([3], [4])), "4 из 3 · 133,3 %")  # counts as they are
        for blocks in ([], [0], [None]):
            self.assertIsNone(dashboard.share(job(blocks, [0])))            # nothing counted yet

    # --- what came from a client stays text ----------------------------------------------------

    def test_file_names_clients_and_errors_are_shown_as_text(self):
        self.submit(*HOSTILE_NAMES, client=HOSTILE_CLIENT)
        broken = self.submit("с ошибкой.doc")
        self.assertTrue(self.jobs.claim(broken, {"wait_s": 1}))
        self.assertTrue(self.jobs.fail(broken, "parse_failed", HOSTILE_MESSAGE, {"wait_s": 1, "run_s": 2}))
        response = self.client.get("/dashboard", headers=bearer(KEYS["proj"]))
        found = Shape(response.text)
        self.assertLessEqual(set(found.tags), TAGS)                       # nothing smuggled in
        self.assertEqual({name for name, _ in found.attrs}, ATTRS - {"href"})  # no link: no done job
        text = "".join(found.text)
        for hostile in (*HOSTILE_NAMES, HOSTILE_CLIENT, HOSTILE_MESSAGE):  # a reader sees it whole
            self.assertIn(hostile, text)
        for markup in ("<script", "<img", "<b>"):                           # signs, not tags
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
        self.assertTrue(all("'unsafe-inline'" not in rule for name, rule in rules.items()
                            if name != "style-src"), rules)               # styles only, no script
        found = Shape(response.text)
        self.assertLessEqual(set(found.tags), TAGS)                      # no script, img, link, iframe
        self.assertEqual({name for name, _ in found.attrs}, ATTRS)
        self.assertEqual(len(found.links), 2)                             # only our own two
        for link in found.links:
            self.assertRegex(link, r"^/dashboard/jobs/[0-9a-f]{32}/(result|review)$")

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
        for path in (f"/dashboard/jobs/{'0' * 32}/result", f"/dashboard/jobs/{job_id}/review"):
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
        self.assertIn(f"Удалено, {self.jobs.get(job_id)['deleted']}", text)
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
        self.assertNotIn("document.md", text)                             # and no way to it from here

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
