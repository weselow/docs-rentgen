"""HTTP API of the service: real Jobs and Worker on a temporary volume, a fake MinerU, no server, no network."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HAVE_SERVICE = all(importlib.util.find_spec(name) for name in
                   ("starlette", "uvicorn", "python_multipart", "httpx"))

if HAVE_SERVICE:  # an ImportError here is a failure, not a skip
    from starlette.testclient import TestClient

    from docs_rentgen.service import __main__ as entry
    from docs_rentgen.service import api
    from docs_rentgen.service.jobs import Engines, Jobs, Worker, WorkerSettings

KEYS = {"proj": "key-proj-0123456789", "agent": "key-agent-9876543210"}
BOUNDARY = "rentgen-test-boundary"
CLIENT_NAME = "секретное-имя-заказчика.doc"  # must never reach a log line


class FakeOCR:
    def run(self, pix):
        return []


def fake_parse(paths, out_dir, tier, gpu, timeout, on_line=None):
    """engines.mineru_parse stand-in: one minimal MinerU zip per input file."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    mj = {"metadata": {"producer": {"name": "mineru", "version": "4.3.0"}},
          "extensions": {"mineru": {"tier": tier}},
          "pages": [{"page_idx": 0, "blocks": [
              {"type": "text", "bbox": [0.1, 0.07, 0.5, 0.1],  # over pdf_body()'s text
               "content": [{"type": "text", "content": "Пункт 1"}]}]}]}
    zips = []
    for path in paths:
        zip_path = Path(out_dir) / f"{Path(path).stem}.zip"
        with zipfile.ZipFile(zip_path, "w") as z:
            z.writestr("middle_json.json", json.dumps(mj, ensure_ascii=False))
        zips.append(zip_path)
    return zips


def pdf_body():
    """A one-page PDF with a text layer, as bytes: a job the heavy lane takes."""
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Item 1")
    return doc.tobytes()


def file_part(name, data=None, field="file"):
    data = data or (pdf_body() if name.endswith(".pdf") else b"office body")
    head = f'Content-Disposition: form-data; name="{field}"; filename="{name}"\r\n\r\n'
    return head.encode("utf-8") + data


def field_part(name, value):
    return f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}'.encode("utf-8")


def multipart(*parts):
    body = b"".join(b"--" + BOUNDARY.encode() + b"\r\n" + part + b"\r\n" for part in parts)
    return body + b"--" + BOUNDARY.encode() + b"--\r\n"


def form_headers(key=KEYS["proj"]):
    headers = {"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


class FakeVL:
    def __init__(self, status="ok"):
        self.state, self.calls = status, 0

    def status(self):
        return self.state

    def ensure_model(self):
        self.calls += 1


def asgi(app, method, path, headers, chunks=(), disconnect=True):
    """One raw ASGI call: (messages the app sent, sizes of the body chunks it pulled).
    After the body the client is gone (disconnect) or stays and waits for the answer."""
    sent, pulled, queue = [], [], list(chunks)

    async def receive():
        if queue:
            chunk = queue.pop(0)
            pulled.append(len(chunk))
            return {"type": "http.request", "body": chunk, "more_body": bool(queue)}
        if not disconnect:
            await asyncio.sleep(3600)  # cancelled when the app is done
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "scheme": "http", "client": ("test", 1), "server": ("test", 80),
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]}
    asyncio.run(app(scope, receive, send))
    return sent, pulled


@unittest.skipUnless(HAVE_SERVICE, "group service is not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stdout = mock.patch("sys.stdout", new_callable=io.StringIO).start()  # JSON log lines
        self.stderr = mock.patch("sys.stderr", new_callable=io.StringIO).start()
        self.addCleanup(mock.patch.stopall)
        self.settings = api.Settings(keys=dict(KEYS), data=self.tmp / "data",
                                     max_file_mb=0.01, max_files=3, max_queue=3,
                                     version="abc123")  # 10 KiB a file
        self.jobs = Jobs(self.settings.data, result_hours=24, max_queue=self.settings.max_queue)
        self.addCleanup(self.jobs.close)
        self.vl, self.gpu = FakeVL(), api.GpuWatch()
        self.app = api.make_app(api.routes(self.settings, self.jobs,
                                           api.health_report(self.vl, self.gpu, self.settings, self.jobs)))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        engines = Engines(ocr=FakeOCR(), free_gpu=lambda gpus, min_free: 0, parse=fake_parse)
        self.worker = Worker(self.jobs, engines, WorkerSettings(poll_s=0.01))

    def post(self, *parts, key=KEYS["proj"], **extra):
        return self.client.post("/jobs", content=multipart(*parts),
                                headers={**form_headers(key), **extra})

    def submit(self, name="а.pdf", key=KEYS["proj"]):
        response = self.post(file_part(name), key=key)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["id"]

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertEqual(set(body), {"error", "message"})
        self.assertEqual(body["error"], code)
        self.assertRegex(body["message"], "[а-яА-Я]")  # a message in Russian
        return body

    def logs(self):
        return [json.loads(line) for line in self.stdout.getvalue().splitlines()
                if line.startswith("{")]

    def nothing_stored(self):
        self.assertEqual(self.jobs.list(), [])
        self.assertEqual(list((self.settings.data / "incoming").glob("*")), [])
        self.assertEqual(list((self.settings.data / "jobs").glob("*")), [])

    # --- the whole path ---------------------------------------------------------------

    def test_full_path_submit_state_result_delete(self):
        response = self.post(file_part("скан изысканий.pdf"), file_part("смета.pdf"),
                             field_part("tier", "standard"))
        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertRegex(body["id"], r"^[0-9a-f]{32}$")
        self.assertEqual((body["state"], body["position"]), ("queued", 1))
        self.assertEqual(set(body), {"id", "state", "position"})
        job_id = body["id"]
        queued = self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])).json()
        self.assertEqual((queued["state"], queued["tier"], queued["text_ocr"]),
                         ("queued", "standard", "paddle-vl"))
        self.assertTrue(self.worker.step())
        done = self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])).json()
        self.assertEqual(set(done), {"id", "state", "lane", "position", "created", "started", "finished",
                                     "tier", "text_ocr", "box", "files", "steps", "error", "message",
                                     "result_until", "progress"})  # no client, no attempts, no disk names
        self.assertIsNone(done["progress"])                  # only a running job has progress
        self.assertEqual((done["state"], done["error"], done["message"]), ("done", None, None))
        self.assertEqual([f["name"] for f in done["files"]], ["скан изысканий.pdf", "смета.pdf"])
        self.assertEqual(set(done["files"][0]), {"name", "pages", "blocks", "doubts"})
        result = self.client.get(f"/jobs/{job_id}/result", headers=bearer(KEYS["proj"]))
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(result.content)) as z:
            names = set(z.namelist())
        self.assertTrue({"скан изысканий/document.md", "смета/review.md"} <= names, names)
        deleted = self.client.delete(f"/jobs/{job_id}", headers=bearer(KEYS["proj"]))
        self.assertEqual((deleted.status_code, deleted.json()), (200, {"id": job_id, "state": "deleted"}))
        gone = self.client.get(f"/jobs/{job_id}/result", headers=bearer(KEYS["proj"]))
        self.assert_error(gone, 410, "gone")
        state = self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])).json()
        self.assertEqual(state["state"], "deleted")

    def test_result_is_sent_in_pieces(self):
        job_id = self.submit()
        self.worker.step()
        path = self.jobs.result_path(job_id)
        path.write_bytes(bytes(range(256)) * 1200)  # 300 KB, more than one piece
        sent, _ = asgi(self.app, "GET", f"/jobs/{job_id}/result", bearer(KEYS["proj"]),
                       disconnect=False)
        self.assertEqual(sent[0]["status"], 200)
        bodies = [m["body"] for m in sent if m["type"] == "http.response.body" and m["body"]]
        self.assertGreater(len(bodies), 1)
        self.assertEqual(sum(map(len, bodies)), path.stat().st_size)

    def test_result_deadline_blocks_zip_before_retention_runs(self):
        job_id = self.submit()
        self.assertTrue(self.worker.step())
        path = f"/jobs/{job_id}/result"
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        with mock.patch.object(api, "now", return_value=at, create=True):
            for until, expected in ((at + timedelta(seconds=1), 200),
                                    (at - timedelta(seconds=1), 410)):
                with self.subTest(result_until=until):
                    self.jobs._update(job_id, {"result_until": until.isoformat()}, "1 = 1")
                    response = self.client.get(path, headers=bearer(KEYS["proj"]))
                    if expected == 410:
                        self.assert_error(response, 410, "gone")
                        self.assertEqual(response.json()["message"], "Результат удалён")
                    else:
                        self.assertEqual(response.status_code, 200)
                    self.assertEqual(self.jobs.get(job_id)["state"], "done")

    def test_failed_job_shows_error_and_has_no_result(self):
        job_id = self.submit()
        self.worker.engines.parse = mock.Mock(side_effect=RuntimeError("MinerU exited with code 1"))
        self.worker.step()
        failed = self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])).json()
        self.assertEqual((failed["state"], failed["error"], failed["message"]),
                         ("failed", "parse_failed", "Не удалось разобрать документ"))
        self.assert_error(self.client.get(f"/jobs/{job_id}/result", headers=bearer(KEYS["proj"])),
                          409, "not_ready")

    def test_a_running_job_shows_its_progress(self):
        job_id = self.submit("а.doc")
        self.assertTrue(self.jobs.claim(job_id, {}))
        self.assertTrue(self.jobs.progress(job_id, {"stage": "merge", "file": 1, "files": 1,
                                                    "page": 2, "pages": 5}))
        shown = self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])).json()["progress"]
        self.assertEqual({k: v for k, v in shown.items() if k != "at"},
                         {"stage": "merge", "file": 1, "files": 1, "page": 2, "pages": 5})
        self.assertRegex(shown["at"], r"Z$")

    def test_result_and_delete_of_unfinished_jobs(self):
        queued, running = self.submit("а.doc"), self.submit("б.doc")
        self.assert_error(self.client.get(f"/jobs/{queued}/result", headers=bearer(KEYS["proj"])),
                          409, "not_ready")
        self.assertTrue(self.jobs.claim(running, {}))
        self.assert_error(self.client.get(f"/jobs/{running}/result", headers=bearer(KEYS["proj"])),
                          409, "not_ready")
        self.assert_error(self.client.delete(f"/jobs/{running}", headers=bearer(KEYS["proj"])),
                          409, "running")
        ok = self.client.delete(f"/jobs/{queued}", headers=bearer(KEYS["proj"]))  # queued: allowed
        self.assertEqual(ok.json(), {"id": queued, "state": "deleted"})

    # --- keys ---------------------------------------------------------------------------

    def test_no_key_and_wrong_key_are_refused_everywhere(self):
        job_id = self.submit()
        calls = [("POST", "/jobs"), ("GET", f"/jobs/{job_id}"),
                 ("GET", f"/jobs/{job_id}/result"), ("DELETE", f"/jobs/{job_id}")]
        for headers in ({}, bearer("wrong-key"), bearer(KEYS["proj"][:-1]), bearer(KEYS["proj"] + "x"),
                        {"Authorization": "Bearer"}, {"Authorization": KEYS["proj"]},
                        {"Authorization": "Token " + KEYS["proj"]}):
            for method, path in calls:
                response = self.client.request(method, path, headers=headers)
                body = self.assert_error(response, 401, "unauthorized")
                self.assertNotIn(KEYS["proj"], response.text + body["message"])
        self.assertEqual(self.jobs.get(job_id)["state"], "queued")  # nothing happened to the job
        self.assertEqual(len(self.jobs.list()), 1)

    def test_post_without_key_is_refused_before_the_body_is_read(self):
        body = multipart(file_part("а.doc"))
        sent, pulled = asgi(self.app, "POST", "/jobs", form_headers(key=None), [body])
        self.assertEqual(sent[0]["status"], 401)
        self.assertEqual(pulled, [])
        self.nothing_stored()

    def test_bearer_and_basic_find_the_client_by_key(self):
        keys = {"proj": "key-proj-0123456789", "agent": "key-agent-9876543210"}
        basic = lambda user, password: "Basic " + __import__("base64").b64encode(
            f"{user}:{password}".encode()).decode()
        self.assertEqual(api.authenticate(keys, "Bearer " + keys["agent"]), "agent")
        self.assertEqual(api.authenticate(keys, "bearer " + keys["proj"]), "proj")
        self.assertEqual(api.authenticate(keys, basic("any name", keys["proj"])), "proj")
        self.assertEqual(api.authenticate(keys, basic("", keys["agent"])), "agent")
        for header in (None, "", "Bearer ", "Basic ", "Basic !!!", basic("proj", "nope"),
                       basic("proj", ""), "Basic " + __import__("base64").b64encode(
                           keys["proj"].encode()).decode(),  # no colon: no password
                       "Bearer " + keys["proj"][:-1], "Bearer " + keys["proj"] + "x",
                       "Digest " + keys["proj"]):
            self.assertIsNone(api.authenticate(keys, header), header)
        self.assertIsNone(api.authenticate({}, "Bearer x"))

    def test_basic_works_on_the_api(self):
        basic = "Basic " + __import__("base64").b64encode(f"x:{KEYS['proj']}".encode()).decode()
        response = self.client.post("/jobs", content=multipart(file_part("а.doc")),
                                    headers={**form_headers(None), "Authorization": basic})
        self.assertEqual(response.status_code, 202)

    def test_keys_are_compared_in_constant_time_over_all_keys(self):
        real = api.hmac.compare_digest
        with mock.patch.object(api.hmac, "compare_digest", side_effect=real) as compare:
            self.assertEqual(api.authenticate(KEYS, "Bearer " + KEYS["proj"]), "proj")  # the first
            self.assertEqual(compare.call_count, len(KEYS))   # no early exit on the match
            compare.reset_mock()
            self.assertIsNone(api.authenticate(KEYS, "Bearer nope"))
            self.assertEqual(compare.call_count, len(KEYS))
            for call in compare.call_args_list:               # fixed-length digests, not raw keys
                self.assertTrue(all(isinstance(a, bytes) and len(a) == 32 for a in call.args))

    def test_parse_keys_reads_names_and_refuses_ambiguity(self):
        self.assertEqual(api.parse_keys("proj=aaaaaaaaaaaaaaaa, agent=b=cccccccccccccc ,"),
                         {"proj": "aaaaaaaaaaaaaaaa", "agent": "b=cccccccccccccc"})
        long1, long2 = "1" * 16, "2" * 16
        for text in (None, "", " , ", "noequals", "=key", "name=", f"a={long1},a={long2}",
                     f"a={long1},b={long1}", "a=short", f"a={long1},b={'s' * 15}"):
            with self.assertRaises(ValueError) as caught:
                api.parse_keys(text)
            self.assertNotIn("1" * 16, str(caught.exception))  # the text names the problem, no key

    def test_parse_keys_refuses_the_name_of_the_open_dashboard(self):
        key = "9" * 16
        with self.assertRaises(ValueError) as caught:
            api.parse_keys(f"proj={'1' * 16}, {api.OPEN_CLIENT} = {key}")
        self.assertIn(api.OPEN_CLIENT, str(caught.exception))  # says which name is taken
        self.assertNotIn(key, str(caught.exception))           # and never shows the key

    # --- other clients' jobs ------------------------------------------------------------

    def test_a_job_is_seen_only_by_its_own_client(self):
        job_id = self.submit(key=KEYS["proj"])
        self.worker.step()
        other = bearer(KEYS["agent"])
        for method, path in (("GET", f"/jobs/{job_id}"), ("GET", f"/jobs/{job_id}/result"),
                             ("DELETE", f"/jobs/{job_id}")):
            self.assert_error(self.client.request(method, path, headers=other), 404, "not_found")
        self.assertEqual(self.jobs.get(job_id)["state"], "done")   # the delete did nothing
        self.assertIsNotNone(self.jobs.result_path(job_id))
        self.assertEqual(self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])).status_code, 200)

    def test_unknown_and_odd_ids_are_not_found(self):
        for job_id in ("0" * 32, "..", "..%2F..%2Fetc", "x" * 5000, "%00"):
            for path in (f"/jobs/{job_id}", f"/jobs/{job_id}/result"):
                self.assert_error(self.client.get(path, headers=bearer(KEYS["proj"])), 404, "not_found")
            self.assert_error(self.client.delete(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])),
                              404, "not_found")

    def test_unknown_path_and_method_answer_in_json(self):
        self.assert_error(self.client.get("/nothing"), 404, "not_found")
        response = self.client.put("/jobs", headers=bearer(KEYS["proj"]))
        self.assert_error(response, 405, "bad_request")

    # --- limits of the input ------------------------------------------------------------

    def test_too_big_file_is_refused_and_leaves_nothing(self):
        response = self.post(file_part("а.doc", b"x" * 20000))   # the limit is 10 KiB
        self.assert_error(response, 413, "too_big")
        self.nothing_stored()
        self.assertEqual(self.post(file_part("а.doc", b"x" * 10000)).status_code, 202)

    def test_size_limit_stops_reading_the_body(self):
        body = multipart(file_part("а.doc", b"x" * 400000))
        chunks = [body[i:i + 20000] for i in range(0, len(body), 20000)]
        sent, pulled = asgi(self.app, "POST", "/jobs", form_headers(), chunks)
        self.assertEqual(sent[0]["status"], 413)
        self.assertLess(len(pulled), len(chunks))   # not read to the end
        self.assertLessEqual(len(pulled), 2)        # the piece that crossed the limit was the last
        self.nothing_stored()

    def test_declared_size_over_all_limits_is_refused_unread(self):
        headers = {**form_headers(), "Content-Length": str(10 ** 9)}
        sent, pulled = asgi(self.app, "POST", "/jobs", headers, [b"x" * 100])
        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(pulled, [])

    def test_chunked_body_over_all_limits_is_cut_off(self):
        chunks = [multipart(file_part("а.doc", b"x" * 100))[:-30]] + [b"y" * 20000] * 30
        sent, pulled = asgi(self.app, "POST", "/jobs", form_headers(), chunks)
        self.assertEqual(sent[0]["status"], 413)
        self.assertLess(len(pulled), len(chunks))
        self.nothing_stored()

    def test_too_many_files_is_refused(self):
        parts = [file_part(f"f{i}.doc") for i in range(4)]    # the limit is 3
        self.assert_error(self.post(*parts), 413, "too_big")
        self.nothing_stored()
        self.assertEqual(self.post(*parts[:3]).status_code, 202)

    def test_bad_names_and_extensions_are_refused_with_a_clear_message(self):
        bad = ["вирус.exe", "noext", "../x.pdf", "..\\x.pdf", "a/b.pdf", "a\\b.pdf", "..", ".",
               "a..b.pdf", "", "a\x01b.pdf", "a\x7fb.pdf", "x" * 300 + ".pdf", ".pdf.exe"]
        for name in bad:
            response = self.post(file_part(name))
            body = self.assert_error(response, 400, "bad_request")
            self.assertNotIn(name or "\0", body["message"]) if len(name) > 2 else None
        self.nothing_stored()
        for name in ("Скан.PDF", "a b.docx", "x.jpeg"):  # the extension case does not matter
            self.assertEqual(self.post(file_part(name)).status_code, 202, name)

    def test_name_does_not_become_a_path(self):
        job_id = self.submit("скан изысканий.doc")
        stored = [p.name for p in (self.settings.data / "jobs" / job_id / "in").iterdir()]
        self.assertEqual(stored, ["f0.doc"])
        files = self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"])).json()["files"]
        self.assertEqual(files[0]["name"], "скан изысканий.doc")

    def test_a_file_part_without_the_right_name_or_a_wrong_form_is_refused(self):
        self.assert_error(self.post(file_part("а.doc", field="files")), 400, "bad_request")
        self.assert_error(self.post(field_part("file", "text")), 400, "bad_request")
        self.assert_error(self.post(field_part("tier", "basic")), 400, "bad_request")  # no files
        self.assert_error(self.post(file_part("а.doc", b"x"), file_part("а.docx")),
                          400, "bad_request")                       # one folder name twice
        self.assert_error(self.post(file_part("а.doc"), file_part("А.xls")), 400, "bad_request")
        for headers in ({"Authorization": f"Bearer {KEYS['proj']}"},                      # no type
                        {"Authorization": f"Bearer {KEYS['proj']}", "Content-Type": "application/json"},
                        {"Authorization": f"Bearer {KEYS['proj']}",
                         "Content-Type": "multipart/form-data"}):                         # no boundary
            self.assert_error(self.client.post("/jobs", content=b"{}", headers=headers),
                              400, "bad_request")
        self.assert_error(self.client.post("/jobs", content=b"garbage", headers=form_headers()),
                          400, "bad_request")
        self.nothing_stored()

    def test_tier_and_text_ocr_are_checked(self):
        for fields in ([field_part("tier", "ultra")], [field_part("text_ocr", "gpt")],
                       [field_part("tier", "x" * 5000)]):
            self.assert_error(self.post(file_part("а.doc"), *fields), 400, "bad_request")
        self.nothing_stored()
        ok = self.post(file_part("а.doc"), field_part("tier", "basic"), field_part("text_ocr", "rapidocr"))
        job = self.client.get(f"/jobs/{ok.json()['id']}", headers=bearer(KEYS["proj"])).json()
        self.assertEqual((job["tier"], job["text_ocr"]), ("basic", "rapidocr"))

    def test_box_is_stored_shown_and_checked(self):
        ok = self.post(file_part("план.dxf"), field_part("box", "10 20,5 300 400"))
        self.assertEqual(ok.status_code, 202, ok.text)
        job = self.client.get(f"/jobs/{ok.json()['id']}", headers=bearer(KEYS["proj"])).json()
        self.assertEqual(job["box"], [10.0, 20.5, 300.0, 400.0])
        plain = self.client.get(f"/jobs/{self.submit()}", headers=bearer(KEYS["proj"])).json()
        self.assertIsNone(plain["box"])
        for bad in ("1 2 3", "5 0 1 9", "a b c d", "0 0 inf 1"):
            self.assert_error(self.post(file_part("план.dxf"), field_part("box", bad)), 400, "bad_request")

    def test_full_queue_is_refused_before_the_body_is_read(self):
        for i in range(3):
            self.submit(f"f{i}.doc")
        self.assert_error(self.post(file_part("а.doc")), 503, "queue_full")
        sent, pulled = asgi(self.app, "POST", "/jobs", form_headers(), [multipart(file_part("а.doc"))])
        self.assertEqual((sent[0]["status"], pulled), (503, []))
        self.assertEqual(len(self.jobs.list()), 3)
        self.assertEqual(list((self.settings.data / "incoming").glob("*")), [])

    def test_a_client_that_goes_away_leaves_nothing(self):
        body = multipart(file_part("а.doc", b"x" * 5000))
        asgi(self.app, "POST", "/jobs", form_headers(), [body[:3000]])  # then a disconnect
        self.nothing_stored()

    # --- logs and the id of a request -----------------------------------------------------

    def test_log_lines_have_no_keys_names_or_texts(self):
        response = self.post(file_part(CLIENT_NAME, "Пункт секретный".encode()))
        job_id = response.json()["id"]
        light = Worker(self.jobs, self.worker.engines, WorkerSettings(poll_s=0.01), light=True)
        self.assertTrue(light.step())  # the .doc job really runs: its logs are checked too
        self.client.get(f"/jobs/{job_id}", headers=bearer(KEYS["proj"]))
        self.client.get(f"/jobs/{job_id}", headers=bearer("leaked-wrong-key-0000"))
        self.client.get(f"/jobs/{job_id}/result", headers=bearer(KEYS["agent"]))
        self.client.delete(f"/jobs/{job_id}", headers=bearer(KEYS["proj"]))
        text = self.stdout.getvalue() + self.stderr.getvalue()
        for secret in (*KEYS.values(), "leaked-wrong-key-0000", CLIENT_NAME, "секретное-имя",
                       "Пункт секретный"):
            self.assertNotIn(secret, text)
        https = [line for line in self.logs() if line["event"] == "http"]
        self.assertEqual([(h["method"], h["status"]) for h in https],
                         [("POST", 202), ("GET", 200), ("GET", 401), ("GET", 404), ("DELETE", 200)])
        for line in https:
            self.assertGreaterEqual(line["duration_ms"], 0)
            self.assertRegex(line["request"], r"^[0-9a-f]{16}$")
        self.assertEqual(https[0]["client"], "proj")
        self.assertEqual(https[0]["job"], job_id)
        self.assertNotIn("client", https[2])                       # the wrong key names nobody
        self.assertEqual(https[3]["client"], "agent")

    def test_request_id_is_in_the_header_and_the_log(self):
        response = self.client.get("/health", headers={"X-Request-Id": "forged\r\nid"})
        line = [x for x in self.logs() if x["event"] == "http"][-1]
        self.assertEqual(response.headers["x-request-id"], line["request"])
        self.assertNotIn("forged", line["request"])

    def test_a_crash_is_a_json_500_without_details(self):
        with mock.patch.object(self.jobs, "get", side_effect=OSError("диск: секретный путь")):
            response = self.client.get("/jobs/" + "0" * 32, headers=bearer(KEYS["proj"]))
        self.assert_error(response, 500, "internal")
        self.assertNotIn("секретный", response.text + self.stdout.getvalue())
        self.assertEqual([x["status"] for x in self.logs() if x["event"] == "http"], [500])

    # --- /health --------------------------------------------------------------------------

    def test_health_needs_no_key_and_shows_model_and_gpu(self):
        self.assertEqual(self.client.get("/health").json(),
                         {"status": "ok", "vl": "ok", "gpu": "unknown",
                          "version": "abc123", "busy": False,
                          "lanes": {"heavy": False, "light": False}})
        self.vl.state = "loading"
        self.assertEqual(self.client.get("/health").json()["vl"], "loading")
        self.vl.status = mock.Mock(side_effect=OSError)
        self.assertEqual(self.client.get("/health").json()["vl"], "unreachable")

    def test_health_shows_dwg2dxf_version_only_when_known(self):
        self.assertNotIn("dwg2dxf", self.client.get("/health").json())
        self.settings.dwg2dxf = "dwg2dxf 0.14"
        self.assertEqual(self.client.get("/health").json()["dwg2dxf"], "dwg2dxf 0.14")

    def test_health_busy_only_while_a_job_is_running(self):
        job_id = self.submit()
        self.assertIs(self.client.get("/health").json()["busy"], False)
        self.assertTrue(self.jobs.claim(job_id, {}))
        self.assertIs(self.client.get("/health").json()["busy"], True)

    def test_health_lanes_show_which_lane_works_and_busy_means_any(self):
        plan = self.submit("план.dxf")
        self.assertTrue(self.jobs.claim(plan, {}))
        health = self.client.get("/health").json()
        self.assertEqual(health["lanes"], {"heavy": False, "light": True})
        self.assertIs(health["busy"], True)                  # a deploy waits for a light job too

    def test_submit_answers_the_place_in_the_jobs_own_lane(self):
        self.submit("скан.pdf")
        response = self.post(file_part("план.dxf"))
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()["position"], 1)     # the scan ahead is in the other lane
        state = self.client.get(f"/jobs/{response.json()['id']}", headers=bearer(KEYS["proj"])).json()
        self.assertEqual((state["lane"], state["position"]), ("light", 1))

    def test_health_keeps_answering_when_busy_check_fails(self):
        with mock.patch.object(self.jobs, "lanes", side_effect=OSError("disk unavailable")):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["busy"], None)
        self.assertEqual(response.json()["lanes"], None)
        self.assertEqual(response.json()["version"], "abc123")

    def test_health_shows_a_gpu_check_that_keeps_failing(self):
        def broken(gpus, min_free):
            raise RuntimeError("nvidia-smi unavailable: OSError")

        self.worker.engines.free_gpu = self.gpu.wrap(broken)
        self.submit()
        self.assertFalse(self.worker.step())                     # the job waits
        self.assertEqual(self.client.get("/health").json()["gpu"], "check_failed")
        self.assertEqual(self.client.get("/health").status_code, 200)  # the service itself is up
        self.worker.engines.free_gpu = self.gpu.wrap(lambda gpus, min_free: None)  # all cards busy
        self.worker.step()
        self.assertEqual(self.client.get("/health").json()["gpu"], "ok")  # a busy card is no failure

    def test_gpu_watch_passes_the_result_and_the_error_through(self):
        watch = api.GpuWatch()
        self.assertEqual(watch.wrap(lambda a, b: a + b)(1, 2), 3)
        with self.assertRaises(RuntimeError):
            watch.wrap(mock.Mock(side_effect=RuntimeError("x")))(1, 2)
        self.assertEqual(watch.status, "check_failed")


@unittest.skipUnless(HAVE_SERVICE, "group service is not installed")
class EntryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        mock.patch("sys.stdout", new_callable=io.StringIO).start()
        self.stderr = mock.patch("sys.stderr", new_callable=io.StringIO).start()
        self.addCleanup(mock.patch.stopall)
        self.env = {"RENTGEN_KEYS": "proj=abcabcabcabcabcabc,agent=defdefdefdefdefdef",
                    "RENTGEN_DATA": str(self.tmp / "data")}

    def test_settings_defaults_follow_the_plan(self):
        s = entry.read_settings(self.env)
        self.assertEqual(s.keys, {"proj": "abcabcabcabcabcabc", "agent": "defdefdefdefdefdef"})
        self.assertEqual((s.max_file_mb, s.max_files, s.max_queue), (200, 20, 50))
        self.assertEqual((s.job_timeout, s.gpu_wait, s.min_free_mib), (3600, 21600, 8000))
        self.assertEqual((s.result_hours, s.history_days, s.mcp_max_mb), (24, 30, 20))
        self.assertEqual((s.ollama_url, s.vl_keep_alive), ("http://ollama:11434", "60s"))
        self.assertEqual(s.vl_model, "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF")
        self.assertIsNone(s.gpus)
        self.assertFalse(s.dashboard_open)
        self.assertEqual(s.data, self.tmp / "data")
        self.assertEqual(s.max_file_bytes, 200 * 1024 * 1024)
        self.assertEqual(s.version, "dev")

    def test_settings_read_what_is_set(self):
        env = {**self.env, "RENTGEN_GPUS": "0, 2", "RENTGEN_DASHBOARD_OPEN": "1",
               "RENTGEN_MAX_FILE_MB": "0.5", "RENTGEN_MAX_FILES": "3", "RENTGEN_MAX_QUEUE": "7",
               "RENTGEN_OLLAMA_URL": "http://host.docker.internal:11434"}
        env["RENTGEN_VERSION"] = "deadbeef"
        s = entry.read_settings(env)
        self.assertEqual((s.gpus, s.dashboard_open, s.max_file_mb, s.max_files, s.max_queue),
                         ({0, 2}, True, 0.5, 3, 7))
        self.assertEqual(entry.read_settings({**self.env, "RENTGEN_GPUS": "all"}).gpus, None)
        self.assertEqual(s.version, "deadbeef")

    def test_the_service_does_not_start_without_good_settings(self):
        for env in ({**self.env, "RENTGEN_KEYS": ""}, {"RENTGEN_DATA": "x"},
                    {**self.env, "RENTGEN_KEYS": "bad"}, {**self.env, "RENTGEN_MAX_FILES": "many"},
                    {**self.env, "RENTGEN_MAX_FILES": "0"}, {**self.env, "RENTGEN_GPUS": "a,b"},
                    {**self.env, "RENTGEN_JOB_TIMEOUT": "-5"}):
            with self.assertRaises(ValueError):
                entry.read_settings(env)
        with mock.patch("uvicorn.run") as run:
            self.assertEqual(entry.main([], {"RENTGEN_DATA": str(self.tmp / "d")}), 2)
        run.assert_not_called()
        self.assertIn("RENTGEN_KEYS", self.stderr.getvalue())

    def test_model_loading_is_repeated_until_it_works(self):
        vl = mock.Mock()
        vl.ensure_model.side_effect = [RuntimeError("Ollama model check failed: timeout")] * 6 + [None]
        waits, stop = [], mock.Mock()
        stop.is_set.return_value = False
        stop.wait.side_effect = lambda s: waits.append(s) or False
        entry.keep_model(vl, stop)
        self.assertEqual(vl.ensure_model.call_count, 7)
        self.assertEqual(waits, [30, 60, 120, 240, 300, 300])   # a pause, longer, at most 5 minutes

    def test_model_loading_stops_with_the_service(self):
        vl = mock.Mock()
        vl.ensure_model.side_effect = RuntimeError("down")
        stop = threading.Event()
        stop.set()
        entry.keep_model(vl, stop)
        vl.ensure_model.assert_not_called()
        stop2 = mock.Mock()
        stop2.is_set.return_value = False
        stop2.wait.return_value = True                           # asked to stop during the pause
        entry.keep_model(vl, stop2)
        self.assertEqual(vl.ensure_model.call_count, 1)

    def test_main_assembles_the_service_and_runs_it(self):
        vl = FakeVL()
        seen = {}

        def run(app, **kw):
            seen["kw"] = kw
            seen["health"] = TestClient(app).get("/health").json()
            seen["no_key"] = TestClient(app).post("/jobs").status_code
            self.assertTrue(all(t.is_alive() for t in seen["workers"]))

        started = threading.Event()
        vl.ensure_model = lambda: started.set()
        real_start = entry.Service.start

        def start(service):
            real_start(service)
            seen["workers"] = [w._thread for w in service.workers]
            seen["lanes"] = sorted(w.lane for w in service.workers)

        with mock.patch.object(entry, "OllamaVL", return_value=vl) as vl_class, \
                mock.patch("uvicorn.run", side_effect=run), \
                mock.patch.object(entry.retention, "start") as retention_start, \
                mock.patch.object(entry.Service, "start", start):
            self.assertEqual(entry.main([], self.env), 0)
        self.assertEqual(vl_class.call_args.args[:2], ("http://ollama:11434",
                                                       "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF"))
        self.assertTrue(started.wait(5))                         # the model is loaded in the background
        self.assertEqual(seen["health"], {"status": "ok", "vl": "ok", "gpu": "unknown",
                                          "version": "dev", "busy": False,
                                          "lanes": {"heavy": False, "light": False}})
        self.assertEqual(seen["no_key"], 401)
        self.assertEqual(seen["lanes"], ["heavy", "light"])     # drawings do not wait for scans
        self.assertIs(seen["kw"].get("access_log"), False)       # our own log lines only
        self.assertNotIn("workers", seen["kw"])                  # one process: no lock on the volume
        settings, jobs = retention_start.call_args.args
        self.assertEqual(settings.keys["proj"], "abcabcabcabcabcabc")
        self.assertIsInstance(jobs, Jobs)

    def test_build_gives_each_worker_its_own_ocr(self):
        with mock.patch.object(entry, "OllamaVL", return_value=FakeVL()):
            service = entry.build(entry.read_settings(self.env))
        self.addCleanup(service.jobs.close)
        heavy, light = (w.engines for w in sorted(service.workers, key=lambda w: w.lane))
        self.assertIsNot(heavy.ocr, light.ocr)                   # RapidOCR is not shared between threads
        self.assertIs(heavy.vl, light.vl)                        # Ollama: plain HTTP calls, shared
        self.assertIs(heavy.free_gpu, light.free_gpu)

    def test_stop_halts_both_workers_within_one_limit(self):
        jobs = Jobs(self.tmp / "data", result_hours=24, max_queue=5)
        self.addCleanup(jobs.close)
        engines = Engines(ocr=FakeOCR(), vl=None, free_gpu=lambda gpus, min_free_mib: 0,
                          parse=fake_parse)
        workers = [Worker(jobs, engines, WorkerSettings(poll_s=0.01)),
                   Worker(jobs, engines, WorkerSettings(poll_s=0.01), light=True)]

        def step(worker):  # a job under way in each lane, ending only once both are told to stop
            for other in workers:
                other._stop.wait(10)
            return False

        mock.patch.object(Worker, "step", step).start()
        service = entry.Service(None, jobs, workers, None, None, threading.Event())
        for worker in workers:
            worker.start()
        started = time.monotonic()
        service.stop()
        self.assertLess(time.monotonic() - started, entry.STOP_WAIT / 2)  # one limit, not one per worker
        self.assertFalse(any(w._thread.is_alive() for w in workers))

    def test_main_clears_uploads_left_by_a_crash(self):
        incoming = self.tmp / "data" / "incoming"
        incoming.mkdir(parents=True)
        (incoming / "tmpold").write_bytes(b"x")
        with mock.patch.object(entry, "OllamaVL", return_value=FakeVL()), \
                mock.patch("uvicorn.run"), mock.patch.object(entry.retention, "start"):
            entry.main([], self.env)
        self.assertEqual(list(incoming.iterdir()), [])


class PackagingTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parent.parent

    @unittest.skipUnless(sys.version_info >= (3, 11), "tomllib")
    def test_the_command_keeps_four_dependencies_and_the_service_has_a_group(self):
        import tomllib
        project = tomllib.loads((self.ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual(len(project["dependencies"]), 4)
        service = " ".join(project["optional-dependencies"]["service"])
        for name in ("starlette", "uvicorn", "python-multipart", "mcp"):
            self.assertIn(name, service)
        for line in project["optional-dependencies"]["service"]:
            self.assertIn("==", line)                            # pinned, like the rest

    def test_the_command_does_not_import_the_service_group(self):
        code = ("import sys, docs_rentgen.core, docs_rentgen.service.jobs, docs_rentgen.service.engines;"
                "bad = [m for m in ('starlette', 'uvicorn', 'python_multipart', 'mcp', 'httpx') "
                "if m in sys.modules]; sys.exit(bad and ','.join(bad) or 0)")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr + str(done.stdout))


if __name__ == "__main__":
    unittest.main()
