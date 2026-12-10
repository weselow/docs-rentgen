"""MCP server of the service: real Jobs on a temporary volume, no worker, no network.
Links are fetched through a fake connection and a fake resolver; tools are called over JSON-RPC."""
from __future__ import annotations

import base64
import http.server
import importlib.util
import io
import ipaddress
import json
import logging
import shutil
import socket
import tempfile
import threading
import time
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HAVE_SERVICE = all(importlib.util.find_spec(name) for name in
                   ("starlette", "uvicorn", "python_multipart", "httpx", "mcp"))

if HAVE_SERVICE:  # an ImportError here is a failure, not a skip
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.testclient import TestClient

    from docs_rentgen.service import api, mcp
    from docs_rentgen.service.jobs import Jobs

    REAL_CONNECTION = mcp.make_connection  # the tests below put a fake in its place

KEYS = {"proj": "key-proj-0123456789", "agent": "key-agent-9876543210"}
ACCEPT = "application/json, text/event-stream"
PUBLIC = "93.184.216.34"
MAX_MB = 0.01  # 10485 bytes for a link and for a file in the request
PDF = b"%PDF-1.4 small"


def document_md(pages):
    head = "# скан.pdf\n\nИсточник: скан, страниц %d.\n\n" % pages
    return head + "".join(f"<!-- стр. {n} -->\nТекст страницы {n}\n\n" for n in range(1, pages + 1))


def review_md(rows):
    head = ("# Проверить по PDF: скан.pdf\n\nВсё, в чём разбор не уверен.\n\n"
            "| Вид | Строк | Что это |\n|---|---|---|\n| table | 3 | числа |\n\n"
            "| Стр. | Рамка | Вид | Что прочитано | Причина |\n|---|---|---|---|---|\n")
    return head + "".join(f"| {page} | 0.10, 0.20, 0.30, 0.40 | table | A | причина {page}-{i} |\n"
                          for i, page in enumerate(rows))


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b"", chunk=1000):
        self.status, self.headers, self.body, self.chunk = status, headers or {}, body, chunk
        self.pos = 0
        self.read_bytes = 0

    def getheader(self, name, default=None):
        return {k.lower(): v for k, v in self.headers.items()}.get(name.lower(), default)

    def read(self, n=-1):
        n = self.chunk if n is None or n < 0 else min(n, self.chunk)
        piece = self.body[self.pos:self.pos + n]
        self.pos += len(piece)
        self.read_bytes += len(piece)
        return piece

    def close(self):
        pass


class FakeWeb:
    """Stands in for the resolver and the connection: what names resolve to, what each (host, path) answers."""

    def __init__(self):
        self.dns = {}          # host -> [ips]
        self.pages = {}        # (host, path) -> FakeResponse or an exception
        self.connections = []  # (scheme, host, ip, port) of every connection made
        self.requests = []     # (host, path, headers)

    def resolve(self, host, port):
        try:
            return [str(ipaddress.ip_address(host))]  # an address literal resolves to itself
        except ValueError:
            pass
        if host not in self.dns:
            raise OSError("no such host")
        return self.dns[host]

    def make_connection(self, scheme, host, ip, port, deadline):
        web = self
        web.connections.append((scheme, host, ip, port))

        class Conn:
            def request(self, method, path, headers=None):
                web.requests.append((host, path, dict(headers or {})))
                self.answer = web.pages[(host, path)]
                if isinstance(self.answer, Exception):
                    raise self.answer

            def getresponse(self):
                return self.answer

            def close(self):
                pass

        return Conn()


class SlowServer:
    """A local HTTP server that answers one piece at a time: the headers or the body, by drops."""

    def __init__(self, mode):
        self.stop = threading.Event()
        stop = self.stop

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    if mode == "headers":
                        self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                        for _ in range(90):  # under the 100 headers the client takes
                            if stop.wait(0.2):
                                return
                            self.wfile.write(b"X-Slow: 1\r\n")
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", "5000")
                        self.end_headers()
                        for _ in range(5000):
                            if stop.wait(0.2):
                                return
                            self.wfile.write(b"x")
                except OSError:
                    pass  # the client went away: that is the point

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()


@unittest.skipUnless(HAVE_SERVICE, "group service is not installed")
class McpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stdout = mock.patch("sys.stdout", new_callable=io.StringIO).start()  # JSON log lines
        self.addCleanup(mock.patch.stopall)
        logging.disable(logging.INFO)  # httpx writes a line per request of the test client
        self.addCleanup(logging.disable, logging.NOTSET)
        self.settings = api.Settings(keys=dict(KEYS), data=self.tmp / "data", mcp_max_mb=MAX_MB)
        self.jobs = Jobs(self.settings.data)
        self.addCleanup(self.jobs.close)
        self.app = api.make_app(mcp.routes(self.settings, self.jobs))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.client.__enter__()  # the lifespan: the session manager of /mcp runs inside it
        self.addCleanup(self.client.__exit__, None, None, None)
        self.web = FakeWeb()
        self.web.dns.update({"files.example": [PUBLIC], "localhost": ["127.0.0.1", "::1"],
                             "2130706433": ["127.0.0.1"]})
        mock.patch.object(mcp, "resolve", self.web.resolve).start()
        mock.patch.object(mcp, "make_connection", self.web.make_connection).start()
        self.ids = iter(range(1, 1000))

    # --- helpers ---------------------------------------------------------------------------

    def rpc(self, method, params=None, key=KEYS["proj"], body=None):
        headers = {"Accept": ACCEPT, "Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        message = {"jsonrpc": "2.0", "id": next(self.ids), "method": method, "params": params or {}}
        return self.client.post("/mcp", content=body or json.dumps(message), headers=headers)

    def call(self, tool, key=KEYS["proj"], **arguments):
        """(is_error, data): the dict a tool returned, or the text of its error."""
        response = self.rpc("tools/call", {"name": tool, "arguments": arguments}, key=key)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()["result"]
        if result.get("isError"):
            return True, result["content"][0]["text"]
        if result.get("structuredContent") is not None:
            return False, result["structuredContent"]
        return False, json.loads(result["content"][0]["text"])

    def ok(self, tool, **arguments):
        error, data = self.call(tool, **arguments)
        self.assertFalse(error, data)
        return data

    def refused(self, tool, **arguments):
        error, data = self.call(tool, **arguments)
        self.assertTrue(error, data)
        return data

    def submit_file(self, key=KEYS["proj"], name="скан.pdf", data=PDF):
        error, result = self.call("submit_document", key=key, filename=name,
                                  content_base64=base64.b64encode(data).decode())
        self.assertFalse(error, result)
        return result["id"]

    def make_done(self, job_id, files):
        """The job as the worker leaves it: files = {name: (document.md, review.md)}."""
        self.assertTrue(self.jobs.claim(job_id, {}))
        with zipfile.ZipFile(self.jobs.dir(job_id) / "result.zip", "w") as z:
            for name, (document, review) in files.items():
                stem = Path(name).stem
                z.writestr(f"{stem}/document.md", document)
                z.writestr(f"{stem}/review.md", review)
                z.writestr(f"{stem}/report.json", "{}")
        self.assertTrue(self.jobs.finish(job_id, [{"name": n, "path": f"f{i}{Path(n).suffix.lower()}",
                                                   "pages": 12, "blocks": 1, "doubts": 1}
                                                  for i, n in enumerate(files)], {"run_s": 1}))

    def serve(self, host, path, body=PDF, **kwargs):
        self.web.pages[(host, path)] = FakeResponse(body=body, **kwargs)

    # --- key ---------------------------------------------------------------------------------

    def test_no_key_and_a_wrong_key_are_refused(self):
        self.assertEqual(self.rpc("tools/list", key=None).status_code, 401)
        self.assertEqual(self.rpc("tools/list", key="key-wrong-0123456789").status_code, 401)
        answer = self.rpc("tools/call", {"name": "job_status", "arguments": {"id": "x"}}, key=None)
        self.assertEqual(answer.json()["error"], "unauthorized")

    def test_one_session_manager_serves_every_request(self):
        runs, real = [], StreamableHTTPSessionManager.run

        def counted(manager):
            runs.append(manager)
            return real(manager)
        with mock.patch.object(StreamableHTTPSessionManager, "run", counted):
            app = api.make_app(mcp.routes(self.settings, self.jobs))
            with TestClient(app) as client:
                self.client = client
                for _ in range(3):
                    self.assertEqual(self.rpc("tools/list").status_code, 200)
        self.assertEqual(len(runs), 1)  # started once by the lifespan, not once per request

    def test_the_key_is_checked_by_the_function_of_the_api(self):
        with mock.patch.object(api, "authenticate", wraps=api.authenticate) as check:  # same function as API
            self.assertEqual(self.rpc("tools/list").status_code, 200)
        check.assert_called_once()
        self.assertEqual(check.call_args.args[0], self.settings.keys)

    def test_basic_auth_with_the_key_as_the_password_also_works(self):
        token = base64.b64encode(b"any:" + KEYS["proj"].encode()).decode()
        headers = {"Accept": ACCEPT, "Content-Type": "application/json",
                   "Authorization": "Basic " + token}
        message = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        self.assertEqual(self.client.post("/mcp", json=message, headers=headers).status_code, 200)

    # --- tools -------------------------------------------------------------------------------

    def test_four_tools_each_described_for_an_agent(self):
        tools = {t["name"]: t for t in self.rpc("tools/list").json()["result"]["tools"]}
        self.assertEqual(set(tools), {"submit_document", "job_status", "read_document", "read_review"})
        for tool in tools.values():
            self.assertGreater(len(tool["description"]), 80, tool["name"])
        self.assertIn("POST /jobs", tools["submit_document"]["description"])  # big files go there
        self.assertIn("10", tools["read_document"]["description"])             # the page window
        for name, props in ((n, t["inputSchema"]["properties"]) for n, t in tools.items()):
            for prop in props.values():
                self.assertTrue(prop.get("description"), name)                # every argument explained

    def test_submit_by_a_file_in_the_request(self):
        job_id = self.ok("submit_document", filename="скан.pdf",
                         content_base64=base64.b64encode(PDF).decode(), tier="basic")
        self.assertEqual(job_id["state"], "queued")
        job = self.jobs.get(job_id["id"])
        self.assertEqual((job["client"], job["tier"], job["files"][0]["name"]),
                         ("proj", "basic", "скан.pdf"))
        self.assertEqual((self.jobs.dir(job["id"]) / "in" / "f0.pdf").read_bytes(), PDF)

    def test_submit_box_is_checked_and_stored(self):
        data = base64.b64encode(PDF).decode()
        job = self.ok("submit_document", filename="план.dxf", content_base64=data, box="10 20,5 300 400")
        self.assertEqual(self.jobs.get(job["id"])["box"], [10.0, 20.5, 300.0, 400.0])
        self.assertEqual(self.ok("job_status", id=job["id"])["box"], [10.0, 20.5, 300.0, 400.0])
        for bad in ("5 0 1 9", "1 2 3", "0 0 nan 1"):
            self.assertIn("box", self.refused("submit_document", filename="план.dxf", content_base64=data, box=bad))
        blank = self.ok("submit_document", filename="план.dxf", content_base64=data, box="  ")
        self.assertIsNone(self.jobs.get(blank["id"])["box"])

    def test_submit_by_a_link_connects_to_the_checked_address(self):
        self.serve("files.example", "/dir/%D1%81%D0%BC%D0%B5%D1%82%D0%B0.pdf?x=1", PDF)
        job = self.ok("submit_document", url="https://files.example/dir/%D1%81%D0%BC%D0%B5%D1%82%D0%B0.pdf?x=1")
        self.assertEqual(self.jobs.get(job["id"])["files"][0]["name"], "смета.pdf")
        self.assertEqual(self.web.connections, [("https", "files.example", PUBLIC, 443)])  # the address, not the name
        self.assertNotIn("authorization", {k.lower() for k in self.web.requests[0][2]})    # nothing of ours goes out

    def test_the_name_of_a_link_without_extension_comes_from_filename(self):
        self.serve("files.example", "/download?id=7", PDF)
        self.refused("submit_document", url="https://files.example/download?id=7")
        job = self.ok("submit_document", url="https://files.example/download?id=7", filename="акт.pdf")
        self.assertEqual(self.jobs.get(job["id"])["files"][0]["name"], "акт.pdf")

    def test_submit_needs_exactly_one_of_link_or_file(self):
        self.refused("submit_document")
        self.refused("submit_document", filename="a.pdf")
        self.refused("submit_document", url="https://files.example/a.pdf",
                     content_base64=base64.b64encode(PDF).decode(), filename="a.pdf")
        self.refused("submit_document", content_base64=base64.b64encode(PDF).decode())  # no name
        self.refused("submit_document", content_base64="!!! not base64", filename="a.pdf")
        self.refused("submit_document", content_base64="", filename="a.pdf")
        self.assertEqual(self.jobs.list(), [])

    def test_a_bad_name_tier_or_extension_is_refused(self):
        data = base64.b64encode(PDF).decode()
        self.refused("submit_document", content_base64=data, filename="../a.pdf")
        self.refused("submit_document", content_base64=data, filename="a.exe")
        self.refused("submit_document", content_base64=data, filename="a.pdf", tier="ultra")
        self.assertEqual(self.jobs.list(), [])

    def test_a_full_queue_is_a_clear_answer(self):
        self.settings.max_queue = self.jobs.max_queue = 1
        self.submit_file()
        self.assertIn("очеред", self.refused("submit_document", filename="b.pdf",
                      content_base64=base64.b64encode(PDF).decode()).lower())

    def test_status_is_what_the_api_shows(self):
        job_id = self.submit_file()
        status = self.ok("job_status", id=job_id)
        self.assertEqual({k: status[k] for k in ("id", "state", "position", "tier")},
                         {"id": job_id, "state": "queued", "position": 1, "tier": "advanced"})
        self.assertEqual(set(status), set(api.VIEW))
        self.assertEqual(status["lane"], "heavy")            # a PDF waits for the GPU
        self.assertNotIn("client", status)
        self.assertIsNone(status["progress"])                # queued: no progress yet
        self.assertTrue(self.jobs.claim(job_id, {}))
        self.assertTrue(self.jobs.progress(job_id, {"stage": "blocks", "blocks_done": 4, "blocks": 9}))
        progress = self.ok("job_status", id=job_id)["progress"]
        self.assertEqual((progress["stage"], progress["blocks_done"], progress["blocks"]), ("blocks", 4, 9))

    def test_job_status_explains_progress_to_an_agent(self):
        tools = {t["name"]: t for t in self.rpc("tools/list").json()["result"]["tools"]}
        text = tools["job_status"]["description"]
        for word in ("progress", "stage", "at"):
            self.assertIn(word, text)

    def test_another_clients_job_is_not_found(self):
        job_id = self.submit_file()
        for tool in ("job_status", "read_document", "read_review"):
            self.assertIn("нет", self.call(tool, key=KEYS["agent"], id=job_id)[1], tool)
        self.assertIn("нет", self.refused("job_status", id="0" * 32))
        self.assertIn("нет", self.refused("job_status", id="../x"))

    # --- reading by pages ------------------------------------------------------------------

    def test_document_by_pages_ten_at_most(self):
        job_id = self.submit_file()
        self.make_done(job_id, {"скан.pdf": (document_md(25), review_md([2]))})
        first = self.ok("read_document", id=job_id)                      # default: from page 1, ten pages
        self.assertEqual((first["from_page"], first["to_page"], first["total_pages"]), (1, 10, 25))
        self.assertIn("Источник: скан", first["text"])                    # the head comes with page 1
        self.assertIn("Текст страницы 1\n", first["text"])
        self.assertIn("Текст страницы 10\n", first["text"])
        self.assertNotIn("Текст страницы 11\n", first["text"])
        second = self.ok("read_document", id=job_id, from_page=11, to_page=13)
        self.assertEqual((second["from_page"], second["to_page"]), (11, 13))
        self.assertIn("Текст страницы 12\n", second["text"])
        self.assertNotIn("Текст страницы 10\n", second["text"])
        self.assertNotIn("Источник", second["text"])
        last = self.ok("read_document", id=job_id, from_page=24, to_page=30)   # past the end: cut
        self.assertEqual(last["to_page"], 25)
        self.assertIn("Текст страницы 25\n", last["text"])

    def test_a_window_over_ten_pages_or_a_bad_window_is_refused(self):
        job_id = self.submit_file()
        self.make_done(job_id, {"скан.pdf": (document_md(25), review_md([2]))})
        self.assertIn("10", self.refused("read_document", id=job_id, from_page=1, to_page=11))
        self.refused("read_document", id=job_id, from_page=0)
        self.refused("read_document", id=job_id, from_page=5, to_page=4)
        self.assertIn("25", self.refused("read_document", id=job_id, from_page=26))

    def test_review_by_pages(self):
        job_id = self.submit_file()
        self.make_done(job_id, {"скан.pdf": (document_md(25), review_md([2, 2, 11, 12]))})
        first = self.ok("read_review", id=job_id, from_page=1, to_page=10)
        self.assertEqual(first["doubts"], 2)
        self.assertIn("причина 2-0", first["text"])
        self.assertNotIn("причина 11", first["text"])
        self.assertIn("| Стр. |", first["text"])                          # the table header stays
        later = self.ok("read_review", id=job_id, from_page=11)
        self.assertEqual((later["doubts"], later["to_page"]), (2, 20))
        self.assertIn("причина 12-3", later["text"])
        none = self.ok("read_review", id=job_id, from_page=21, to_page=30)
        self.assertEqual(none["doubts"], 0)

    def test_several_files_need_the_file_name(self):
        job_id = self.jobs_with_two_files()
        self.assertIn("скан.pdf", self.refused("read_document", id=job_id))   # names the choices
        one = self.ok("read_document", id=job_id, file="смета.xlsx", to_page=1)
        self.assertIn("смета", one["text"])
        self.assertEqual(one["file"], "смета.xlsx")
        self.assertIn("нет файла", self.refused("read_document", id=job_id, file="другой.pdf"))
        self.assertIn("нет файла", self.refused("read_review", id=job_id, file="../x"))

    def jobs_with_two_files(self):
        data = base64.b64encode(PDF).decode()
        self.jobs.max_queue = 5
        job_id = self.jobs.submit("proj", [("скан.pdf", PDF), ("смета.xlsx", b"PK")])
        self.make_done(job_id, {"скан.pdf": (document_md(3), review_md([1])),
                                "смета.xlsx": ("# смета.xlsx\n\n<!-- лист 1 -->\nсмета\n", review_md([1]))})
        return job_id

    def test_reading_a_job_that_is_not_done(self):
        job_id = self.submit_file()
        self.assertIn("не готов", self.refused("read_document", id=job_id))
        self.jobs.fail(job_id, "parse_failed", "Не удалось разобрать документ", {})
        self.assertIn("ошибк", self.refused("read_review", id=job_id))
        gone = self.submit_file()
        self.assertEqual(self.jobs.delete(gone), "deleted")
        self.assertIn("удал", self.refused("read_document", id=gone))

    def test_deadline_blocks_document_and_review_before_retention_runs(self):
        job_id = self.done_with(document_md(1))
        at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        with mock.patch.object(mcp, "now", return_value=at, create=True):
            for until, expired in ((at + timedelta(seconds=1), False),
                                   (at - timedelta(seconds=1), True)):
                self.jobs._update(job_id, {"result_until": until.isoformat()}, "1 = 1")
                for tool in ("read_document", "read_review"):
                    with self.subTest(result_until=until, tool=tool):
                        if expired:
                            self.assertIn("Результат удалён", self.refused(tool, id=job_id))
                        else:
                            self.assertEqual(self.ok(tool, id=job_id)["id"], job_id)
                        self.assertEqual(self.jobs.get(job_id)["state"], "done")

    # --- links: where the server must not go -----------------------------------------------

    def test_links_to_inner_addresses_and_schemes_are_refused_before_any_connection(self):
        self.web.dns.update({"inner.example": ["10.1.2.3"], "mixed.example": [PUBLIC, "192.168.0.7"],
                             "v6.example": ["::1"], "mapped.example": ["::ffff:10.0.0.1"],
                             "meta.example": ["169.254.169.254"]})
        for url in ("http://localhost/a.pdf", "http://127.0.0.1/a.pdf", "http://10.0.0.5/a.pdf",
                    "http://169.254.169.254/latest/a.pdf", "http://172.16.0.1/a.pdf",
                    "http://192.168.1.1/a.pdf", "http://0.0.0.0/a.pdf", "http://[::1]/a.pdf",
                    "http://[::ffff:127.0.0.1]/a.pdf", "http://[fe80::1]/a.pdf",
                    "http://[fc00::1]/a.pdf", "http://100.64.0.1/a.pdf", "http://2130706433/a.pdf",
                    "http://inner.example/a.pdf", "http://mixed.example/a.pdf",
                    "http://v6.example/a.pdf", "http://mapped.example/a.pdf",
                    "http://meta.example/a.pdf", "file:///etc/passwd.pdf", "ftp://files.example/a.pdf",
                    "gopher://files.example/a.pdf", "https:///a.pdf", "http://user:pw@files.example/a.pdf",
                    "javascript:alert(1)", "not a url", ""):
            with self.subTest(url=url):
                self.refused("submit_document", url=url)
        self.assertEqual((self.web.connections, self.jobs.list()), ([], []))

    def test_a_redirect_to_an_inner_address_is_refused(self):
        self.web.dns["inner.example"] = ["10.0.0.9"]
        for target in ("http://127.0.0.1/a.pdf", "http://inner.example/a.pdf", "file:///etc/hosts",
                       "http://[::1]/a.pdf"):
            with self.subTest(target=target):
                self.web.pages[("files.example", "/a.pdf")] = FakeResponse(302, {"Location": target})
                self.refused("submit_document", url="https://files.example/a.pdf")
        self.assertEqual({c[2] for c in self.web.connections}, {PUBLIC})   # only the public host was dialled
        self.assertEqual(self.jobs.list(), [])

    def test_redirects_are_followed_up_to_five(self):
        for n in range(6):
            self.web.pages[("files.example", f"/r{n}")] = FakeResponse(301, {"Location": f"/r{n + 1}"})
        self.serve("files.example", "/r6", PDF)
        self.refused("submit_document", url="https://files.example/r0", filename="a.pdf")  # 6 redirects
        self.web.connections.clear()
        job = self.ok("submit_document", url="https://files.example/r1", filename="a.pdf")  # 5 redirects
        self.assertEqual(len(self.web.connections), 6)
        self.assertEqual(self.jobs.get(job["id"])["files"][0]["name"], "a.pdf")

    def test_a_redirect_to_another_public_host_is_checked_and_dialled_by_address(self):
        self.web.dns["cdn.example"] = ["8.8.8.8"]
        self.web.pages[("files.example", "/a.pdf")] = FakeResponse(
            302, {"Location": "http://cdn.example:80/x/b.pdf"})
        self.serve("cdn.example", "/x/b.pdf", PDF)
        job = self.ok("submit_document", url="https://files.example/a.pdf")
        self.assertEqual(self.jobs.get(job["id"])["files"][0]["name"], "b.pdf")
        self.assertEqual(self.web.connections, [("https", "files.example", PUBLIC, 443),
                                                ("http", "cdn.example", "8.8.8.8", 80)])

    def test_a_link_that_answers_with_an_error_is_refused(self):
        self.web.pages[("files.example", "/a.pdf")] = FakeResponse(404)
        self.refused("submit_document", url="https://files.example/a.pdf")
        self.web.pages[("files.example", "/b.pdf")] = OSError("connection reset")
        self.refused("submit_document", url="https://files.example/b.pdf")
        self.refused("submit_document", url="https://nowhere.example/c.pdf")   # does not resolve
        self.assertEqual(self.jobs.list(), [])

    # --- links and requests: the size and the time --------------------------------------------

    def test_a_link_to_a_file_over_the_limit_is_refused_before_it_is_read(self):
        big = FakeResponse(headers={"Content-Length": str(int(MAX_MB * 1024 * 1024) + 1)},
                           body=b"x" * 50000)
        self.web.pages[("files.example", "/a.pdf")] = big
        self.refused("submit_document", url="https://files.example/a.pdf")
        self.assertEqual(big.read_bytes, 0)                     # the announced size was enough

    def test_a_link_without_a_size_stops_being_read_at_the_limit(self):
        limit = int(MAX_MB * 1024 * 1024)
        big = FakeResponse(body=b"x" * 500000, chunk=1000)
        self.web.pages[("files.example", "/a.pdf")] = big
        self.assertIn("МБ", self.refused("submit_document", url="https://files.example/a.pdf"))
        self.assertLessEqual(big.read_bytes, limit + 1000)       # a chunk over the limit, not the whole
        self.assertEqual(self.jobs.list(), [])

    def test_a_lying_content_length_does_not_pass_the_limit(self):
        big = FakeResponse(headers={"Content-Length": "10"}, body=b"x" * 500000, chunk=1000)
        self.web.pages[("files.example", "/a.pdf")] = big
        self.refused("submit_document", url="https://files.example/a.pdf")
        self.assertLessEqual(big.read_bytes, int(MAX_MB * 1024 * 1024) + 1000)

    def test_a_slow_link_is_cut_by_the_time_limit(self):
        self.serve("files.example", "/a.pdf", PDF)
        with mock.patch.object(mcp, "FETCH_TIMEOUT", 0):
            self.assertIn("врем", self.refused("submit_document", url="https://files.example/a.pdf"))
        self.web.pages[("files.example", "/b.pdf")] = socket.timeout("timed out")
        self.assertIn("врем", self.refused("submit_document", url="https://files.example/b.pdf"))

    def slow_link(self, mode):
        """The answer of a real local server that drips: how long the call takes, what it says."""
        server = SlowServer(mode)
        self.addCleanup(server.close)
        self.web.dns["slow.example"] = ["127.0.0.1"]
        for name, value in (("make_connection", REAL_CONNECTION), ("is_public", lambda ip: True),
                            ("ALLOWED_PORTS", (server.port,)), ("FETCH_TIMEOUT", 1)):
            mock.patch.object(mcp, name, value).start()
        began = time.monotonic()
        message = self.refused("submit_document", url=f"http://slow.example:{server.port}/a.pdf")
        self.assertLess(time.monotonic() - began, 2.5, message)  # the limit of 1 s, and a margin
        self.assertIn("врем", message)
        self.assertEqual(self.jobs.list(), [])

    def test_headers_dripping_slowly_are_cut_by_the_time_limit(self):
        self.slow_link("headers")

    def test_a_body_dripping_slowly_is_cut_by_the_time_limit(self):
        self.slow_link("body")

    def test_a_name_lookup_that_hangs_is_cut_by_the_time_limit(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def hang(host, port):
            release.wait(10)
            return [PUBLIC]

        mock.patch.object(mcp, "resolve", hang).start()
        mock.patch.object(mcp, "FETCH_TIMEOUT", 1).start()
        began = time.monotonic()
        self.assertIn("врем", self.refused("submit_document", url="https://files.example/a.pdf"))
        self.assertLess(time.monotonic() - began, 2.5)
        self.assertEqual(self.web.connections, [])

    def test_only_ports_80_and_443_are_allowed_in_a_link_and_in_a_redirect(self):
        with mock.patch.object(mcp, "resolve", side_effect=AssertionError("resolved")):  # refused first
            for url in ("http://files.example:8080/a.pdf", "https://files.example:11434/a.pdf",
                        "http://files.example:22/a.pdf", "http://files.example:0/a.pdf",
                        "http://93.184.216.34:6379/a.pdf"):
                with self.subTest(url=url):
                    self.assertIn("порт", self.refused("submit_document", url=url))
        self.web.pages[("files.example", "/a.pdf")] = FakeResponse(302, {"Location": "http://files.example:8080/b.pdf"})
        self.assertIn("порт", self.refused("submit_document", url="https://files.example/a.pdf"))
        self.assertEqual(self.web.connections, [("https", "files.example", PUBLIC, 443)])  # the redirect was not followed
        self.serve("files.example", "/c.pdf", PDF)
        self.ok("submit_document", url="http://files.example:80/c.pdf")
        self.ok("submit_document", url="https://files.example:443/c.pdf")
        self.assertEqual(self.web.connections[1:], [("http", "files.example", PUBLIC, 80),
                                                     ("https", "files.example", PUBLIC, 443)])

    def test_a_full_queue_is_known_before_a_link_is_downloaded(self):
        self.settings.max_queue = self.jobs.max_queue = 1
        self.submit_file()
        self.serve("files.example", "/a.pdf", PDF)
        self.assertIn("очеред", self.refused("submit_document", url="https://files.example/a.pdf").lower())
        self.assertEqual(self.web.connections, [])      # as the API: nothing is fetched for a full queue

    def test_the_description_of_submit_names_the_real_tool_and_the_configured_limit(self):
        tools = {t["name"]: t for t in self.rpc("tools/list").json()["result"]["tools"]}
        text = tools["submit_document"]["description"]
        self.assertIn("read_review", text)
        self.assertNotIn("и review", text)
        self.assertIn(f"{MAX_MB:g} МБ", text)           # from the settings, not a number written in
        self.assertNotIn("20 МБ", text)

    def root_logger_as(self, level, handlers):
        root = logging.getLogger()
        before = root.level, root.handlers[:]
        self.addCleanup(lambda: (root.handlers.__setitem__(slice(None), before[1]), root.setLevel(before[0])))
        root.handlers[:] = handlers
        root.setLevel(level)
        logging.disable(logging.NOTSET)  # setUp turned INFO off for the test client
        return root

    def read_a_missing_file_and_look_at_stderr(self, stderr):
        job_id = self.submit_file()
        self.make_done(job_id, {"скан.pdf": (document_md(2), review_md([1]))})
        self.assertIn("нет файла", self.refused("read_document", id=job_id, file="секрет-имя.pdf"))
        self.assertNotIn("секрет-имя", stderr.getvalue() + self.stdout.getvalue())

    def test_building_the_app_does_not_turn_the_root_logger_to_info(self):
        root = self.root_logger_as(logging.WARNING, [])   # the SDK sets logging up when nobody has
        stderr = mock.patch("sys.stderr", new_callable=io.StringIO).start()
        api.make_app(mcp.routes(self.settings, self.jobs))
        self.assertEqual(root.level, logging.WARNING)
        self.assertFalse(root.isEnabledFor(logging.INFO))
        self.read_a_missing_file_and_look_at_stderr(stderr)

    def test_names_of_files_stay_off_stderr_when_the_process_logs_at_info(self):
        stderr = mock.patch("sys.stderr", new_callable=io.StringIO).start()
        root = self.root_logger_as(logging.INFO, [logging.StreamHandler(stderr)])  # as another part of the process
        api.make_app(mcp.routes(self.settings, self.jobs))
        self.assertEqual(root.level, logging.INFO)          # not touched
        self.read_a_missing_file_and_look_at_stderr(stderr)

    # --- reading: the size of an answer ----------------------------------------------------

    def done_with(self, document, review=None):
        job_id = self.submit_file()
        self.make_done(job_id, {"скан.pdf": (document, review or review_md([1]))})
        return job_id

    def test_a_long_answer_gives_fewer_pages_and_says_where_to_go_on(self):
        text = "# скан.pdf\n\n" + "".join(f"<!-- стр. {n} -->\n" + "я" * 30000 + "\n\n" for n in range(1, 9))
        job_id = self.done_with(text)
        first = self.ok("read_document", id=job_id)
        self.assertEqual((first["from_page"], first["to_page"], first["next_page"]), (1, 3, 4))
        self.assertLessEqual(len(first["text"]), mcp.ANSWER_MAX)
        self.assertIn("from_page=4", first["note"])
        second = self.ok("read_document", id=job_id, from_page=4)
        self.assertEqual((second["to_page"], second["next_page"]), (6, 7))
        last = self.ok("read_document", id=job_id, from_page=7)
        self.assertEqual((last["to_page"], last["next_page"]), (8, None))
        self.assertNotIn("note", last)                      # nothing was cut: nothing to say

    def test_one_page_longer_than_the_limit_is_cut_and_the_answer_says_so(self):
        text = "# скан.pdf\n\n<!-- стр. 1 -->\n" + "я" * 150000 + "\n\n<!-- стр. 2 -->\nконец\n"
        job_id = self.done_with(text)
        first = self.ok("read_document", id=job_id)
        self.assertEqual((first["to_page"], first["next_page"]), (1, 2))
        self.assertLessEqual(len(first["text"]), mcp.ANSWER_MAX)
        self.assertIn("начальная часть", first["note"])
        self.assertIn("/result", first["note"])             # where the whole of it is
        self.assertIn("конец", self.ok("read_document", id=job_id, from_page=2)["text"])

    def test_a_text_without_page_marks_is_not_cut_silently(self):
        job_id = self.done_with("# скан.pdf\n\n" + "я" * 150000)
        cut = self.ok("read_document", id=job_id)
        self.assertLessEqual(len(cut["text"]), mcp.ANSWER_MAX)
        self.assertIn("/result", cut["note"])
        self.assertIsNone(cut["next_page"])
        short = self.ok("read_document", id=self.done_with("# скан.pdf\n\nкороткий текст"))
        self.assertIn("короткий текст", short["text"])
        self.assertNotIn("note", short)

    def test_a_long_review_gives_fewer_pages_and_says_where_to_go_on(self):
        job_id = self.done_with(document_md(5), review_md([1] * 1000 + [2] * 1000 + [3] * 5))
        first = self.ok("read_review", id=job_id)
        self.assertEqual((first["to_page"], first["next_page"], first["doubts"]), (1, 2, 1000))
        self.assertLessEqual(len(first["text"]), mcp.ANSWER_MAX)
        self.assertIn("from_page=2", first["note"])
        rest = self.ok("read_review", id=job_id, from_page=2)
        self.assertEqual((rest["doubts"], rest["next_page"]), (1005, None))

    def test_a_file_in_the_request_over_the_limit_is_refused_before_it_is_decoded(self):
        with mock.patch.object(mcp.base64, "b64decode", side_effect=AssertionError("decoded")):
            data = "A" * int(MAX_MB * 1024 * 1024 * 4 / 3 + 200)       # a bit over: past the tool check only
            self.assertIn("МБ", self.refused("submit_document", filename="a.pdf", content_base64=data))
        self.assertEqual(self.jobs.list(), [])

    def test_a_huge_request_is_refused_by_the_body_limit_unread(self):
        def body():
            for _ in range(200):                 # 10 MB of body against a limit of ~14 KB
                yield b"A" * 50000
        headers = {"Accept": ACCEPT, "Content-Type": "application/json",
                   "Authorization": "Bearer " + KEYS["proj"]}
        answer = self.client.post("/mcp", content=body(), headers=headers)
        self.assertEqual(answer.status_code, 413)
        self.assertEqual(self.jobs.list(), [])

    def test_a_file_just_under_the_limit_passes(self):
        data = b"%PDF" + b"x" * (int(MAX_MB * 1024 * 1024) - 4)
        self.assertEqual(self.ok("submit_document", filename="a.pdf",
                                 content_base64=base64.b64encode(data).decode())["state"], "queued")

    def test_the_log_has_no_link_key_or_name(self):
        self.serve("files.example", "/%D1%81%D0%B5%D0%BA%D1%80%D0%B5%D1%82/token-777.pdf", PDF)
        self.ok("submit_document", url="https://files.example/%D1%81%D0%B5%D0%BA%D1%80%D0%B5%D1%82/token-777.pdf")
        self.refused("submit_document", url="http://10.0.0.1/token-888.pdf")
        text = self.stdout.getvalue()
        self.assertIn("mcp_call", text)
        for secret in ("token-777", "token-888", KEYS["proj"], "секрет", "files.example"):
            self.assertNotIn(secret, text)


@unittest.skipUnless(HAVE_SERVICE, "group service is not installed")
class AddressRuleTests(unittest.TestCase):
    def test_public_addresses(self):
        for ip in ("93.184.216.34", "8.8.8.8", "2606:2800:220:1:248:1893:25c8:1946", "::ffff:8.8.8.8"):
            self.assertTrue(mcp.is_public(ip), ip)

    def test_not_public_addresses(self):
        for ip in ("127.0.0.1", "10.0.0.1", "172.16.5.5", "192.168.0.1", "169.254.1.1", "0.0.0.0",
                   "100.64.0.1", "224.0.0.1", "240.0.0.1", "255.255.255.255", "192.0.0.1", "198.18.0.1",
                   "::", "::1", "fe80::1", "fec0::1", "feff::1", "fe80::1%eth0", "fc00::1", "fd12::1", "ff02::1",
                   "::ffff:127.0.0.1", "::ffff:10.0.0.1", "64:ff9b::7f00:1", "64:ff9b::a00:1",
                   "2002:7f00:1::", "2002:a00:1::", "2001::1", "not an address", ""):
            self.assertFalse(mcp.is_public(ip), ip)


@unittest.skipUnless(HAVE_SERVICE, "group service is not installed")
class PinnedConnectionTests(unittest.TestCase):
    def test_the_connection_goes_to_the_given_address_with_the_host_name_in_the_header(self):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.headers["Host"])
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        deadline = mcp.Deadline(5)
        self.addCleanup(deadline.done)
        conn = mcp.make_connection("http", "name.invalid", "127.0.0.1", server.server_port, deadline)
        conn.request("GET", "/", headers={})
        response = conn.getresponse()
        self.assertEqual((response.status, response.read()), (200, b"ok"))
        conn.close()
        self.assertEqual(seen, [f"name.invalid:{server.server_port}"])   # the name was never resolved


if __name__ == "__main__":
    unittest.main()
