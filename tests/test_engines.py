"""Local GPU and Ollama engine contracts without external services."""
from __future__ import annotations

import base64
import http.client
import io
import json
import subprocess
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from docs_rentgen.service import engines, jobs


class EngineTests(unittest.TestCase):
    def test_free_gpu_selects_largest_and_filters(self):
        rows = "0, 2000, 12000\n1, 1000, 24000\n2, 3000, 16000\n"
        with mock.patch.object(engines.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, rows, "")) as run:
            self.assertEqual(engines.free_gpu(), 1)
            self.assertEqual(engines.free_gpu({0, 2}), 2)
            self.assertEqual(run.call_args.args[0], ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"])

    def test_free_gpu_waits_when_busy(self):
        rows = "0, 9000, 12000\n1, 19000, 24000\n"
        with mock.patch.object(engines.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, rows, "")):
            self.assertIsNone(engines.free_gpu())

    def test_free_gpu_reports_bad_command_and_output(self):
        cases = [subprocess.CompletedProcess([], 1, "", "driver failed"),
                 subprocess.CompletedProcess([], 0, "not a gpu", ""),
                 subprocess.CompletedProcess([], 0, "", "")]
        for result in cases:
            with self.subTest(result=result), mock.patch.object(engines.subprocess, "run", return_value=result):
                with self.assertRaises(RuntimeError):
                    engines.free_gpu()
        for error in (FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 1)):
            with self.subTest(error=error), mock.patch.object(engines.subprocess, "run", side_effect=error):
                with self.assertRaises(RuntimeError):
                    engines.free_gpu()

    def test_free_gpu_nonzero_code_includes_stderr_tail(self):
        stderr = "x" * 250 + "driver unavailable"
        result = subprocess.CompletedProcess([], 2, "", stderr)
        with mock.patch.object(engines.subprocess, "run", return_value=result):
            with self.assertRaises(RuntimeError) as raised:
                engines.free_gpu()
        self.assertIn("driver unavailable", str(raised.exception))
        self.assertNotIn("x" * 250, str(raised.exception))

    def test_mineru_flags_env_and_zip_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = [root / "f1.pdf", root / "f0.pdf"]

            def finished(args, **kwargs):
                self.assertEqual(args, ["mineru-kit", "parse", *map(str, sources), "-o", str(root / "out"), "--tier", "fast", "-f", "zip", "--disable-image-analysis"])
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2")
                self.assertEqual(kwargs["env"]["MINERU_TELEMETRY_DISABLED"], "1")
                self.assertNotIn("HF_HUB_OFFLINE", kwargs["env"])
                self.assertTrue(kwargs["start_new_session"])
                for source in reversed(sources):
                    z = root / "out" / source.stem / f"{source.stem}.zip"
                    z.parent.mkdir(parents=True)
                    z.touch()
                process = mock.Mock()
                process.communicate.return_value = ("done", "")
                process.returncode = 0
                return process

            models = root / "models"
            models.mkdir()
            with mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(models)}, clear=True), mock.patch.object(engines.subprocess, "Popen", side_effect=finished):
                self.assertEqual(engines.mineru_parse(sources, root / "out", "fast", 2, 10),
                                 [root / "out" / s.stem / f"{s.stem}.zip" for s in sources])
            self.assertTrue((models / ".ready-fast").is_file())

    def test_mineru_office_only_batch_runs_at_flash(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.docx"
            zip_path = root / "out" / "input" / "input.zip"
            zip_path.parent.mkdir(parents=True)
            zip_path.touch()
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("", "")
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root)}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process) as popen):
                engines.mineru_parse([source], root / "out", "advanced", 0, 10)
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--tier") + 1], "flash")
            self.assertTrue((root / ".ready-flash").is_file())   # marker follows the real tier
            self.assertFalse((root / ".ready-advanced").exists())

    def test_mineru_without_a_gpu_hides_every_card(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.docx"
            zip_path = root / "out" / "input" / "input.zip"
            zip_path.parent.mkdir(parents=True)
            zip_path.touch()
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("", "")
            with (mock.patch.dict(engines.os.environ, {}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process) as popen):
                engines.mineru_parse([source], root / "out", "advanced", None, 10)
            self.assertEqual(popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")  # not "None"

    def test_mineru_ready_tier_sets_offline_only_for_matching_tier(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".ready-fast").touch()
            source = root / "input.pdf"
            zip_path = root / "out" / "input" / "input.zip"
            zip_path.parent.mkdir(parents=True)
            zip_path.touch()
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("", "")
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root)}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process) as popen):
                engines.mineru_parse([source], root / "out", "fast", 0, 10)
                self.assertEqual(popen.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
                engines.mineru_parse([source], root / "out", "accurate", 0, 10)
                self.assertNotIn("HF_HUB_OFFLINE", popen.call_args.kwargs["env"])
            self.assertTrue((root / ".ready-accurate").is_file())

    def test_mineru_explicit_offline_value_takes_precedence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".ready-fast").touch()
            source = root / "input.pdf"
            zip_path = root / "out" / "input" / "input.zip"
            zip_path.parent.mkdir(parents=True)
            zip_path.touch()
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("", "")
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root), "HF_HUB_OFFLINE": "0"}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process) as popen):
                engines.mineru_parse([source], root / "out", "fast", 0, 10)
            self.assertEqual(popen.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "0")

    def test_mineru_failure_does_not_create_ready_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.pdf"
            process = mock.Mock(returncode=7)
            process.communicate.return_value = ("", "failed")
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root)}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process)):
                with self.assertRaises(RuntimeError):
                    engines.mineru_parse([source], root / "out", "fast", 0, 10)
                process.returncode = 0
                with self.assertRaisesRegex(RuntimeError, "zip"):
                    engines.mineru_parse([source], root / "out", "fast", 0, 10)
            self.assertFalse((root / ".ready-fast").exists())

    def test_mineru_marker_write_failure_warns_without_failing_parse(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.pdf"
            zip_path = root / "out" / "input" / "input.zip"
            zip_path.parent.mkdir(parents=True)
            zip_path.touch()
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("", "")
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root)}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process),
                  mock.patch.object(engines.Path, "touch", side_effect=OSError("read only")),
                  mock.patch("sys.stderr", new_callable=io.StringIO) as stderr):
                self.assertEqual(engines.mineru_parse([source], root / "out", "fast", 0, 10),
                                 [zip_path])
            self.assertIn("WARNING:", stderr.getvalue())
            self.assertFalse((root / ".ready-fast").exists())

    def test_mineru_without_home_keeps_environment_and_creates_no_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.pdf"
            zip_path = root / "out" / "input" / "input.zip"
            zip_path.parent.mkdir(parents=True)
            zip_path.touch()
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("", "")
            with (mock.patch.dict(engines.os.environ, {}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process) as popen):
                engines.mineru_parse([source], root / "out", "fast", 0, 10)
            self.assertNotIn("HF_HUB_OFFLINE", popen.call_args.kwargs["env"])
            self.assertFalse((root / ".ready-fast").exists())

    def test_mineru_failures_and_missing_zip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            process = mock.Mock(returncode=7)
            process.communicate.return_value = ("first\nlast", "failure")
            with mock.patch.object(engines.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "last"):
                    engines.mineru_parse([root / "f0.pdf"], root / "out", "fast", 0, 10)
            process.returncode = 0
            with mock.patch.object(engines.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "zip"):
                    engines.mineru_parse([root / "f0.pdf"], root / "out", "fast", 0, 10)

    def test_mineru_timeout_kills_process_group(self):
        with tempfile.TemporaryDirectory() as folder:
            process = mock.Mock(pid=123)
            process.communicate.side_effect = [subprocess.TimeoutExpired("mineru", 1), ("", "")]
            with (mock.patch.object(engines.subprocess, "Popen", return_value=process),
                  mock.patch.object(engines.os, "killpg", create=True) as killpg,
                  mock.patch.object(engines.signal, "SIGKILL", 9, create=True)):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    engines.mineru_parse([Path(folder) / "f0.pdf"], Path(folder) / "out", "fast", 0, 1)
            killpg.assert_called_once_with(123, 9)
            self.assertEqual(process.communicate.call_count, 2)

    def test_mineru_timeout_reports_race_with_process_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            process = mock.Mock(pid=123)
            process.communicate.side_effect = [subprocess.TimeoutExpired("mineru", 1), ("", "")]
            with (mock.patch.object(engines.subprocess, "Popen", return_value=process),
                  mock.patch.object(engines.os, "killpg", side_effect=ProcessLookupError, create=True),
                  mock.patch.object(engines.signal, "SIGKILL", 9, create=True)):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    engines.mineru_parse([Path(folder) / "f0.pdf"], Path(folder) / "out", "fast", 0, 1)

    def test_mineru_timeout_does_not_wait_forever_after_kill(self):
        with tempfile.TemporaryDirectory() as folder:
            process = mock.Mock(pid=123)
            process.communicate.side_effect = [subprocess.TimeoutExpired("mineru", 1),
                                               subprocess.TimeoutExpired("mineru", 30)]
            with (mock.patch.object(engines.subprocess, "Popen", return_value=process),
                  mock.patch.object(engines.os, "killpg", create=True),
                  mock.patch.object(engines.signal, "SIGKILL", 9, create=True)):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    engines.mineru_parse([Path(folder) / "f0.pdf"], Path(folder) / "out", "fast", 0, 1)
            self.assertEqual(process.communicate.call_args.kwargs["timeout"], 30)


class DwgTests(unittest.TestCase):
    def run_dwg(self, root, result=None, side_effect=None, make_out=True):
        source = root / "secret-plan.dwg"
        def fake(cmd, **kwargs):
            if make_out:
                Path(cmd[cmd.index("-o") + 1]).write_text("0\nEOF\n")
            return result
        with mock.patch.object(engines.subprocess, "run", side_effect=side_effect or fake) as run:
            return source, run, engines.dwg_to_dxf(source, root, 5)

    def test_dwg_to_dxf_runs_program_without_shell(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, run, out = self.run_dwg(root, mock.Mock(returncode=0, stdout="", stderr=""))
            self.assertEqual(out, root / "out.dxf")
            self.assertEqual(run.call_args.args[0],
                             ["dwg2dxf", "-y", "-o", str(root / "out.dxf"), str(source)])
            self.assertEqual(run.call_args.kwargs["timeout"], 5)
            self.assertFalse(run.call_args.kwargs.get("shell"))

    def test_dwg_to_dxf_error_has_output_tail_but_no_file_name(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = mock.Mock(returncode=1, stdout="", stderr="ERROR reading secret-plan.dwg: bad header")
            with self.assertRaisesRegex(RuntimeError, "code 1: ERROR reading <file>: bad header") as ctx:
                self.run_dwg(Path(folder), bad, make_out=False)
            self.assertNotIn("secret-plan", str(ctx.exception))

    def test_dwg_to_dxf_timeout_and_missing_program(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.run_dwg(Path(folder), side_effect=subprocess.TimeoutExpired("dwg2dxf", 5))
            with self.assertRaisesRegex(RuntimeError, "could not start"):
                self.run_dwg(Path(folder), side_effect=FileNotFoundError())

    def test_dwg_to_dxf_without_output_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "code 0"):
                self.run_dwg(Path(folder), mock.Mock(returncode=0, stdout="", stderr=""), make_out=False)

    def test_dwg2dxf_version_first_line_or_empty(self):
        ok = mock.Mock(returncode=0, stdout="dwg2dxf 0.14\nmore\n", stderr="")
        with mock.patch.object(engines.subprocess, "run", return_value=ok):
            self.assertEqual(engines.dwg2dxf_version(), "dwg2dxf 0.14")
        with mock.patch.object(engines.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(engines.dwg2dxf_version(), "")


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.reply = lambda method, path, body: (200, {"models": [{"name": "vision:latest"}]})
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.respond("GET")

            def do_POST(self):
                self.respond("POST")

            def respond(self, method):
                size = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(size)) if size else None
                outer.calls.append((method, self.path, body))
                code, payload = outer.reply(method, self.path, body)
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.vl = engines.OllamaVL(f"http://127.0.0.1:{self.server.server_port}", "vision:latest", threads=2, timeout=1)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_read_request_and_text(self):
        self.reply = lambda method, path, body: (200, {"message": {"role": "assistant", "content": "read"}})
        self.assertEqual(self.vl.read({"0_block": b"PNG"}), {"0_block": "read"})
        method, path, body = self.calls[0]
        self.assertEqual((method, path), ("POST", "/api/chat"))
        self.assertEqual(body["model"], "vision:latest")
        self.assertIs(body["stream"], False)
        self.assertEqual(body["keep_alive"], "60s")
        self.assertEqual(body["options"], {"temperature": 0, "num_ctx": 4096, "num_predict": 1024})
        self.assertEqual(body["messages"], [{"role": "user", "content": "OCR:", "images": [base64.b64encode(b"PNG").decode()]}])
        self.assertEqual((engines.OCR_PROMPT, engines.VL_MAX_TOKENS), ("OCR:", 1024))

    def test_truncated_answer_is_dropped_and_logged_without_text(self):
        def reply(method, path, body):
            cut = base64.b64encode(b"cut").decode() in body["messages"][0]["images"]
            return 200, {"message": {"content": "half of the text"},
                         "done_reason": "length" if cut else "stop"}

        self.reply = reply
        self.vl = engines.OllamaVL(self.vl.url, "vision:latest", threads=2, timeout=1, log=jobs.log)  # as in __main__
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            got = self.vl.read({"0_cut": b"cut", "0_whole": b"whole"})
        self.assertEqual(got, {"0_cut": None, "0_whole": "half of the text"})   # None: the cut one is rejected
        event = [json.loads(l) for l in out.getvalue().splitlines() if l.startswith("{")]
        self.assertEqual([e["event"] for e in event], ["vl_truncated"])
        self.assertIn("ts", event[0])                              # same shape as the other journal events
        self.assertNotIn("half", out.getvalue())

    def test_untagged_model_uses_latest_for_chat_tags_and_pull(self):
        self.vl = engines.OllamaVL(self.vl.url, "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF", timeout=1)
        full = "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF:latest"
        self.reply = lambda method, path, body: (200, {"models": [{"name": full}]})
        self.assertEqual(self.vl.status(), "ok")
        self.vl.ensure_model()
        self.assertNotIn("/api/pull", [path for _, path, _ in self.calls])
        self.reply = lambda method, path, body: (200, {"message": {"content": "read"}})
        self.vl.read({"0_block": b"PNG"})
        self.assertEqual(self.calls[-1][2]["model"], full)
        self.calls.clear()
        self.reply = lambda method, path, body: ((200, {"models": []}) if path == "/api/tags" else
                                                  (200, b'{"status":"success"}\n'))
        self.vl.ensure_model()
        self.assertEqual(self.calls[-1][2]["model"], full)

    def test_read_retries_partial_failure_and_warns(self):
        attempts = {}

        def reply(method, path, body):
            image = body["messages"][0]["images"][0]
            attempts[image] = attempts.get(image, 0) + 1
            if image == base64.b64encode(b"bad").decode():
                return 500, {"error": "private response"}
            return 200, {"message": {"content": "good"}}

        self.reply = reply
        with mock.patch("sys.stderr") as stderr:
            self.assertEqual(self.vl.read({"0_bad": b"bad", "0_good": b"good"}), {"0_good": "good"})
        self.assertEqual(attempts[base64.b64encode(b"bad").decode()], 2)
        self.assertIn("0_bad", str(stderr.write.call_args_list))
        self.assertNotIn("private response", str(stderr.write.call_args_list))

    def test_read_all_failures_raise(self):
        failures = [(500, {"error": "private response"}), (200, {"message": {"content": ""}}),
                    (200, b"broken json")]
        for failure in failures:
            with self.subTest(failure=failure):
                self.reply = lambda method, path, body: failure
                with self.assertRaises(RuntimeError):
                    self.vl.read({"0_bad": b"bad"})

    def test_read_handles_incomplete_http_response(self):
        def open_url(request, **kwargs):
            body = json.loads(request.data)
            image = body["messages"][0]["images"][0]
            if image == base64.b64encode(b"bad").decode():
                raise http.client.IncompleteRead(b"", 5)
            return io.BytesIO(b'{"message":{"content":"good"}}')

        with mock.patch.object(engines.urllib.request, "urlopen", side_effect=open_url), mock.patch("sys.stderr") as stderr:
            self.assertEqual(self.vl.read({"0_bad": b"bad", "0_good": b"good"}), {"0_good": "good"})
            self.assertIn("0_bad", str(stderr.write.call_args_list))
            with self.assertRaises(RuntimeError):
                self.vl.read({"0_bad": b"bad"})

    def read_counted(self, crops):
        """read with done: every (ready, all) it got."""
        got = []
        texts = self.vl.read(crops, done=lambda ready, total: got.append((ready, total)))
        return texts, got

    def test_read_done_counts_failed_and_retried_crops_once(self):
        def reply(method, path, body):
            bad = body["messages"][0]["images"][0] == base64.b64encode(b"bad").decode()
            return (500, {"error": "x"}) if bad else (200, {"message": {"content": "good"}})

        self.reply = reply
        with mock.patch("sys.stderr"):
            texts, got = self.read_counted({"0_bad": b"bad", "0_good": b"good", "0_more": b"more"})
        self.assertEqual(texts, {"0_good": "good", "0_more": "good"})
        self.assertEqual(got, [(1, 3), (2, 3), (3, 3)])     # the bad one once, after its retry

    def test_read_done_counts_crops_past_the_budget(self):
        clock = [0.0]

        def chat(png):
            clock[0] = 1.0
            return "good"

        self.vl = engines.OllamaVL(self.vl.url, "vision:latest", threads=1, timeout=1, budget=0.5)
        with (mock.patch.object(engines.time, "monotonic", side_effect=lambda: clock[0]),
              mock.patch.object(self.vl, "_chat", side_effect=chat), mock.patch("sys.stderr")):
            _, got = self.read_counted({"0_first": b"1", "0_second": b"2", "0_third": b"3"})
        self.assertEqual(got, [(1, 3), (2, 3), (3, 3)])     # skipped ones are done too

    def test_read_done_counts_cut_answers(self):
        def reply(method, path, body):
            cut = base64.b64encode(b"cut").decode() in body["messages"][0]["images"]
            return 200, {"message": {"content": "text"}, "done_reason": "length" if cut else "stop"}

        self.reply = reply
        texts, got = self.read_counted({"0_cut": b"cut", "0_whole": b"whole"})
        self.assertEqual(texts, {"0_cut": None, "0_whole": "text"})
        self.assertEqual(got, [(1, 2), (2, 2)])

    def test_read_budget_skips_late_blocks_with_one_warning(self):
        clock = [0.0]

        def chat(png):
            clock[0] = 1.0
            return "good"

        self.vl = engines.OllamaVL(self.vl.url, "vision:latest", threads=1, timeout=1, budget=0.5)
        with (mock.patch.object(engines.time, "monotonic", side_effect=lambda: clock[0]),
              mock.patch.object(self.vl, "_chat", side_effect=chat) as call,
              mock.patch("sys.stderr") as stderr):
            self.assertEqual(self.vl.read({"0_first": b"1", "0_second": b"2", "0_third": b"3"}),
                             {"0_first": "good"})
        self.assertEqual(call.call_count, 1)
        warnings = str(stderr.write.call_args_list)
        self.assertEqual(warnings.count("WARNING:"), 1)
        self.assertIn("2", warnings)

    def test_read_timeout_and_unreachable(self):
        with mock.patch.object(engines.urllib.request, "urlopen", side_effect=TimeoutError("slow")) as open_url:
            with self.assertRaises(RuntimeError):
                self.vl.read({"0_bad": b"bad"})
        self.assertEqual(open_url.call_args.kwargs["timeout"], 1)
        self.server.shutdown()
        self.server.server_close()
        with self.assertRaises(RuntimeError):
            self.vl.read({"0_bad": b"bad"})

    def test_ensure_model_present_and_status(self):
        self.vl.ensure_model()
        self.assertEqual(self.calls, [("GET", "/api/tags", None)])
        self.assertEqual(self.vl.status(), "ok")

    def test_ensure_model_pulls_and_handles_stream_error(self):
        self.reply = lambda method, path, body: ((200, {"models": []}) if path == "/api/tags" else
                                                  (200, b'{"status":"pulling"}\n{"status":"success"}\n'))
        self.vl.ensure_model()
        self.assertEqual(self.calls[1], ("POST", "/api/pull", {"model": "vision:latest", "stream": True}))
        self.reply = lambda method, path, body: ((200, {"models": []}) if path == "/api/tags" else
                                                  (200, b'{"status":"pulling"}\n{"error":"failed"}\n'))
        with self.assertRaises(RuntimeError):
            self.vl.ensure_model()

    def test_http_exception_in_model_checks(self):
        with mock.patch.object(engines.urllib.request, "urlopen", side_effect=http.client.IncompleteRead(b"", 5)):
            with self.assertRaises(RuntimeError):
                self.vl.ensure_model()
            self.assertEqual(self.vl.status(), "unreachable")

    def test_url_error_with_timeout_reason_warns_timeout(self):
        with (mock.patch.object(engines.urllib.request, "urlopen",
                                side_effect=urllib.error.URLError(TimeoutError("slow"))),
              mock.patch("sys.stderr") as stderr):
            with self.assertRaises(RuntimeError):
                self.vl.read({"0_bad": b"bad"})
        self.assertIn("timeout", str(stderr.write.call_args_list))

    def test_status_loading_and_unreachable(self):
        self.assertIsInstance(self.vl._loading, threading.Event)
        entered, release = threading.Event(), threading.Event()

        def wait_for_tags():
            entered.set()
            release.wait(2)
            return {"vision:latest"}

        with mock.patch.object(self.vl, "_models", side_effect=wait_for_tags):
            worker = threading.Thread(target=self.vl.ensure_model)
            worker.start()
            self.assertTrue(entered.wait(1))
            self.assertEqual(self.vl.status(), "loading")
            release.set()
            worker.join(2)
            self.assertFalse(worker.is_alive())
        with mock.patch.object(self.vl, "_models", return_value=set()) as models:
            self.assertEqual(self.vl.status(), "loading")
            self.assertEqual(models.call_args.kwargs["timeout"], 3)
        self.server.shutdown()
        self.server.server_close()
        self.assertEqual(self.vl.status(), "unreachable")
