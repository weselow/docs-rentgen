"""Local GPU and Ollama engine contracts without external services."""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from docs_rentgen.service import engines, jobs


def ended(returncode=0, stdout="", stderr=""):
    """A Popen stand-in that has ended: its output is read from the pipes as text, \\r and
    \\n ending a line (as universal newlines do)."""
    process = mock.Mock(returncode=returncode, pid=1)
    process.stdout = io.StringIO(stdout, newline=None)
    process.stderr = io.StringIO(stderr, newline=None)
    process.wait.return_value = returncode
    return process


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
                return ended(stdout="done")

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
            process = ended()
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
            process = ended()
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
            process = ended()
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
            process = ended()
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root), "HF_HUB_OFFLINE": "0"}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process) as popen):
                engines.mineru_parse([source], root / "out", "fast", 0, 10)
            self.assertEqual(popen.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "0")

    def test_mineru_failure_does_not_create_ready_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.pdf"
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root)}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=ended(7, stderr="failed"))):
                with self.assertRaises(RuntimeError):
                    engines.mineru_parse([source], root / "out", "fast", 0, 10)
            with (mock.patch.dict(engines.os.environ, {"MINERU_HOME": str(root)}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=ended())):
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
            process = ended()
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
            process = ended()
            with (mock.patch.dict(engines.os.environ, {}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen", return_value=process) as popen):
                engines.mineru_parse([source], root / "out", "fast", 0, 10)
            self.assertNotIn("HF_HUB_OFFLINE", popen.call_args.kwargs["env"])
            self.assertFalse((root / ".ready-fast").exists())

    def test_mineru_failures_and_missing_zip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with mock.patch.object(engines.subprocess, "Popen", return_value=ended(7, "first\nlast", "failure")):
                with self.assertRaisesRegex(RuntimeError, "last"):
                    engines.mineru_parse([root / "f0.pdf"], root / "out", "fast", 0, 10)
            with mock.patch.object(engines.subprocess, "Popen", return_value=ended()):
                with self.assertRaisesRegex(RuntimeError, "zip"):
                    engines.mineru_parse([root / "f0.pdf"], root / "out", "fast", 0, 10)

    def test_mineru_timeout_reports_race_with_process_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            process = ended()
            process.pid = 123
            process.wait.side_effect = [subprocess.TimeoutExpired("mineru", 1), 0]
            with (mock.patch.object(engines.subprocess, "Popen", return_value=process),
                  mock.patch.object(engines.os, "killpg", side_effect=ProcessLookupError, create=True),
                  mock.patch.object(engines.signal, "SIGKILL", 9, create=True)):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    engines.mineru_parse([Path(folder) / "f0.pdf"], Path(folder) / "out", "fast", 0, 1)


class MinerUProcessTests(unittest.TestCase):
    """_mineru_process on real child processes (Python itself); os.killpg is replaced by a
    kill of the child alone, so a grandchild that keeps the pipes stays alive as a stray would."""

    def run_child(self, code, timeout=10, on_line=None):
        return engines._mineru_process([sys.executable, "-c", code], dict(os.environ), timeout,
                                       on_line)

    def killpg(self):
        def kill(pid, sig):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:  # the child is gone (Windows: access denied): as killpg would say
                raise ProcessLookupError from None
        return (mock.patch.object(engines.os, "killpg", side_effect=kill, create=True),
                mock.patch.object(engines.signal, "SIGKILL", signal.SIGTERM, create=True))

    def test_lines_of_both_streams_split_at_newline_and_carriage_return(self):
        lines = []
        self.run_child("import sys\n"
                       "sys.stdout.write('out one\\nout two\\n')\n"
                       "sys.stderr.write('bar 1/2\\rbar 2/2\\nпоследняя\\n')", on_line=lines.append)
        self.assertEqual(sorted(lines), sorted(["out one", "out two", "bar 1/2", "bar 2/2", "последняя"]))

    def test_error_has_the_tail_of_the_output(self):
        code = ("import sys\n"
                "print('\\n'.join(f'line {i}' for i in range(20)))\n"
                "sys.stderr.write('bad thing\\n')\n"
                "sys.exit(3)")
        with self.assertRaises(RuntimeError) as raised:
            self.run_child(code)
        message = str(raised.exception)
        self.assertTrue(message.startswith("MinerU exited with code 3: "))
        self.assertIn("line 19", message)
        self.assertIn("bad thing", message)  # stderr after stdout, as before
        self.assertNotIn("line 15", message)  # five lines only

    def test_a_failing_line_reader_does_not_stop_the_output_drain(self):
        def broken(line):
            raise ValueError("bad progress")
        with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.run_child("print('x' * 100000)\nprint('more\\n' * 20000)", on_line=broken)
        self.assertEqual(stderr.getvalue().count("WARNING:"), 1)

    def test_timeout_kills_the_process_group(self):
        patches = self.killpg()
        with patches[0] as killpg, patches[1]:
            began = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "MinerU timed out after 1 s"):
                self.run_child("import time\nprint('loading', flush=True)\ntime.sleep(60)", timeout=1)
        self.assertLess(time.monotonic() - began, 15)
        killpg.assert_called_once_with(mock.ANY, signal.SIGTERM)  # SIGKILL, replaced in the test

    def test_a_stray_holding_the_pipes_does_not_hold_the_timeout(self):
        stray = ("import subprocess, sys, time\n"
                 "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'])\n"
                 "time.sleep(60)")
        patches = self.killpg()
        with patches[0], patches[1], mock.patch.object(engines, "MINERU_DRAIN_S", 0.5):
            began = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.run_child(stray, timeout=1)
        self.assertLess(time.monotonic() - began, 6)  # not until the stray lets the pipes go

    def test_a_stray_after_a_clean_exit_counts_as_a_timeout(self):
        stray = ("import subprocess, sys\n"
                 "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'])")
        patches = self.killpg()
        with patches[0] as killpg, patches[1], mock.patch.object(engines, "MINERU_DRAIN_S", 0.5):
            began = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.run_child(stray, timeout=1)
        self.assertLess(time.monotonic() - began, 6)
        self.assertEqual(killpg.call_count, 1)  # the group is killed: the stray goes with it


WINDOW = ("2026-01-01 00:00:01.000 +00:00 | INFO     | mineru.backend.analysis.pdf.window:"
          "_log_processing_window:116 - Hybrid processing window {i}/{n}: pages {a}-{b}/{p} ({c} pages)")
PLAN = ("2026-01-01 00:00:01.000 +00:00 | INFO     | mineru.backend.analysis.pdf.window:"
        "_log_processing_window_plan:108 - Hybrid processing-window run. page_count={p}, "
        "window_size=64, total_windows={n}")
FINISHED = ("2026-01-01 00:00:02.000 +00:00 | INFO     | mineru.backend.analyze:"
            "_log_infer_performance:26 - model_list infer finished, file_suffix={s}, pages={p}, "
            "cost=0.73s, speed=1.36 page/s")
NOISE = ["Loading weights:  28%|##        | 272/961 [00:00<00:00, 2710.82it/s]",
         "2026-01-01 00:00:00.500 +00:00 | INFO     | mineru.model.vlm.selector:get_vlm_engine:61 - "
         "Using vllm-async-engine as the inference engine",
         "Two Step Extraction: 3/6", "", "Batch finished: succeeded=3, skipped=0, failed=0, unprocessed=0."]


class MinerULogTests(unittest.TestCase):
    """The two loguru lines of mineru-kit (written down on a server, without client data)."""

    def watch(self, names, total=None):
        seen = []
        files = [(Path(f"/w/in/f{i}{Path(name).suffix}"), {"file": i + 1, "files": total or len(names), "name": name})
                 for i, name in enumerate(names)]
        return engines.MinerULog(seen.append, files), seen

    def test_mixed_job_tells_file_and_first_page_of_each_window(self):
        log, seen = self.watch(["а.docx", "скан.pdf", "б.docx"])
        for line in [FINISHED.format(s="docx", p=1), *NOISE, PLAN.format(p=3, n=1),
                     WINDOW.format(i=1, n=1, a=1, b=3, p=3, c=3), *NOISE,
                     FINISHED.format(s="pdf", p=3), FINISHED.format(s="docx", p=1), *NOISE]:
            log(line)
        self.assertEqual(seen, [
            {"stage": "mineru", "file": 2, "files": 3, "name": "скан.pdf"},  # the docx is ready
            {"stage": "mineru", "file": 2, "files": 3, "name": "скан.pdf", "page": 1, "pages": 3},
            {"stage": "mineru", "file": 3, "files": 3, "name": "б.docx"}])  # nothing after the last

    def test_a_long_scan_moves_window_by_window(self):
        log, seen = self.watch(["скан.pdf"], total=2)  # a drawing of the job is not in MinerU
        log(WINDOW.format(i=1, n=3, a=1, b=64, p=150, c=64))
        log(WINDOW.format(i=2, n=3, a=65, b=128, p=150, c=64))
        self.assertEqual([(s["file"], s["files"], s["page"], s["pages"]) for s in seen],
                         [(1, 2, 1, 150), (1, 2, 65, 150)])

    def test_noise_and_strange_lines_tell_nothing(self):
        log, seen = self.watch(["скан.pdf"])
        for line in [*NOISE, "Hybrid processing window x/y: pages a-b/c",
                     "model_list infer finished, file_suffix=, pages=", "\x00\ufffd"]:
            log(line)
        self.assertEqual(seen, [])

    def test_an_unexpected_suffix_stops_naming_files_but_pages_go_on(self):
        log, seen = self.watch(["а.pdf", "б.pdf"])
        with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
            log(FINISHED.format(s="docx", p=1))  # not the file waited for: the order is unknown
            log(WINDOW.format(i=1, n=1, a=1, b=5, p=5, c=5))
            log(FINISHED.format(s="pdf", p=5))
        self.assertEqual(seen, [{"stage": "mineru", "page": 1, "pages": 5}])  # no file, no name
        self.assertEqual(stderr.getvalue().count("WARNING:"), 1)
        self.assertNotIn("а.pdf", stderr.getvalue())  # no file names in the log

    def test_an_image_is_parsed_as_pdf(self):
        log, seen = self.watch(["фото.png", "скан.JPG", "б.docx"])
        with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
            log(FINISHED.format(s="pdf", p=1))  # MinerU turns an image into a PDF
            log(FINISHED.format(s="pdf", p=1))
        self.assertEqual(seen, [
            {"stage": "mineru", "file": 2, "files": 3, "name": "скан.JPG"},
            {"stage": "mineru", "file": 3, "files": 3, "name": "б.docx"}])
        self.assertEqual(stderr.getvalue(), "")  # the order is still known

    def test_more_files_than_expected_tells_only_pages(self):
        log, seen = self.watch(["а.pdf"])
        log(FINISHED.format(s="pdf", p=2))
        log(WINDOW.format(i=1, n=1, a=1, b=2, p=2, c=2))
        self.assertEqual(seen, [{"stage": "mineru", "page": 1, "pages": 2}])

    def test_mineru_parse_hands_on_line_to_the_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "f0.pdf"
            zip_path = root / "out" / "f0" / "f0.zip"
            zip_path.parent.mkdir(parents=True)
            zip_path.touch()
            lines = []
            with (mock.patch.dict(engines.os.environ, {}, clear=True),
                  mock.patch.object(engines.subprocess, "Popen",
                                    return_value=ended(stderr="a\nb\n"))):
                engines.mineru_parse([source], root / "out", "fast", 0, 10, on_line=lines.append)
            self.assertEqual(lines, ["a", "b"])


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
