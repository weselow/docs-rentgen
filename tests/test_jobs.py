"""Job queue and worker on a temporary volume: the real core.rentgen, a fake MinerU, no GPU."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import tempfile
import sqlite3
import threading
import time
import types
import unittest
import zipfile
from datetime import timedelta
from pathlib import Path
from unittest import mock

try:
    import ezdxf
except ImportError:
    ezdxf = None

from docs_rentgen import core
from docs_rentgen.service import jobs as jobs_module
from docs_rentgen.service.jobs import (MESSAGES, Engines, JobRunning, Jobs, QueueFull, Worker,
                                        WorkerSettings)


class FakeOCR:
    """RapidOCR stand-in: office files are never rendered, so it is never asked."""

    def run(self, pix):
        return []


def mineru_zip(path, text="Пункт 1"):
    """A minimal MinerU zip: one page with one text block."""
    mj = {"metadata": {"producer": {"name": "mineru", "version": "4.3.0"}},
          "extensions": {"mineru": {"tier": "advanced"}},
          "pages": [{"page_idx": 0, "blocks": [
              {"type": "text", "bbox": [0.1, 0.07, 0.5, 0.1],  # over pdf_body()'s text
               "content": [{"type": "text", "content": text}]}]}]}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("middle_json.json", json.dumps(mj, ensure_ascii=False))
    return path


def pdf_body():
    """A one-page PDF with a text layer, as bytes: a job the heavy lane takes."""
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Item 1")
    return doc.tobytes()


def dxf_body(folder):
    """A small DXF model with one text, as bytes."""
    path = Path(folder) / "d.dxf"
    doc = ezdxf.new("R2010")
    doc.modelspace().add_text("Отм. +1.200", dxfattribs={"height": 2.5})
    doc.saveas(path)
    return path.read_bytes()


class FakeMinerU:
    """engines.mineru_parse stand-in: one zip per path in out_dir; counts parses running at once."""

    def __init__(self, fail=None, hold=0.0, count=None, gate=None):
        self.fail, self.hold, self.count, self.gate = fail, hold, count, gate
        self.entered = threading.Event()  # set when a parse starts
        self.calls, self.active, self.peak = [], 0, 0
        self.lock = threading.Lock()

    def __call__(self, paths, out_dir, tier, gpu, timeout, on_line=None):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.calls.append({"paths": list(paths), "tier": tier, "gpu": gpu, "timeout": timeout})
        self.entered.set()
        try:
            time.sleep(self.hold)
            if self.gate is not None:
                self.gate.wait(30)  # held until the test lets go; the cap only guards a hang
            if self.fail:
                raise self.fail
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            zips = [mineru_zip(Path(out_dir) / f"{Path(p).stem}.zip") for p in paths]
            return zips[:self.count] if self.count is not None else zips
        finally:
            with self.lock:
                self.active -= 1


class JobsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.stdout = mock.patch("sys.stdout", new_callable=io.StringIO).start()  # JSON log lines
        self.stderr = mock.patch("sys.stderr", new_callable=io.StringIO).start()  # WARNING: lines
        self.addCleanup(mock.patch.stopall)
        self.jobs = Jobs(self.tmp / "data", result_hours=24, max_queue=5)
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(lambda: self.jobs.close())

    def src(self, name, body=None):
        """An uploaded file the API saved to a temporary path; a PDF is a real one."""
        path = self.tmp / "upload" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(body or (pdf_body() if name.endswith(".pdf") else b"office body"))
        return name, path

    def submit(self, *names, **kw):
        return self.jobs.submit("proj", [self.src(n) for n in names or ("договор.pdf",)], **kw)

    def worker(self, parse=None, gpu=lambda gpus, min_free_mib: 0, vl=None, light=False, **settings):
        self.parse = parse or FakeMinerU()
        engines = Engines(ocr=FakeOCR(), vl=vl, free_gpu=gpu, parse=self.parse)
        return Worker(self.jobs, engines, WorkerSettings(poll_s=0.01, **settings), light=light)

    def job_dir(self, job_id):
        return self.tmp / "data" / "jobs" / job_id

    def logs(self):
        return [json.loads(line) for line in self.stdout.getvalue().splitlines()
                if line.startswith("{")]

    def test_box_is_stored_and_the_worker_hands_it_to_rentgen(self):
        job_id = self.submit("план.dxf", box=[1, 2, 30, 40])
        self.assertEqual(self.jobs.get(job_id)["box"], [1.0, 2.0, 30.0, 40.0])
        seen = []

        def rentgen(pairs, out, parse, read, ocr, dpi, dwg_to_dxf, box, progress=None):
            seen.append(box)
            return iter([{"pages": 1, "review": [], "blocks_s": 0, "merge_s": 0}] * len(pairs))
        with mock.patch("docs_rentgen.service.jobs.core.rentgen", rentgen):
            self.assertTrue(self.worker(light=True).step())
        self.assertEqual(seen, [[1.0, 2.0, 30.0, 40.0]])

    def test_bad_box_is_refused_by_submit(self):
        with self.assertRaises(ValueError):
            self.submit(box=[5, 0, 1, 9])
        self.assertEqual(self.jobs.list(), [])

    def test_a_database_without_the_box_column_is_migrated(self):
        data = self.tmp / "old"
        data.mkdir()
        db = sqlite3.connect(data / "jobs.sqlite")
        db.execute(re.sub(r"\n\s+box TEXT,[^\n]*", "", jobs_module.SCHEMA))  # the schema as it was
        db.execute("INSERT INTO jobs (id, client, state, tier, text_ocr, files, created)"
                   " VALUES ('a' || hex(randomblob(15)), 'proj', 'done', 'basic', 'rapidocr', '[]', '2026-01-01T00:00:00Z')")
        db.commit()
        db.close()
        jobs = Jobs(data)
        self.addCleanup(jobs.close)
        (old,) = jobs.list()
        self.assertIsNone(old["box"])  # the old job has no box
        jobs.submit("proj", [self.src("план.dxf")], box=[0, 0, 1, 1])
        self.assertEqual([j["box"] for j in jobs.list()], [None, [0.0, 0.0, 1.0, 1.0]])
        Jobs(data).close()  # a second open: the column is there, no second ALTER

    def test_job_passes_all_states(self):
        job_id = self.submit()
        self.assertRegex(job_id, r"^[0-9a-f]{32}$")
        queued = self.jobs.get(job_id)
        self.assertEqual((queued["state"], queued["position"]), ("queued", 1))
        self.assertEqual([p.name for p in (self.job_dir(job_id) / "in").iterdir()], ["f0.pdf"])
        seen = []
        worker = self.worker()
        parse = self.parse

        def watch(*args, **kw):
            seen.append(self.jobs.get(job_id)["state"])  # what the API sees while MinerU runs
            return parse(*args, **kw)

        worker.engines.parse = watch
        self.assertTrue(worker.step())
        done = self.jobs.get(job_id)
        self.assertEqual(seen, ["running"])
        self.assertEqual((done["state"], done["error"], done["position"]), ("done", None, None))
        self.assertEqual(done["files"], [{"name": "договор.pdf", "pages": 1, "blocks": 1, "doubts": 0}])
        self.assertEqual(set(done["steps"]),
                         {"wait_s", "mineru_s", "blocks_s", "merge_s", "run_s"})
        self.assertTrue(done["started"] and done["finished"] and done["result_until"])
        with zipfile.ZipFile(self.jobs.result_path(job_id)) as z:
            names = set(z.namelist())
        self.assertTrue({"договор/document.md", "договор/review.md", "договор/report.json",
                         "договор/blocks.jsonl", "договор/mineru.zip"} <= names, names)
        self.assertEqual([p.name for p in self.job_dir(job_id).iterdir()], ["result.zip"])
        self.assertEqual(self.jobs.delete(job_id), "deleted")
        self.assertEqual(self.jobs.get(job_id)["state"], "deleted")
        self.assertIsNone(self.jobs.result_path(job_id))
        self.assertFalse(self.job_dir(job_id).exists())
        self.assertTrue(self.jobs.purge(job_id))
        self.assertIsNone(self.jobs.get(job_id))

    @unittest.skipUnless(ezdxf, "ezdxf is in the service group")
    def test_job_of_drawings_skips_mineru(self):
        body = dxf_body(self.tmp)

        def fake_dwg_to_dxf(path, folder, timeout):
            out = Path(folder) / "out.dxf"
            out.write_bytes(body)
            return out

        job_id = self.jobs.submit("proj", [self.src("схема.dxf", body), self.src("план.dwg", b"AC1027")])
        worker = self.worker(light=True)
        worker.engines.dwg_to_dxf = fake_dwg_to_dxf
        self.assertTrue(worker.step())
        self.assertEqual(self.parse.calls, [])  # MinerU was not started
        done = self.jobs.get(job_id)
        self.assertEqual((done["state"], done["error"]), ("done", None))
        self.assertEqual([(f["name"], f["pages"]) for f in done["files"]], [("схема.dxf", 1), ("план.dwg", 1)])
        self.assertEqual(done["steps"]["mineru_s"], 0)
        with zipfile.ZipFile(self.jobs.result_path(job_id)) as z:
            self.assertIn("план/document.md", z.namelist())

    def test_lanes_count_running_but_not_queued_jobs(self):
        first, second = self.submit("а.pdf"), self.submit("б.pdf")
        idle = {"heavy": False, "light": False}
        self.assertEqual(self.jobs.lanes(), idle)
        self.assertTrue(self.jobs.claim(first, {}))
        self.assertEqual(self.jobs.lanes(), {"heavy": True, "light": False})
        self.assertTrue(self.jobs.finish(first, [], {}))
        self.assertEqual(self.jobs.lanes(), idle)  # second is still queued

    def test_two_jobs_run_one_after_another(self):
        first, second = self.submit("а.pdf"), self.submit("б.pdf")
        self.assertEqual(self.jobs.get(second)["position"], 2)
        worker = self.worker(parse=FakeMinerU(hold=0.2))
        worker.start()
        self.addCleanup(worker.stop)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and self.jobs.get(second)["state"] != "done":
            time.sleep(0.02)
        self.assertEqual([self.jobs.get(i)["state"] for i in (first, second)], ["done", "done"])
        self.assertEqual(self.parse.peak, 1)                 # never two parses at once
        self.assertEqual([Path(c["paths"][0]).parent.parent.name for c in self.parse.calls],
                         [first, second])                    # in the order they came
        self.assertLessEqual(self.jobs.get(first)["finished"], self.jobs.get(second)["started"])

    def test_second_worker_of_a_lane_is_refused_but_light_and_heavy_go_together(self):
        heavy, light = self.worker(), self.worker(light=True)
        heavy.start()
        self.addCleanup(heavy.stop)
        light.start()                                        # the other lane: allowed
        self.addCleanup(light.stop)
        with self.assertRaises(RuntimeError):
            self.worker().start()
        with self.assertRaises(RuntimeError):
            self.worker(light=True).start()
        names = {t.name for t in threading.enumerate()}
        self.assertTrue({"rentgen-worker-heavy", "rentgen-worker-light"} <= names, names)

    def no_gpu_check(self, gpus, min_free_mib):
        raise AssertionError("the light worker must not look for a GPU")

    @unittest.skipUnless(ezdxf, "ezdxf is in the service group")
    def test_light_worker_takes_a_drawing_past_a_scan_without_a_gpu_check(self):
        scan = self.submit("скан.pdf")
        plan = self.jobs.submit("proj", [self.src("план.dxf", dxf_body(self.tmp))])
        worker = self.worker(gpu=self.no_gpu_check, gpu_wait=0.001, light=True)
        self.assertTrue(worker.step())
        done = self.jobs.get(plan)
        self.assertEqual((done["state"], done["error"]), ("done", None))  # not no_free_gpu
        self.assertEqual(self.parse.calls, [])                # gpu=None never reached MinerU
        self.assertEqual(self.jobs.get(scan)["state"], "queued")
        started = next(e for e in self.logs() if e["event"] == "job_started")
        self.assertEqual((started["lane"], started["gpu"]), ("light", None))
        self.assertFalse(worker.step())                       # the scan is not its job

    def test_heavy_worker_does_not_take_a_job_of_drawings(self):
        plan = self.submit("план.dxf")
        checked = []
        worker = self.worker(gpu=lambda gpus, min_free_mib: checked.append(1) or 0)
        self.assertFalse(worker.step())                       # only drawings queued: nothing to do
        self.assertEqual((self.jobs.get(plan)["state"], checked), ("queued", []))
        doc = self.submit("а.pdf")
        self.assertTrue(worker.step())                        # the later scan goes first
        self.assertEqual(self.jobs.get(doc)["state"], "done")
        self.assertEqual(self.jobs.get(plan)["state"], "queued")

    def test_light_worker_takes_neither_a_mixed_job_nor_a_scan(self):
        mixed, scan = self.submit("а.pdf", "план.dxf"), self.submit("скан.pdf")
        self.assertFalse(self.worker(gpu=self.no_gpu_check, light=True).step())
        self.assertEqual([self.jobs.get(i)["state"] for i in (mixed, scan)], ["queued", "queued"])

    def test_light_worker_takes_an_office_job_past_a_scan_and_parses_without_a_gpu(self):
        scan, doc = self.submit("скан.pdf"), self.submit("смета.doc")
        worker = self.worker(gpu=self.no_gpu_check, light=True)
        self.assertTrue(worker.step())
        done = self.jobs.get(doc)
        self.assertEqual((done["state"], done["error"]), ("done", None))
        self.assertEqual([c["gpu"] for c in self.parse.calls], [None])  # MinerU runs without a card
        self.assertEqual(self.jobs.get(scan)["state"], "queued")
        started = next(e for e in self.logs() if e["event"] == "job_started")
        self.assertEqual((started["lane"], started["gpu"]), ("light", None))

    def test_office_mixed_with_a_scan_is_heavy_office_alone_is_not(self):
        mixed, doc = self.submit("смета.doc", "скан.pdf"), self.submit("а.doc")
        heavy = self.worker()
        self.assertTrue(heavy.step())                         # the mixed job: needs the card
        self.assertEqual(self.jobs.get(mixed)["state"], "done")
        self.assertEqual([c["gpu"] for c in self.parse.calls], [0])
        self.assertFalse(heavy.step())                        # office alone is not its job
        self.assertEqual(self.jobs.get(doc)["state"], "queued")
        self.assertTrue(self.worker(gpu=self.no_gpu_check, light=True).step())
        self.assertEqual(self.jobs.get(doc)["state"], "done")

    @unittest.skipUnless(ezdxf, "ezdxf is in the service group")
    def test_light_worker_takes_drawings_together_with_office_files(self):
        job_id = self.jobs.submit("proj", [self.src("план.dxf", dxf_body(self.tmp)), self.src("смета.doc")])
        self.assertTrue(self.worker(gpu=self.no_gpu_check, light=True).step())
        self.assertEqual(self.jobs.get(job_id)["state"], "done")
        self.assertEqual([c["gpu"] for c in self.parse.calls], [None])

    @unittest.skipUnless(ezdxf, "ezdxf is in the service group")
    def test_drawing_is_done_while_a_scan_holds_the_heavy_worker(self):
        release = threading.Event()
        mineru = FakeMinerU(gate=release)                   # the scan stays in MinerU until released
        scan = self.submit("а.pdf")
        heavy = self.worker(parse=mineru)
        light = self.worker(gpu=self.no_gpu_check, light=True)
        heavy.start()
        self.addCleanup(heavy.stop)
        light.start()
        self.addCleanup(light.stop)
        self.addCleanup(release.set)                        # runs first: a failure leaves no thread stuck
        self.assertTrue(mineru.entered.wait(10))
        plan = self.jobs.submit("proj", [self.src("план.dxf", dxf_body(self.tmp))])
        self.assertTrue(self.wait_state(plan, "done", 10))
        self.assertEqual(self.jobs.get(scan)["state"], "running")  # the scan is still under way
        release.set()
        self.assertTrue(self.wait_state(scan, "done", 10))

    def wait_state(self, job_id, state, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and self.jobs.get(job_id)["state"] != state:
            time.sleep(0.02)
        return self.jobs.get(job_id)["state"] == state

    def test_submit_wakes_each_worker_by_its_own_signal(self):
        heavy, light = self.worker(), self.worker(light=True)
        with mock.patch.object(Worker, "run", lambda w: None):  # registered, no loop clears a signal
            heavy.start()
            light.start()
        self.submit("а.pdf")
        self.assertTrue(heavy.wake.is_set() and light.wake.is_set())  # submit wakes both lanes
        heavy.wake.clear()                                    # heavy's next round begins
        self.assertTrue(light.wake.is_set())                  # light has not looked yet: still woken

    def test_starting_the_light_worker_keeps_a_running_heavy_job_of_this_process(self):
        doc = self.submit("а.pdf")
        self.assertTrue(self.jobs.claim(doc, {}))             # the heavy worker of this process runs it
        light = self.worker(light=True)
        light.start()
        self.addCleanup(light.stop)
        job = self.jobs.get(doc)
        self.assertEqual((job["state"], job["attempts"]), ("running", 1))

    def test_claim_is_taken_by_one_of_two_workers_at_once(self):
        doc = self.submit("а.pdf")
        barrier, won = threading.Barrier(2), []

        def take():
            barrier.wait()
            won.append(self.jobs.claim(doc, {}))
        threads = [threading.Thread(target=take) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        self.assertEqual(sorted(won), [False, True])

    def test_parse_failure_fails_with_reason_and_queue_goes_on(self):
        bad, good = self.submit("а.pdf"), self.submit("б.pdf")
        worker = self.worker(parse=FakeMinerU(fail=RuntimeError("MinerU exited with code 1: boom")))
        self.assertTrue(worker.step())
        failed = self.jobs.get(bad)
        self.assertEqual((failed["state"], failed["error"]), ("failed", "parse_failed"))
        self.assertEqual(failed["message"], MESSAGES["parse_failed"])  # not the exception's text
        self.assertNotIn("boom", json.dumps(failed))
        self.assertIn("run_s", failed["steps"])              # durations are kept on failure too
        self.assertIn("wait_s", failed["steps"])
        self.assertFalse(self.job_dir(bad).exists())         # inputs and tails are gone
        worker.engines.parse = FakeMinerU()
        self.assertTrue(worker.step())
        self.assertEqual(self.jobs.get(good)["state"], "done")

    def test_failure_after_parse_keeps_mineru_time(self):
        job_id = self.submit("а.pdf", "б.pdf")
        self.worker(parse=FakeMinerU(count=1)).step()        # one zip for two files: rentgen raises
        failed = self.jobs.get(job_id)
        self.assertEqual((failed["state"], failed["error"]), ("failed", "parse_failed"))
        self.assertIn("mineru_s", failed["steps"])
        self.assertFalse(self.job_dir(job_id).exists())

    def test_failed_parse_and_first_file_keep_step_times(self):
        parse_failed = self.submit("а.pdf")
        self.worker(parse=FakeMinerU(fail=RuntimeError("MinerU exited with code 1"))).step()
        self.assertIn("mineru_s", self.jobs.get(parse_failed)["steps"])   # MinerU failed itself
        convert_failed = self.submit("б.pdf")
        with mock.patch.object(jobs_module.core, "convert", side_effect=ValueError("x")):
            self.worker().step()
        steps = self.jobs.get(convert_failed)["steps"]
        self.assertTrue({"mineru_s", "blocks_s", "run_s"} <= set(steps), steps)  # first build failed

    def test_message_has_no_exception_text_and_stderr_gets_the_type(self):
        job_id = self.submit()
        self.worker(parse=FakeMinerU(fail=ValueError("Пункт 1: текст документа"))).step()
        failed = self.jobs.get(job_id)
        self.assertEqual(failed["message"], MESSAGES["parse_failed"])
        self.assertNotIn("текст документа", json.dumps(failed, ensure_ascii=False))
        self.assertIn("WARNING:", self.stderr.getvalue())
        self.assertIn("ValueError", self.stderr.getvalue())
        self.assertNotIn("текст документа", self.stderr.getvalue())  # only RuntimeError text goes there

    def flaky_update(self, state, times=1):
        """Jobs._update fails like a full disk the first times it writes the state 'state'."""
        real, left = self.jobs._update, [times]

        def update(job_id, cols, where, *args):
            if cols.get("state") == state and left[0] > 0:
                left[0] -= 1
                raise sqlite3.OperationalError("database or disk is full")
            return real(job_id, cols, where, *args)

        self.jobs._update = update

    def test_failed_final_write_is_repeated_not_left_running(self):
        for state, fail in (("done", None), ("failed", RuntimeError("MinerU exited with code 1"))):
            with self.subTest(state=state):
                job_id = self.submit()
                worker = self.worker(parse=FakeMinerU(fail=fail))
                self.flaky_update(state, times=2)
                self.assertTrue(worker.step())               # the job ran, its last write failed
                self.assertEqual(self.jobs.get(job_id)["state"], "running")
                with self.assertRaises(JobRunning):
                    self.jobs.delete(job_id)
                self.assertFalse(worker.step())              # repeated: refused again, no new job
                self.assertEqual(self.jobs.get(job_id)["state"], "running")
                self.assertFalse(worker.step())              # repeated: written; queue is empty
                self.assertEqual(self.jobs.get(job_id)["state"], state)
                self.assertEqual(self.jobs.delete(job_id), "deleted")
                self.assertIn("settle_failed", [e["event"] for e in self.logs()])

    def test_new_job_waits_until_the_last_one_is_settled(self):
        first, second = self.submit("а.pdf"), self.submit("б.pdf")
        worker = self.worker()
        self.flaky_update("done")
        self.assertTrue(worker.step())                       # the first job ran, its write failed
        self.assertEqual(self.jobs.get(first)["state"], "running")
        self.assertTrue(worker.step())                       # retried and written, then the next
        self.assertEqual(self.jobs.get(first)["state"], "done")
        self.assertEqual(self.jobs.get(second)["state"], "done")

    def test_inputs_removed_right_after_parse(self):
        job_id = self.submit()
        worker = self.worker()
        seen = {}
        write = jobs_module.write_zip

        def spy(src, dst):
            seen["inputs"] = (self.job_dir(job_id) / "in").exists()
            return write(src, dst)

        with mock.patch.object(jobs_module, "write_zip", spy):
            worker.step()
        self.assertEqual(seen, {"inputs": False})            # gone before the zip is written
        self.assertEqual(self.jobs.get(job_id)["state"], "done")

    def test_full_disk_fails_job_without_partial_zip(self):
        job_id = self.submit()
        real = zipfile.ZipFile.write

        def full(self_, *args, **kw):
            real(self_, *args, **kw)
            raise OSError(28, "No space left on device")

        with mock.patch.object(zipfile.ZipFile, "write", full):
            self.worker().step()
        failed = self.jobs.get(job_id)
        self.assertEqual((failed["state"], failed["error"]), ("failed", "result_failed"))
        self.assertEqual(failed["message"], MESSAGES["result_failed"])
        self.assertNotIn("No space left", json.dumps(failed))
        self.assertFalse(self.job_dir(job_id).exists())       # no result.zip, no result.zip.tmp
        self.assertIsNone(self.jobs.result_path(job_id))

    def test_zip_is_written_to_temp_and_renamed(self):
        src, dst = self.tmp / "out", self.tmp / "r" / "result.zip"
        (src / "а").mkdir(parents=True)
        (src / "а" / "document.md").write_text("x", encoding="utf-8")
        dst.parent.mkdir()
        with mock.patch.object(jobs_module.os, "replace", wraps=jobs_module.os.replace) as rep:
            jobs_module.write_zip(src, dst)
        rep.assert_called_once_with(dst.with_name("result.zip.tmp"), dst)
        self.assertEqual(sorted(p.name for p in dst.parent.iterdir()), ["result.zip"])

    def test_restart_requeues_once_then_fails(self):
        job_id = self.submit()
        for attempt, state in ((1, "queued"), (2, "failed")):
            self.assertEqual(self.jobs.claim(job_id, {"wait_s": 0}), True)
            (self.job_dir(job_id) / "out" / "договор").mkdir(parents=True)  # half-made result
            self.jobs.close()                                 # the process dies mid-job
            self.jobs = Jobs(self.tmp / "data", result_hours=24, max_queue=5)
            self.jobs.recover()
            job = self.jobs.get(job_id)
            self.assertEqual((job["state"], job["attempts"]), (state, attempt))
        self.assertEqual(self.jobs.get(job_id)["error"], "restarted")
        self.assertFalse(self.job_dir(job_id).exists())
        self.assertEqual(self.jobs.list(states=["running"]), [])

    def test_requeued_job_keeps_inputs_and_drops_tails(self):
        job_id = self.submit()
        self.jobs.claim(job_id, {})
        for tail in ("work", "out"):
            (self.job_dir(job_id) / tail).mkdir()
        self.jobs.close()
        self.jobs = Jobs(self.tmp / "data", result_hours=24, max_queue=5)
        self.jobs.recover()
        self.assertEqual(sorted(p.name for p in self.job_dir(job_id).iterdir()), ["in"])
        self.assertTrue(self.worker().step())                 # and it runs to the end
        self.assertEqual(self.jobs.get(job_id)["state"], "done")

    def test_restart_after_parse_without_inputs(self):
        lost, zipped = self.submit("а.pdf"), self.submit("б.pdf")
        for job_id in (lost, zipped):
            self.jobs.claim(job_id, {})
            shutil.rmtree(self.job_dir(job_id) / "in")        # inputs go right after the parse
        (self.job_dir(zipped) / "result.zip").write_bytes(b"PK")  # renamed, state not yet written
        self.jobs.close()
        self.jobs = Jobs(self.tmp / "data", result_hours=24, max_queue=5)
        self.jobs.recover()
        self.assertEqual((self.jobs.get(lost)["state"], self.jobs.get(lost)["error"]),
                         ("failed", "restarted"))
        self.assertEqual(self.jobs.get(zipped)["state"], "done")
        self.assertIsNotNone(self.jobs.result_path(zipped))

    def test_recover_leaves_own_running_job(self):
        job_id = self.submit()
        self.jobs.claim(job_id, {})
        self.jobs.recover()                                   # this process's worker holds it
        self.assertEqual(self.jobs.get(job_id)["state"], "running")

    def test_two_handlers_never_take_one_job(self):
        job_id = self.submit()
        other = Jobs(self.tmp / "data", result_hours=24, max_queue=5)
        self.addCleanup(other.close)
        self.assertTrue(self.jobs.claim(job_id, {}))
        self.assertFalse(other.claim(job_id, {}))

    def test_finish_by_lost_owner_is_refused(self):
        job_id = self.submit()
        self.jobs.claim(job_id, {})
        other = Jobs(self.tmp / "data", result_hours=24, max_queue=5)
        self.addCleanup(other.close)
        other.recover()                                       # took it for a dead one: queued
        self.assertFalse(self.jobs.finish(job_id, [], {}))    # the old worker cannot mark it done
        self.assertEqual(other.get(job_id)["state"], "queued")

    def test_busy_gpu_keeps_job_queued_and_deletable(self):
        job_id = self.submit()
        worker = self.worker(gpu=lambda gpus, min_free_mib: None, gpu_wait=3600)
        self.assertFalse(worker.step())
        self.assertEqual(self.jobs.get(job_id)["state"], "queued")
        self.assertEqual(self.jobs.delete(job_id), "deleted")
        self.assertFalse(worker.step())                       # nothing left to do
        self.assertEqual(self.parse.calls, [])

    def test_no_free_gpu_past_wait_fails(self):
        job_id = self.submit()
        worker = self.worker(gpu=lambda gpus, min_free_mib: None, gpu_wait=3600)
        self.assertFalse(worker.step())                       # the wait starts at the first check
        self.jobs._update(job_id, {"gpu_since": time.time() - 7200}, "state = 'queued'")
        self.assertTrue(worker.step())                        # no clock race: the start is moved back
        job = self.jobs.get(job_id)
        self.assertEqual((job["state"], job["error"]), ("failed", "no_free_gpu"))
        self.assertGreaterEqual(job["steps"]["wait_s"], 0)
        self.assertFalse(self.job_dir(job_id).exists())

    def accepted(self, job_id, ago):
        """As if the job had been accepted a timedelta ago: its created is moved back."""
        created = jobs_module.iso(jobs_module.now() - ago)
        self.jobs._update(job_id, {"created": created}, "state = 'queued'")

    def test_wait_s_is_the_time_from_created_to_started(self):
        job_id = self.submit()
        self.accepted(job_id, timedelta(seconds=120))        # two minutes behind other jobs
        self.assertTrue(self.worker().step())
        job = self.jobs.get(job_id)
        self.assertEqual(job["state"], "done")
        self.assertAlmostEqual(job["steps"]["wait_s"], 120, delta=5)  # the queue, not the last check

    def test_gpu_wait_limit_is_not_extended_by_the_time_in_queue(self):
        job_id = self.submit()
        self.accepted(job_id, timedelta(hours=8))            # far past RENTGEN_GPU_WAIT already
        worker = self.worker(gpu=lambda gpus, min_free_mib: None, gpu_wait=3600)
        self.assertFalse(worker.step())                      # its GPU wait began at this check
        self.assertEqual(self.jobs.get(job_id)["state"], "queued")

    def test_no_free_gpu_wait_s_is_the_time_in_queue(self):
        job_id = self.submit()
        self.accepted(job_id, timedelta(hours=8))
        worker = self.worker(gpu=lambda gpus, min_free_mib: None, gpu_wait=3600)
        self.assertFalse(worker.step())                      # the wait starts at the first check
        self.jobs._update(job_id, {"gpu_since": time.time() - 7200}, "state = 'queued'")
        self.assertTrue(worker.step())                       # past RENTGEN_GPU_WAIT: failed
        job = self.jobs.get(job_id)
        self.assertEqual((job["state"], job["error"]), ("failed", "no_free_gpu"))
        self.assertAlmostEqual(job["steps"]["wait_s"], 8 * 3600, delta=5)  # to the failure

    def test_gpu_check_error_waits(self):
        job_id = self.submit()

        def broken(gpus, min_free_mib):
            raise RuntimeError("nvidia-smi unavailable: FileNotFoundError")

        self.assertFalse(self.worker(gpu=broken).step())
        self.assertEqual(self.jobs.get(job_id)["state"], "queued")
        self.assertIn("gpu_check_failed", [e["event"] for e in self.logs()])

    def test_gpu_and_settings_reach_mineru(self):
        self.submit(tier="basic")
        self.worker(gpu=lambda gpus, min_free_mib: 3, job_timeout=600).step()
        call = self.parse.calls[0]
        self.assertEqual((call["tier"], call["gpu"]), ("basic", 3))
        self.assertTrue(0 < call["timeout"] <= 600)          # what is left of the job's time

    def test_job_timeout_fails(self):
        job_id = self.submit()
        self.worker(parse=FakeMinerU(hold=0.05), job_timeout=0.01).step()
        job = self.jobs.get(job_id)
        self.assertEqual((job["state"], job["error"]), ("failed", "timeout"))
        self.assertFalse(self.job_dir(job_id).exists())
        self.assertEqual(job["message"], MESSAGES["timeout"])

    def fake_clock(self):
        """jobs.time with a monotonic clock the test moves by hand."""
        clock = [1000.0]
        fake = types.SimpleNamespace(time=time.time, monotonic=lambda: clock[0])
        mock.patch.object(jobs_module, "time", fake).start()
        return clock

    def test_mineru_killed_at_its_limit_is_timeout(self):
        job_id = self.submit()
        clock = self.fake_clock()

        def killed(paths, out_dir, tier, gpu, timeout, on_line=None):
            clock[0] += timeout
            raise RuntimeError(f"MinerU timed out after {timeout} s")

        self.worker(parse=killed).step()
        job = self.jobs.get(job_id)
        self.assertEqual((job["state"], job["error"]), ("failed", "timeout"))
        self.assertIn("mineru_s", job["steps"])

    @unittest.skipUnless(ezdxf, "ezdxf is in the service group")  # without it core fails on the import, before dwg2dxf
    def test_dwg2dxf_killed_at_its_limit_is_timeout_with_a_fractional_rest(self):
        job_id = self.jobs.submit("proj", [self.src("план.dwg", b"AC1027")])
        clock = self.fake_clock()

        def killed(path, folder, timeout):
            clock[0] += timeout  # the limit is whole seconds, the job's rest is 10.4
            raise RuntimeError(f"dwg2dxf timed out after {timeout} s")

        worker = self.worker(job_timeout=10.4, light=True)
        worker.engines.dwg_to_dxf = killed
        worker.step()
        job = self.jobs.get(job_id)
        self.assertEqual((job["state"], job["error"]), ("failed", "timeout"))

    def test_disk_full_after_the_deadline_is_not_timeout(self):
        job_id = self.submit()
        clock = self.fake_clock()

        def late_and_full(src, dst):
            clock[0] += 10 ** 6                               # far past RENTGEN_JOB_TIMEOUT
            raise OSError(28, "No space left on device")

        with mock.patch.object(jobs_module, "write_zip", late_and_full):
            self.worker().step()
        job = self.jobs.get(job_id)
        self.assertEqual((job["state"], job["error"]), ("failed", "result_failed"))

    def test_text_ocr_picks_reader(self):
        class VL:
            def read(self, crops, done=None):
                return {}

        vl = VL()
        for text_ocr, want in (("paddle-vl", vl.read), ("rapidocr", None)):
            with self.subTest(text_ocr=text_ocr):
                self.submit(text_ocr=text_ocr)
                with mock.patch.object(jobs_module.core, "rentgen", wraps=core.rentgen) as run:
                    self.worker(vl=vl).step()
                self.assertEqual(run.call_args.args[3], want)

    def test_logs_have_no_file_names_or_text(self):
        name = "секретный договор.pdf"
        self.jobs.submit("proj", [self.src(name)])
        self.worker().step()
        self.jobs.submit("proj", [self.src(name)])
        self.worker(parse=FakeMinerU(fail=RuntimeError("Пункт 1"))).step()
        out = self.stdout.getvalue()
        for secret in ("секретный", "Пункт 1"):
            self.assertNotIn(secret, out)
        events = [e["event"] for e in self.logs()]
        self.assertIn("job_done", events)
        self.assertIn("job_failed", events)
        done = next(e for e in self.logs() if e["event"] == "job_done")
        self.assertEqual((done["client"], done["pages"]), ("proj", 1))
        self.assertIn("duration_ms", done)

    def test_submit_checks(self):
        for names in (["a.exe"], ["a.doc", "a.docx"], ["../a.doc"], ["a\\b.doc"], ["a\x01.doc"],
                      [".."], []):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.jobs.submit("proj", [(n, self.src(f"u{i}.doc")[1]) for i, n in enumerate(names)])
        self.assertEqual(list((self.tmp / "data" / "jobs").iterdir()), [])  # nothing left behind
        with self.assertRaises(ValueError):
            self.submit(tier="huge")
        for _ in range(5):
            self.submit()
        with self.assertRaises(QueueFull):
            self.submit()

    def test_delete_running_is_refused(self):
        job_id = self.submit()
        self.jobs.claim(job_id, {})
        with self.assertRaises(JobRunning):
            self.jobs.delete(job_id)
        self.assertIsNone(self.jobs.delete("0" * 32))

    def test_list_and_positions(self):
        a, b, c = self.submit(), self.submit(), self.submit()
        self.jobs.claim(a, {})
        listed = {j["id"]: j for j in self.jobs.list()}
        self.assertEqual([listed[i]["position"] for i in (a, b, c)], [None, 1, 2])
        self.assertEqual([j["id"] for j in self.jobs.list(states=["queued"])], [b, c])
        self.assertEqual(self.jobs.list(client="other"), [])

    def test_position_counts_only_the_queue_of_the_jobs_lane(self):
        scan, plan, second, doc = (self.submit("скан.pdf"), self.submit("план.dxf"),
                                   self.submit("а.pdf", "б.dxf"), self.submit("смета.doc"))
        got = {i: self.jobs.get(i) for i in (scan, plan, second, doc)}
        self.assertEqual([(got[i]["lane"], got[i]["position"]) for i in (scan, plan, second, doc)],
                         [("heavy", 1), ("light", 1), ("heavy", 2), ("light", 2)])  # a mixed job is heavy
        listed = {j["id"]: j for j in self.jobs.list()}
        self.assertEqual([(listed[i]["lane"], listed[i]["position"]) for i in (scan, plan, second, doc)],
                         [("heavy", 1), ("light", 1), ("heavy", 2), ("light", 2)])  # the same in the list
        self.jobs.claim(scan, {})
        self.assertEqual([self.jobs.get(i)["position"] for i in (scan, second, plan)], [None, 1, 1])

    def test_lanes_tell_which_lane_has_a_running_job(self):
        scan, plan = self.submit("скан.pdf"), self.submit("план.dxf")
        self.assertEqual(self.jobs.lanes(), {"heavy": False, "light": False})  # queued is not busy
        self.jobs.claim(plan, {})
        self.assertEqual(self.jobs.lanes(), {"heavy": False, "light": True})
        self.jobs.claim(scan, {})
        self.assertEqual(self.jobs.lanes(), {"heavy": True, "light": True})

    def test_sweep_removes_orphans(self):
        job_id = self.submit()
        orphan, young = (self.tmp / "data" / "jobs" / (c * 32) for c in "fe")
        orphan.mkdir()
        young.mkdir()                                         # may be a submit under way
        hour_ago = time.time() - 3700
        os.utime(orphan, (hour_ago, hour_ago))
        self.jobs.sweep()
        self.assertFalse(orphan.exists())
        self.assertTrue(young.exists())
        self.assertTrue((self.job_dir(job_id) / "in" / "f0.pdf").exists())

    # --- progress of a running job ------------------------------------------------------

    def raw_progress(self, job_id):
        return self.jobs._all("SELECT progress FROM jobs WHERE id = ?", job_id)[0][0]

    def test_a_database_without_the_progress_column_is_migrated(self):
        data = self.tmp / "old"
        data.mkdir()
        db = sqlite3.connect(data / "jobs.sqlite")
        old = re.sub(r"\n\s+(box|progress) TEXT,[^\n]*", "", jobs_module.SCHEMA)  # before box and progress
        self.assertNotIn("progress", old)
        db.execute(old)
        db.execute("INSERT INTO jobs (id, client, state, tier, text_ocr, files, created)"
                   " VALUES ('b' || hex(randomblob(15)), 'proj', 'done', 'basic', 'rapidocr', '[]', '2026-01-01T00:00:00Z')")
        db.commit()
        db.close()
        jobs = Jobs(data)
        self.addCleanup(jobs.close)
        (job,) = jobs.list()
        self.assertEqual((job["box"], job["progress"]), (None, None))
        Jobs(data).close()  # a second open: the columns are there, no second ALTER

    def test_progress_is_written_only_for_an_own_running_job(self):
        job_id = self.submit()
        self.assertFalse(self.jobs.progress(job_id, {"stage": "mineru"}))  # still queued
        self.assertIsNone(self.jobs.get(job_id)["progress"])
        self.assertTrue(self.jobs.claim(job_id, {}))
        self.assertTrue(self.jobs.progress(job_id, {"stage": "mineru", "pages": 3}))
        shown = self.jobs.get(job_id)["progress"]
        self.assertEqual({k: shown[k] for k in ("stage", "pages")}, {"stage": "mineru", "pages": 3})
        self.assertRegex(shown["at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")  # UTC, whole seconds
        other = Jobs(self.tmp / "data")
        self.addCleanup(other.close)
        self.assertFalse(other.progress(job_id, {"stage": "merge"}))  # another owner's job
        self.assertEqual(self.jobs.get(job_id)["progress"]["stage"], "mineru")

    def test_progress_is_shown_only_while_running(self):
        job_id = self.submit()
        self.jobs._update(job_id, {"progress": '{"stage": "merge"}'}, "1")  # a tail of an old row
        self.assertIsNone(self.jobs.get(job_id)["progress"])  # queued: none shown

    def test_progress_is_cleared_by_claim_finish_and_fail(self):
        first, second = self.submit("а.pdf"), self.submit("б.pdf")
        self.jobs._update(first, {"progress": '{"stage": "merge"}'}, "1")
        self.assertTrue(self.jobs.claim(first, {}))
        self.assertIsNone(self.raw_progress(first))  # a new run starts from nothing
        self.assertTrue(self.jobs.progress(first, {"stage": "merge"}))
        self.assertTrue(self.jobs.finish(first, [], {}))
        self.assertIsNone(self.raw_progress(first))
        self.assertTrue(self.jobs.claim(second, {}))
        self.assertTrue(self.jobs.progress(second, {"stage": "blocks"}))
        self.assertTrue(self.jobs.fail(second, "parse_failed", MESSAGES["parse_failed"], {}))
        self.assertIsNone(self.raw_progress(second))

    def test_progress_is_cleared_by_recover_in_every_outcome(self):
        again, lost, done = self.submit("а.pdf"), self.submit("б.pdf"), self.submit("в.pdf")
        for job_id in (again, lost, done):
            self.assertTrue(self.jobs.claim(job_id, {}))
            self.assertTrue(self.jobs.progress(job_id, {"stage": "mineru"}))
        shutil.rmtree(self.job_dir(lost) / "in")                       # -> failed
        (self.job_dir(done) / "result.zip").write_bytes(b"zip")        # -> done
        restarted = Jobs(self.tmp / "data")
        self.addCleanup(restarted.close)
        restarted.recover()
        self.assertEqual([restarted.get(i)["state"] for i in (again, lost, done)],
                         ["queued", "failed", "done"])
        self.assertEqual([self.raw_progress(i) for i in (again, lost, done)], [None, None, None])

    def test_progress_writes_at_most_every_two_seconds_but_a_new_stage_or_file_at_once(self):
        written, clock = [], [100.0]
        fake = types.SimpleNamespace(progress=lambda job_id, data: written.append(data) or True)
        track = jobs_module.Throttle(fake, "j", clock=lambda: clock[0])
        steps = [(0, {"stage": "mineru", "pages": 3}),            # the first: written
                 (1, {"stage": "blocks", "blocks_done": 1}),      # a new stage: at once
                 (1.5, {"stage": "blocks", "blocks_done": 2}),    # too soon
                 (3.1, {"stage": "blocks", "blocks_done": 3}),    # 2 s since the last write
                 (3.2, {"stage": "merge", "file": 1, "page": 1}),
                 (3.3, {"stage": "merge", "file": 1, "page": 2}),  # too soon
                 (3.4, {"stage": "merge", "file": 2, "page": 1}),  # a new file: at once
                 (3.5, {"stage": "mineru", "file": 2}),            # MinerU: the next file
                 (3.6, {"stage": "mineru", "file": 2, "page": 1, "pages": 9}),  # its pages: at once
                 (3.7, {"stage": "mineru", "file": 2, "page": 65, "pages": 9})]  # too soon
        for at, data in steps:
            clock[0] = 100.0 + at
            track(data)
        self.assertEqual(written, [steps[i][1] for i in (0, 1, 3, 4, 6, 7, 8)])
        self.assertEqual(jobs_module.PROGRESS_S, 2)

    def test_a_failing_progress_write_never_raises_and_is_logged_once(self):
        calls = []

        def broken(job_id, data):
            calls.append(data)
            raise sqlite3.OperationalError("database is locked")
        track = jobs_module.Throttle(types.SimpleNamespace(progress=broken), "j", clock=lambda: 0)
        threads = [threading.Thread(target=track, args=({"stage": "blocks", "file": i},))
                   for i in range(8)]  # as the Ollama pool calls it
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        track({"stage": "merge"})
        self.assertEqual(len(calls), 1)  # after the first failure the job writes no more
        failed = [e for e in self.logs() if e["event"] == "progress_failed"]
        self.assertEqual(failed, [{"ts": failed[0]["ts"], "event": "progress_failed", "job": "j",
                                   "error": "OperationalError"}])

    def test_a_call_waiting_on_the_lock_sees_the_failure_and_does_not_write(self):
        calls = []

        class Lock:  # the next call comes right as the failed write lets the lock go
            def __init__(self):
                self.inner, self.next = threading.Lock(), None

            def __enter__(self):
                self.inner.acquire()

            def __exit__(self, *exc):
                self.inner.release()
                follow, self.next = self.next, None
                if follow:
                    follow()

        def broken(job_id, data):
            calls.append(data)
            lock.next = lambda: track({"stage": "blocks", "file": 2})
            raise sqlite3.OperationalError("database is locked")
        track = jobs_module.Throttle(types.SimpleNamespace(progress=broken), "j", clock=lambda: 0)
        track._lock = lock = Lock()
        track({"stage": "blocks", "file": 1})
        self.assertEqual(len(calls), 1)  # the waiting call found the job already broken
        self.assertEqual([e["event"] for e in self.logs()].count("progress_failed"), 1)

    def test_progress_after_finish_or_fail_changes_nothing(self):
        done, failed = self.submit("а.pdf"), self.submit("б.pdf")
        for job_id in (done, failed):
            self.assertTrue(self.jobs.claim(job_id, {}))
        self.assertTrue(self.jobs.finish(done, [], {}))
        self.assertTrue(self.jobs.fail(failed, "parse_failed", MESSAGES["parse_failed"], {}))
        for job_id in (done, failed):
            self.assertFalse(self.jobs.progress(job_id, {"stage": "merge"}))  # a late write
            self.assertIsNone(self.raw_progress(job_id))
            self.assertIsNone(self.jobs.get(job_id)["progress"])

    def test_the_worker_writes_progress_while_mineru_runs_and_clears_it_at_the_end(self):
        job_id = self.submit()
        seen = []
        worker = self.worker()
        parse = self.parse

        def watch(*args, **kw):
            seen.append(self.jobs.get(job_id)["progress"])
            return parse(*args, **kw)

        worker.engines.parse = watch
        self.assertTrue(worker.step())
        self.assertEqual({k: seen[0].get(k) for k in ("stage", "files", "pages")},
                         {"stage": "mineru", "files": 1, "pages": 1})  # PDF pages counted before MinerU
        self.assertIn("at", seen[0])
        self.assertNotIn("progress", json.dumps(self.logs()))  # progress is not logged
        self.assertIsNone(self.raw_progress(job_id))
        self.assertEqual(self.jobs.get(job_id)["state"], "done")

    def test_mineru_output_tells_file_name_and_page_through_the_same_progress(self):
        job_id = self.submit("а.pdf", "б.pdf")
        seen = []
        worker = self.worker()
        parse = self.parse

        def talk(paths, out_dir, tier, gpu, timeout, on_line=None):
            on_line("12:00:01 | INFO | mineru.backend.analysis.pdf.window:_log_processing_window:116"
                    " - Hybrid processing window 1/1: pages 1-1/1 (1 pages)")
            seen.append(self.jobs.get(job_id)["progress"])
            on_line("12:00:02 | INFO | mineru.backend.analyze:_log_infer_performance:26"
                    " - model_list infer finished, file_suffix=pdf, pages=1, cost=1.0s")
            seen.append(self.jobs.get(job_id)["progress"])
            return parse(paths, out_dir, tier, gpu, timeout, on_line=on_line)

        worker.engines.parse = talk
        self.assertTrue(worker.step())
        self.assertEqual([{k: v for k, v in s.items() if k != "at"} for s in seen], [
            {"stage": "mineru", "file": 1, "files": 2, "name": "а.pdf", "page": 1, "pages": 1},
            {"stage": "mineru", "file": 2, "files": 2, "name": "б.pdf"}])  # real names, not f0.pdf
        self.assertEqual(self.jobs.get(job_id)["state"], "done")

    def test_a_database_failing_on_progress_does_not_fail_the_job(self):
        job_id = self.submit()
        with mock.patch.object(self.jobs, "progress", side_effect=sqlite3.OperationalError("disk I/O error")):
            self.assertTrue(self.worker().step())
        self.assertEqual(self.jobs.get(job_id)["state"], "done")
        self.assertEqual([e["event"] for e in self.logs()].count("progress_failed"), 1)


if __name__ == "__main__":
    unittest.main()
