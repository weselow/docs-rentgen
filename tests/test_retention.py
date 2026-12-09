"""Retention of service results and stale job folders."""
from __future__ import annotations

import os
import tempfile
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from docs_rentgen.service import retention
from docs_rentgen.service import jobs as jobs_module
from docs_rentgen.service.api import Settings
from docs_rentgen.service.jobs import Jobs, iso


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)
        self.settings = Settings(keys={}, data=self.data, result_hours=24, history_days=30)
        self.jobs = Jobs(self.data)
        self.addCleanup(self.jobs.close)
        self.at = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)

    def job(self, until, state="done"):
        job_id = self.jobs.submit("test", [("scan.pdf", b"file")])
        self.jobs._update(job_id, {"state": state, "result_until": iso(until),
                                   "finished": iso(until - timedelta(hours=24))}, "1 = 1")
        (self.jobs.dir(job_id) / "result.zip").write_bytes(b"zip")
        return job_id

    def test_expired_uses_result_until_in_utc(self):
        for until, expected in ((iso(self.at - timedelta(seconds=1)), True),
                                (iso(self.at), True),
                                (iso(self.at + timedelta(seconds=1)), False),
                                (None, False), ("", False)):
            with self.subTest(until=until):
                self.assertEqual(retention.expired({"result_until": until}, self.at), expected)

    def test_old_result_is_deleted_but_record_remains(self):
        old = self.job(self.at - timedelta(seconds=1))
        fresh = self.job(self.at + timedelta(seconds=1))
        retention.clean(self.settings, self.jobs, self.at)
        self.assertEqual(self.jobs.get(old)["state"], "deleted")
        self.assertFalse(self.jobs.dir(old).exists())
        self.assertEqual(self.jobs.get(fresh)["state"], "done")
        self.assertTrue((self.jobs.dir(fresh) / "result.zip").exists())
        self.assertIn(old, [row["id"] for row in self.jobs.list()])

    def test_running_job_is_never_deleted(self):
        running = self.job(self.at - timedelta(days=1), "running")
        retention.clean(self.settings, self.jobs, self.at)
        self.assertEqual(self.jobs.get(running)["state"], "running")
        self.assertTrue(self.jobs.dir(running).exists())

    def test_failed_job_expires_at_deadline(self):
        failed = self.job(self.at, "failed")
        retention.clean(self.settings, self.jobs, self.at)
        self.assertEqual(self.jobs.get(failed)["state"], "deleted")

    def test_old_deleted_record_is_purged_after_history_days(self):
        old = self.job(self.at - timedelta(days=40))
        recent = self.job(self.at - timedelta(days=1))
        self.jobs.delete(old)
        self.jobs.delete(recent)
        self.jobs._update(old, {"deleted": iso(self.at - timedelta(days=31))}, "1 = 1")
        self.jobs._update(recent, {"deleted": iso(self.at - timedelta(days=29))}, "1 = 1")
        retention.clean(self.settings, self.jobs, self.at)
        self.assertIsNone(self.jobs.get(old))
        self.assertIsNotNone(self.jobs.get(recent))

    def test_start_removes_orphan_folder(self):
        orphan = self.jobs.root / "orphan"
        orphan.mkdir()
        (orphan / "tail").write_bytes(b"x")
        with mock.patch.object(retention.threading, "Thread"):
            self.assertIsNone(retention.start(self.settings, self.jobs))
        self.assertFalse(orphan.exists())

    def test_orphan_of_this_very_moment_is_removed_at_start(self):
        # a stamp whose float seconds round up past the clock's float: an age of -0.2 µs kept the
        # folder on Windows, where a new folder and the clock often share one 100 ns tick
        stamp = 1_796_000_000_000_000_600
        orphan = self.jobs.root / "orphan"
        orphan.mkdir()
        os.utime(orphan, ns=(stamp, stamp))
        clock = types.SimpleNamespace(time=lambda: stamp / 1e9, time_ns=lambda: stamp)
        with mock.patch.object(jobs_module, "time", clock):
            self.jobs.sweep(min_age_s=0)
        self.assertFalse(orphan.exists())  # age 0 is old enough for min_age_s=0

    def test_one_failed_delete_is_logged_and_next_is_removed(self):
        first = self.job(self.at - timedelta(hours=2))
        second = self.job(self.at - timedelta(hours=1))
        original = self.jobs.delete

        def fail_one(job_id):
            if job_id == first:
                raise OSError("synthetic failure")
            return original(job_id)

        with mock.patch.object(self.jobs, "delete", side_effect=fail_one), \
                mock.patch.object(retention, "log") as logged:
            retention.clean(self.settings, self.jobs, self.at)
        self.assertEqual(self.jobs.get(second)["state"], "deleted")
        self.assertEqual(self.jobs.get(first)["state"], "done")
        self.assertTrue(any(call.args[0] == "retention_failed" for call in logged.call_args_list))

    def test_file_removal_failure_does_not_stop_other_results(self):
        first = self.job(self.at - timedelta(hours=2))
        second = self.job(self.at - timedelta(hours=1))
        original = jobs_module.shutil.rmtree

        def fail_one(path, *args, **kwargs):
            if Path(path) == self.jobs.dir(first):
                raise OSError("synthetic failure")
            return original(path, *args, **kwargs)

        with mock.patch.object(jobs_module.shutil, "rmtree", side_effect=fail_one), \
                mock.patch.object(jobs_module, "log") as logged:
            retention.clean(self.settings, self.jobs, self.at)
        self.assertTrue(self.jobs.dir(first).exists())
        self.assertFalse(self.jobs.dir(second).exists())
        self.assertEqual(self.jobs.get(first)["state"], "deleted")
        self.assertTrue(any(call.args[0] == "drop_failed" for call in logged.call_args_list))


if __name__ == "__main__":
    unittest.main()
