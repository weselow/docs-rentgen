"""Tests of deploy/deploy.sh: a real git (a temporary origin and a clone), fake docker and curl.

The fakes write every call to a file and answer from files in a control folder, so the
script runs the whole way without Docker, GitHub or a service. On Windows the tests are skipped
(no flock, no POSIX shell); GitHub runs them on Linux.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "deploy.sh"

# The fakes answer from files in $CTL; every call is appended to $CTL/calls.
FAKE_DOCKER = """#!/bin/sh
echo "docker $*" >> "$CTL/calls"
case "$1" in
  compose)
    case "$2" in
      build) echo "$RENTGEN_VERSION" > "$CTL/built_version"; [ ! -e "$CTL/build_fails" ] || exit 1 ;;
      up) touch "$CTL/up_done" ;;
      ps) echo container1 ;;
    esac ;;
  inspect) echo sha256:oldimage ;;
  image)
    case "$*" in
      *:previous*) [ ! -e "$CTL/no_previous" ] || exit 1 ;;
      *) cat "$CTL/built_id" 2>/dev/null || echo sha256:newimage ;;
    esac ;;
esac
exit 0
"""
FAKE_CURL = """#!/bin/sh
for url; do :; done  # the address is the last argument
echo "curl $url" >> "$CTL/calls"
case "$url" in
  */check-runs*) [ -e "$CTL/checks.json" ] || exit 22; cat "$CTL/checks.json" ;;
  */health)
    if [ -e "$CTL/up_done" ]; then file=health_after; else file=health_before; fi
    [ -e "$CTL/$file" ] || exit 7
    cat "$CTL/$file" ;;
  *) exit 22 ;;
esac
"""


def checks(*runs):
    """The GitHub answer for check-runs: runs are (name, status, conclusion)."""
    return json.dumps({"check_runs": [{"name": n, "status": s, "conclusion": c} for n, s, c in runs]})


GREEN = checks(("tests (3.11)", "completed", "success"), ("tests (3.12)", "completed", "success"))


@unittest.skipUnless(sys.platform != "win32" and shutil.which("bash") and shutil.which("flock")
                     and shutil.which("python3") and shutil.which("git"),
                     "deploy.sh needs a POSIX shell, flock, python3 and git")
class DeployTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.ctl, bin_dir = self.tmp / "ctl", self.tmp / "bin"
        self.ctl.mkdir()
        bin_dir.mkdir()
        for name, text in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        self.env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "CTL": str(self.ctl),
                    "DEPLOY_REPO": "owner/repo", "DEPLOY_POLL": "0", "DEPLOY_HEALTH_WAIT": "0",
                    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
                    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        self.env.pop("RENTGEN_PORT", None)
        self.origin, self.work, self.server = self.tmp / "origin.git", self.tmp / "work", self.tmp / "server"
        self.git(self.tmp, "init", "--bare", "-q", str(self.origin))
        self.git(self.tmp, "init", "-q", str(self.work))
        (self.work / "deploy").mkdir()
        shutil.copy(SCRIPT, self.work / "deploy" / "deploy.sh")
        self.first = self.commit({".gitignore": "/.deploy/\n", "docker-compose.yml": "services: {}\n"}, "first")
        self.git(self.tmp, "clone", "-q", "-b", "production", str(self.origin), str(self.server))
        self.set_state(f"deployed={self.first}\n")  # the service already runs the first commit

    def git(self, cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, env=self.env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self, files, message):
        """A commit on the production branch of origin; returns its hash."""
        for name, text in files.items():
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.git(self.work, "add", "-A")
        self.git(self.work, "commit", "-q", "-m", message)
        self.git(self.work, "push", "-q", str(self.origin), "HEAD:refs/heads/production")
        return self.git(self.work, "rev-parse", "HEAD")

    def code_commit(self):
        path = self.work / "src" / "x.py"
        before = path.read_text() if path.exists() else ""
        return self.commit({"src/x.py": before + "# change\n"}, "code")

    def set_state(self, text):
        (self.server / ".deploy").mkdir(exist_ok=True)
        (self.server / ".deploy" / "state").write_text(text)

    def state(self):
        return (self.server / ".deploy" / "state").read_text()

    def control(self, name, text):
        (self.ctl / name).write_text(text)

    def health(self, version, busy=False):
        return json.dumps({"status": "ok", "vl": "ready", "gpu": "ok", "version": version, "busy": busy})

    def calls(self):
        path = self.ctl / "calls"
        return path.read_text().splitlines() if path.exists() else []

    def docker_calls(self):
        return [c for c in self.calls() if c.startswith("docker ")]

    def run_deploy(self):
        return subprocess.run(["bash", str(self.server / "deploy" / "deploy.sh")], env=self.env,
                              capture_output=True, text=True)

    def test_nothing_new_does_nothing(self):
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")  # a quiet run every three minutes
        self.assertEqual(self.calls(), [])  # no GitHub, no docker

    def test_only_documents_change_is_remembered_without_a_build(self):
        new = self.commit({"docs/a.md": "x", "README.md": "y", "tests/test_a.py": "z", "sub/NOTES.md": "n"}, "docs")
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0)
        self.assertIn("only documents", result.stdout)
        self.assertEqual(self.docker_calls(), [])
        self.assertIn(f"deployed={new}", self.state())
        self.assertEqual(self.git(self.server, "rev-parse", "HEAD"), new)  # the clone follows

    def test_a_code_change_next_to_documents_is_not_skipped(self):
        self.commit({"docs/a.md": "x", "src/y.py": "y"}, "mixed")
        result = self.run_deploy()
        self.assertNotIn("only documents", result.stdout)  # it went on to the tests check
        self.assertIn("wait", result.stdout)

    def test_tests_not_ready_waits_for_the_next_run(self):
        new = self.code_commit()
        for body in (None,  # GitHub knows no runs: the file is absent, the fake curl fails
                     checks(),  # no runs yet
                     checks(("tests (3.11)", "completed", "success"), ("tests (3.12)", "in_progress", None)),
                     checks(("lint", "completed", "success"))):  # other jobs do not count as tests
            with self.subTest(body=body):
                if body is not None:
                    self.control("checks.json", body)
                result = self.run_deploy()
                self.assertEqual(result.returncode, 0)
                self.assertIn("wait", result.stdout)
                self.assertEqual(self.docker_calls(), [])
                self.assertNotIn(f"failed={new}", self.state())
                self.assertIn(f"deployed={self.first}", self.state())

    def test_failed_tests_skip_the_commit_for_good(self):
        new = self.code_commit()
        self.control("checks.json", checks(("tests (3.11)", "completed", "success"),
                                           ("tests (3.12)", "completed", "failure")))
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0)
        self.assertIn("failed", result.stdout)
        self.assertIn(f"failed={new}", self.state())
        self.assertEqual(self.docker_calls(), [])
        self.control("checks.json", GREEN)  # even green later: the commit is not asked again
        (self.ctl / "calls").unlink()
        self.run_deploy()
        self.assertEqual(self.calls(), [])

    def test_a_running_job_postpones_the_replacement(self):
        new = self.code_commit()
        self.control("checks.json", GREEN)
        self.control("health_before", self.health(self.first, busy=True))
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0)
        self.assertIn("wait: a job is running", result.stdout)
        self.assertIn("docker compose build rentgen", self.docker_calls())  # built, so the next run is quick
        self.assertFalse([c for c in self.docker_calls() if " up " in c])
        self.assertIn(f"deployed={self.first}", self.state())
        self.assertNotIn(f"failed={new}", self.state())

    def test_deploy_builds_tags_the_running_image_and_starts_the_new_one(self):
        new = self.code_commit()
        self.control("checks.json", GREEN)
        self.control("health_before", self.health(self.first))
        self.control("health_after", self.health(new))
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("deployed", result.stdout)
        self.assertNotIn(str(self.origin), result.stdout)  # no address in the journal
        self.assertEqual((self.ctl / "built_version").read_text().strip(), new)  # the commit is the version
        docker = self.docker_calls()
        tag, up = "docker tag sha256:oldimage docs-rentgen:previous", "docker compose up -d --no-build rentgen"
        self.assertIn(tag, docker)  # the image of the running container, not of the tag
        self.assertIn(up, docker)
        self.assertLess(docker.index(tag), docker.index(up))
        self.assertIn("curl http://127.0.0.1:8080/health", self.calls())
        self.assertIn(f"deployed={new}", self.state())
        self.assertEqual(self.git(self.server, "rev-parse", "HEAD"), new)

    def test_first_run_without_state_deploys_the_current_commit(self):
        (self.server / ".deploy" / "state").unlink()
        self.control("checks.json", GREEN)  # no /health before: the service is down
        self.control("health_after", self.health(self.first))
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(f"deployed={self.first}", self.state())
        self.assertIn("docker compose up -d --no-build rentgen", self.docker_calls())

    def test_a_port_from_the_environment_is_used(self):
        self.code_commit()
        self.control("checks.json", GREEN)
        self.control("health_before", self.health(self.first))
        self.env["RENTGEN_PORT"] = "9090"
        self.run_deploy()
        self.assertIn("curl http://127.0.0.1:9090/health", self.calls())

    def test_a_foreign_version_in_health_rolls_back(self):
        new = self.code_commit()
        self.control("checks.json", GREEN)
        self.control("health_before", self.health(self.first))
        self.control("health_after", self.health("somebody-else"))
        result = self.run_deploy()
        self.assertNotEqual(result.returncode, 0)  # systemd shows the failure
        self.assertIn("rollback", result.stdout)
        docker = self.docker_calls()
        self.assertIn("docker tag sha256:oldimage docs-rentgen:previous", docker)  # from the container
        self.assertIn("docker tag docs-rentgen:previous docs-rentgen:local", docker)
        self.assertEqual(sum(c.startswith("docker compose up") for c in docker), 2)  # the new, then the old
        self.assertIn(f"failed={new}", self.state())
        self.assertIn(f"deployed={self.first}", self.state())
        self.assertEqual(self.git(self.server, "rev-parse", "HEAD"), self.first)

    def test_a_failed_build_leaves_the_service_alone(self):
        new = self.code_commit()
        self.control("checks.json", GREEN)
        self.control("build_fails", "")
        result = self.run_deploy()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("build", result.stdout)
        self.assertFalse([c for c in self.docker_calls() if " up " in c])
        self.assertIn(f"failed={new}", self.state())
        self.assertEqual(self.git(self.server, "rev-parse", "HEAD"), self.first)

    def test_moving_code_into_docs_is_not_a_documents_only_change(self):
        first = self.code_commit()
        self.set_state(f"deployed={first}\n")
        (self.work / "docs").mkdir()
        self.git(self.work, "mv", "src/x.py", "docs/x.py")  # a rename: the old name is code
        self.commit({}, "move")
        result = self.run_deploy()
        self.assertNotIn("only documents", result.stdout)
        self.assertIn("wait", result.stdout)
        self.assertIn(f"deployed={first}", self.state())

    def test_cancelled_tests_wait_and_are_not_rejected(self):
        new = self.code_commit()
        self.control("checks.json", checks(("tests (3.11)", "completed", "success"),
                                           ("tests (3.12)", "completed", "cancelled")))
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0)
        self.assertIn("wait: tests cancelled, re-run them on GitHub", result.stdout)
        self.assertNotIn(f"failed={new}", self.state())
        self.assertEqual(self.docker_calls(), [])

    def test_a_restart_after_an_interrupted_run_keeps_the_old_previous(self):
        new = self.code_commit()
        self.control("checks.json", GREEN)
        self.control("built_id", "sha256:oldimage")  # the container already runs the fresh build
        self.control("health_before", self.health(new))
        self.control("health_after", self.health(new))
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("docker tag sha256:oldimage docs-rentgen:previous", self.docker_calls())
        self.assertIn(f"deployed={new}", self.state())

    def test_an_interrupted_run_still_rolls_back_to_the_old_previous(self):
        new = self.code_commit()
        self.control("checks.json", GREEN)
        self.control("built_id", "sha256:oldimage")
        self.control("health_before", self.health(new))
        self.control("health_after", self.health("somebody-else"))
        result = self.run_deploy()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("docker tag docs-rentgen:previous docs-rentgen:local", self.docker_calls())
        self.assertIn(f"failed={new}", self.state())

    def test_busy_run_repeated_leaves_previous_alone_until_the_swap(self):
        new = self.code_commit()
        self.control("checks.json", GREEN)
        self.control("health_before", self.health(self.first, busy=True))
        for _ in range(2):
            self.assertIn("wait: a job is running", self.run_deploy().stdout)
        self.assertFalse([c for c in self.docker_calls() if c.startswith("docker tag")])
        self.assertIn(f"deployed={self.first}", self.state())
        self.control("health_before", self.health(self.first))
        self.control("health_after", self.health(new))
        self.assertEqual(self.run_deploy().returncode, 0)
        tags = [c for c in self.docker_calls() if c == "docker tag sha256:oldimage docs-rentgen:previous"]
        self.assertEqual(len(tags), 1)
        self.assertIn(f"deployed={new}", self.state())

    def test_missing_python3_is_named_in_the_journal(self):
        bare = self.tmp / "bare"
        bare.mkdir()
        for tool in ("dirname", "bash"):
            (bare / tool).symlink_to(shutil.which(tool))
        env = {**self.env, "PATH": str(bare)}
        result = subprocess.run([shutil.which("bash"), str(self.server / "deploy" / "deploy.sh")], env=env,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error: python3 not found", result.stdout)


if __name__ == "__main__":
    unittest.main()
