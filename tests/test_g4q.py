"""End-to-end tests: the real queue and the real remote script, with a fake `colab`."""
import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


class Env:
    def __init__(self, tmp):
        self.home, self.fake, self.project = tmp / "home", tmp / "fake", tmp / "my project"
        self.fake.mkdir()
        self.project.mkdir()
        (self.project / "g4q.toml").write_text('script = "train.py"\n')
        self.env = dict(os.environ, G4Q_HOME=str(self.home), FAKE=str(self.fake), G4Q_POLL="0.2",
                        G4Q_MINUTE="0.1", G4Q_TICK="0.2", PYTHONPATH=os.path.join(HERE, "..", "src"),
                        G4Q_COLAB=os.path.join(HERE, "fake_colab.py"))

    def script(self, text, name="train.py"):
        (self.project / name).write_text(textwrap.dedent(text))

    def flag(self, name, value=""):
        (self.fake / name).write_text(str(value))

    def g4q(self, *args, ok=True):
        r = subprocess.run([sys.executable, "-m", "g4q", *map(str, args)], cwd=self.project,
                           env=self.env, capture_output=True, text=True)
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r.stdout + r.stderr

    def job(self, n=1):
        for _ in range(20):
            try:
                return json.loads((self.home / "jobs" / str(n) / "job.json").read_text())
            except (OSError, ValueError):
                time.sleep(0.05)
        raise AssertionError("no job %d" % n)

    def file(self, *parts, n=1):
        return self.home.joinpath("jobs", str(n), *parts)

    def events(self, n=1):
        return self.file("events.log", n=n).read_text()

    def until(self, *states, n=1, seconds=40):
        end = time.time() + seconds
        while time.time() < end:
            job = self.job(n)
            if job["state"] in states:
                if job["state"] in ("COMPLETED", "FAILED", "CANCELLED") and not job.get("ended"):
                    time.sleep(0.05)
                    continue
                return job
            time.sleep(0.05)
        raise AssertionError("job is %s\n%s" % (self.job(n), self.events(n)))

    def until_true(self, check, seconds=20):
        end = time.time() + seconds
        while not check():
            assert time.time() < end, self.events()
            time.sleep(0.05)

    def kill_worker(self):
        out = subprocess.run(["pgrep", "-f", "g4q _worker"], capture_output=True, text=True).stdout
        for pid in out.split():
            try:
                with open("/proc/%s/environ" % pid) as f:
                    mine = "G4Q_HOME=%s\0" % self.home in f.read()
                if mine:
                    os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass

    def gpu_free(self):
        return not (self.fake / "session").exists()


@pytest.fixture
def e(tmp_path):
    env = Env(tmp_path)
    yield env
    env.kill_worker()
    try:
        os.killpg(int((env.fake / "pid").read_text()), signal.SIGKILL)
    except (OSError, ValueError):
        pass


def test_waits_for_a_gpu_then_runs_in_order(e):
    e.flag("deny", 3)
    (e.project / "pkg").mkdir()
    (e.project / "pkg" / "util.py").write_text("X = 'imported'")
    (e.project / ".env").write_text("SECRET=1")
    e.script("""
        import os, sys
        from pkg.util import X
        print(X, sys.argv[1:], os.path.exists(".env"))
        open("outputs/model.txt", "w").write("weights")
    """)
    e.g4q("submit", "train.py", "--epochs", "3")
    e.g4q("submit")
    assert e.until("COMPLETED")["tries"] == 4
    e.until("COMPLETED", n=2)
    assert e.file("outputs", "model.txt").read_text() == "weights"
    log = e.g4q("log", 1)
    assert "imported ['--epochs', '3'] False" in log and "no G4 free" in log
    assert e.job(2)["started"] > e.job(1)["started"]
    assert e.gpu_free()


def test_single_script_with_extra_file(e):
    (e.project / "g4q.toml").unlink()
    (e.project / "data.csv").write_text("1,2")
    (e.project / "other.txt").write_text("not sent")
    e.script("import os; print(sorted(os.listdir('.')))", "one.py")
    e.g4q("submit", "-f", "data.csv", "one.py")
    e.until("COMPLETED")
    assert "['data.csv', 'one.py', 'outputs']" in e.g4q("log", 1)


def test_script_failure_keeps_outputs(e):
    e.script("open('outputs/a', 'w').write('x'); raise SystemExit(3)")
    e.g4q("submit")
    assert "exit code 3" in e.until("FAILED")["note"]
    assert e.file("outputs", "a").exists() and e.gpu_free()


def test_lost_connection_does_not_lose_anything(e):
    e.flag("drop")
    e.script("import time\nfor i in range(15): print('line', i); time.sleep(0.2)")
    e.g4q("submit")
    e.until("RUNNING")
    e.until_true(lambda: "line 1" in e.g4q("log", 1))
    e.flag("offline")
    time.sleep(1.5)
    assert "cannot reach Colab" in e.job()["note"]
    (e.fake / "offline").unlink()
    e.until("COMPLETED")
    out = e.g4q("log", 1)
    assert all("line %d\n" % i in out for i in range(15)) and out.count("line 7\n") == 1


def test_worker_crash_resumes_the_same_job(e):
    e.script("import time\nfor i in range(15): print('line', i); time.sleep(0.2)")
    e.g4q("submit")
    e.until("RUNNING")
    e.kill_worker()
    assert "not running" in e.g4q("list")
    e.g4q("start")
    e.until("COMPLETED")
    assert e.job()["attempt"] == 1 and e.g4q("log", 1).count("line 7\n") == 1


def test_crash_after_getting_a_gpu_never_takes_a_second_one(e):
    e.script("print('hi')")
    e.flag("deny", 10000)
    e.g4q("submit", "--every", "50")
    e.until_true(lambda: e.job()["tries"] == 1)
    e.kill_worker()
    e.flag("session", e.job()["session"])
    e.flag("deny", 0)
    e.g4q("start")
    e.until("COMPLETED")
    assert "SECOND GPU" not in e.events() and "GPU released" in e.events() and e.gpu_free()


def test_session_lost_then_resumes_from_synced_outputs(e):
    e.script("""
        import os, time
        n = int(open("outputs/step").read()) if os.path.exists("outputs/step") else 0
        print("starting at", n, "attempt", os.environ["G4Q_ATTEMPT"])
        while n < 20:
            n += 1
            open("outputs/tmp", "w").write(str(n)); os.replace("outputs/tmp", "outputs/step")
            time.sleep(0.2)
    """)
    e.g4q("submit", "--sync", "0.005", "--retries", "1")
    e.until("RUNNING")
    e.until_true(lambda: e.file("outputs", "step").exists() and int(e.file("outputs", "step").read_text() or 0) >= 3)
    (e.fake / "session").unlink()
    pid = int((e.fake / "pid").read_text())
    subprocess.run(["pkill", "-9", "-P", str(pid)])
    os.kill(pid, signal.SIGKILL)
    e.until("COMPLETED")
    log = e.g4q("log", 1)
    assert "starting at 0 attempt 1" in log and "attempt 2" in log and log.count("starting at 0") == 1
    assert e.file("outputs", "step").read_text() == "20"


def test_session_lost_without_retries_fails_but_keeps_last_copy(e):
    e.script("import time\nopen('outputs/a','w').write('x')\ntime.sleep(60)")
    e.g4q("submit", "--sync", "0.005")
    e.until_true(lambda: (e.home / "jobs/1/outputs/a").exists())
    (e.fake / "session").unlink()
    assert "ended the session" in e.until("FAILED")["note"]
    assert e.file("outputs", "a").exists()


def test_frozen_machine_is_noticed(e):
    e.script("import time; time.sleep(60)")
    e.g4q("submit")
    e.until_true(lambda: (e.home / "jobs/1/run1/status.json").exists())
    os.kill(int((e.fake / "pid").read_text()), signal.SIGSTOP)
    assert "stopped responding" in e.until("FAILED")["note"]
    e.until_true(e.gpu_free)


def test_failed_download_holds_the_gpu_until_fetch(e):
    e.flag("no_sync")
    e.script("open('outputs/a', 'w').write('x')")
    e.g4q("submit")
    assert "STILL ON" in e.until("HELD")["note"] and not e.gpu_free()
    (e.fake / "no_sync").unlink()
    e.g4q("fetch", 1)
    e.until("COMPLETED")
    assert e.file("outputs", "a").exists() and e.gpu_free()


def test_corrupt_download_is_retried(e):
    e.flag("corrupt", 2)
    e.script("open('outputs/a', 'w').write('x')")
    e.g4q("submit")
    e.until("COMPLETED")
    assert e.file("outputs", "a").read_text() == "x"
    assert (e.fake / "calls").read_text().count("/sync.") == 3


def test_outputs_larger_than_one_piece(e):
    e.script("import os; open('outputs/big', 'wb').write(os.urandom(45_000_000))")
    e.g4q("submit")
    e.until("COMPLETED")
    assert e.file("outputs", "big").stat().st_size == 45_000_000


def test_cancel_while_waiting_and_while_running(e):
    e.script("import time; time.sleep(60)")
    e.flag("deny", 10000)
    e.g4q("submit", "--every", "50")
    e.until_true(lambda: e.job()["tries"] == 1)
    e.g4q("cancel", 1)
    e.until("CANCELLED")
    e.flag("deny", 0)
    e.g4q("submit")
    e.until("RUNNING", n=2)
    e.g4q("cancel", 2)
    e.until("CANCELLED", n=2)
    assert e.gpu_free()


def test_time_limit_kills_the_whole_script(e):
    e.script("import subprocess; subprocess.run(['sleep', '60'])")
    e.g4q("submit", "--hours", "0.0003")
    e.until("FAILED")
    assert "time limit" in e.g4q("log", 1)


def test_secrets_reach_the_script_but_not_the_logs(e):
    (e.project / ".env").write_text('export HF_TOKEN="hf_abcdef123"\n')
    e.g4q("submit", "-s", "MISSING_KEY", ok=False)
    e.script("import os; t = os.environ['HF_TOKEN']; print(len(t), t); open('outputs/n', 'w').write(str(len(t)))")
    e.flag("deny", 10)
    e.g4q("submit", "-s", "HF_TOKEN")
    mode = stat.S_IMODE(e.file("secrets.json").stat().st_mode)
    assert mode == 0o600
    e.until("COMPLETED")
    assert e.file("outputs", "n").read_text() == "12"
    assert "12 [hidden]" in e.g4q("log", 1) and not e.file("secrets.json").exists()
    found = subprocess.run(["grep", "-rl", "hf_abcdef123", str(e.home), str(e.fake)], capture_output=True, text=True).stdout
    assert found == ""


def test_expired_sign_in_waits_instead_of_failing(e):
    e.script("print('hi')")
    e.flag("deny", 1)
    e.g4q("submit")
    e.flag("signed_out", 5)
    e.until("COMPLETED")


def test_temporary_errors(e):
    e.script("print('hi')")
    e.flag("http503", 2)
    e.flag("bad_upload", 4)
    e.g4q("submit")
    assert e.until("COMPLETED")["setup_failures"] == 1


def test_errors_that_should_stop_at_once(e):
    e.script("print('hi')")
    (e.project / "req.txt").write_text("nope")
    e.flag("bad_install")
    e.g4q("submit", "-r", "req.txt")
    assert "requirements" in e.until("FAILED")["note"]
    e.flag("reject")
    e.g4q("submit")
    assert "cannot use a G4" in e.until("FAILED", n=2)["note"]
    (e.fake / "reject").unlink()
    e.flag("stray", 1)
    e.g4q("submit")
    assert "colab stop -s gpu-stray" in e.until("FAILED", n=3)["note"]
    assert "stop -s gpu-stray" not in (e.fake / "calls").read_text()


def test_bad_input_is_refused_before_anything_starts(e):
    assert "file not found" in e.g4q("submit", ok=False)
    e.script("x", "run.sh")
    assert "only .py" in e.g4q("submit", "run.sh", ok=False)
    (e.project / "g4q.toml").write_text("scirpt = 'a'\n")
    assert "unknown setting 'scirpt'" in e.g4q("submit", ok=False)
    (e.project / "g4q.toml").unlink()
    e.g4q("init")
    e.script("print('hi')")
    e.g4q("submit")
    e.until("COMPLETED")


def test_progress_bars_do_not_flood_the_log(e):
    e.script("""
        import sys
        for i in range(5000):
            sys.stderr.write("\\r%d/5000" % i)
        sys.stderr.write("\\r5000/5000\\n")
        print("done")
    """)
    e.g4q("submit")
    e.until("COMPLETED")
    log = e.g4q("log", 1)
    assert "5000/5000" in log and "done" in log and len(log.splitlines()) < 30


def test_monitor(e):
    e.script("for i in range(5): print({'loss': 1 / (i + 1)})")
    e.g4q("submit")
    e.until("COMPLETED")
    p = subprocess.Popen([sys.executable, "-u", "-m", "g4q", "monitor", "--no-browser", "--port", "18765"],
                         env=e.env, stdout=subprocess.PIPE, text=True)
    try:
        url = p.stdout.readline().split()[1]
        get = lambda path, **h: urllib.request.urlopen(urllib.request.Request(url + path, headers=h)).read()
        assert b"g4q monitor" in get("/")
        assert json.loads(get("/api/state"))["jobs"][0]["state"] == "COMPLETED"
        assert [v for _, v in json.loads(get("/api/job/1"))["loss"]][:2] == [1.0, 0.5]
        for path, headers in (("/api/state", {"Host": "evil.example"}), ("/api/job/99", {}), ("/../cli.py", {})):
            with pytest.raises(urllib.error.HTTPError):
                get(path, **headers)
    finally:
        p.kill()


def test_autostart_file(e, monkeypatch):
    import plistlib
    from g4q import cli
    data = plistlib.loads(plistlib.dumps(cli.plist()))
    assert data["ProgramArguments"][-3:] == ["-m", "g4q", "_worker"] and data["RunAtLoad"]
