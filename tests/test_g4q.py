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
        (self.project / "g4q.toml").write_text('script = "train.py"\ngpu = "G4"\n')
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
        try:
            os.kill(int((self.home / "lock").read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            return
        time.sleep(0.2)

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
    assert "imported ['--epochs', '3'] False" in log and "Colab's answer: G4 refused" in log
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
    e.until_true(lambda: "cannot reach Colab" in e.job()["note"])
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
    assert "session is gone" in e.until("FAILED")["note"]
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
    e.g4q("submit", "--linger", "1000")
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
    assert "Colab's answer: G4 HTTP 503" in e.events() and "WARNING" not in e.events()


def test_repeated_server_errors_give_a_hint_once(e):
    e.script("print('hi')")
    e.flag("http503", 8)
    e.g4q("submit")
    assert e.until("COMPLETED")["tries"] == 9
    assert e.events().count("same Google account") == 1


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
    assert "only .py and .ipynb" in e.g4q("submit", "run.sh", ok=False)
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


def notebook(e, *cells, name="nb.ipynb", **meta):
    import nbformat.v4 as v4
    nb = v4.new_notebook(cells=[v4.new_code_cell(textwrap.dedent(c)) for c in cells], metadata=meta)
    (e.project / name).write_text(json.dumps(nb))


def test_run_leaves_the_project_untouched_and_brings_everything_back(e):
    (e.project / "g4q.toml").unlink()
    (e.project / "helper.py").write_text("import deeper; X = deeper.X")
    (e.project / "deeper.py").write_text("X = 'sibling import'")
    (e.project / "unrelated.py").write_text("")
    e.script("""
        import os, helper
        print(helper.X, sorted(os.listdir(".")))
        os.makedirs("ckpt"); open("ckpt/model.pt", "w").write("weights")
        open("../absolute.csv", "w").write("1,2")
        open("outputs/a", "w").write("x")
    """, "one.py")
    before = {p: p.stat().st_mtime_ns for p in e.project.rglob("*")}
    out = e.g4q("run", e.project / "one.py")
    assert {p: p.stat().st_mtime_ns for p in e.project.rglob("*")} == before
    assert "sibling import ['deeper.py', 'helper.py', 'one.py', 'outputs']" in out
    assert "GPU released" in out and "Everything from this job is in" in out
    assert e.file("files", "ckpt", "model.pt").read_text() == "weights"
    assert e.file("content", "absolute.csv").read_text() == "1,2"
    assert sorted(os.listdir(e.file("files"))) == ["ckpt"] and os.listdir(e.file("content")) == ["absolute.csv"]
    assert e.file("outputs", "a").exists() and "sibling import" in e.file("output.log").read_text()
    assert not e.file("errors.log").exists() and e.gpu_free()


def test_notebook_runs_with_live_output_and_plots(e):
    notebook(e, "!echo from the shell", "import sys; print('to stderr', file=sys.stderr); 40 + 2",
             "import matplotlib.pyplot as plt; plt.plot([1, 2]); plt.show()", "open('made.txt', 'w').write('x');",
             kernelspec={"name": "only-on-my-mac", "display_name": "x", "language": "python"})
    e.g4q("run", "nb.ipynb")
    log = e.file("output.log").read_text()
    assert e.job()["state"] == "COMPLETED", log
    assert "from the shell" in log and "to stderr" in log and "42" in log and "cell 4 of 4" in log
    assert "image/png" in e.file("outputs", "nb.executed.ipynb").read_text()
    assert e.file("files", "made.txt").exists()


def test_notebook_error_is_stored_and_secrets_are_hidden(e):
    notebook(e, "import os; print('before', os.environ['HF_TOKEN'])", "def f(): return 1 / 0\nf()", "print('never')")
    (e.project / ".env").write_text("HF_TOKEN=hf_abcdef123")
    e.g4q("run", "-s", "HF_TOKEN", "nb.ipynb")
    assert "exit code 1" in e.job()["note"]
    errors, copy = e.file("errors.log").read_text(), e.file("outputs", "nb.executed.ipynb").read_text()
    assert "ZeroDivisionError" in errors and "exit code 1" in errors and "\x1b" not in errors
    assert "before [hidden]" in copy and "ZeroDivisionError" in copy and "hf_abcdef123" not in copy
    assert "never" not in e.file("output.log").read_text() and e.gpu_free()


def test_time_limit_stops_a_notebook(e):
    notebook(e, "import time; time.sleep(60)")
    e.g4q("submit", "--hours", "0.001", "nb.ipynb")
    e.until("FAILED", seconds=30)
    assert "time limit" in e.file("output.log").read_text()


def test_bad_notebooks_are_refused(e):
    (e.project / "x.ipynb").write_text("not json")
    assert "not a valid notebook" in e.g4q("submit", "x.ipynb", ok=False)
    notebook(e, "1", kernelspec={"name": "ir", "display_name": "R", "language": "R"})
    assert "only Python" in e.g4q("submit", "nb.ipynb", ok=False)


def test_takes_whichever_gpu_is_free_first(e):
    e.script("print('hi')")
    e.flag("reject_H100")
    e.flag("deny_A100", 1000)
    e.flag("deny_L4", 2)
    e.g4q("submit", "--gpu", "h100,A100,l4")
    job = e.until("COMPLETED")
    assert job["gpu"] == "L4" and job["tries"] == 3
    assert "cannot use a H100" in e.events() and "Colab's answer: A100 refused, L4 refused" in e.events()
    assert (e.fake / "calls").read_text().count("--gpu H100") == 1
    assert "unknown GPU 'B200'" in e.g4q("submit", "--gpu", "L4,B200", ok=False)


def test_asks_every_60_seconds_by_default(e):
    e.script("print('hi')")
    e.flag("deny", 10000)
    e.env["G4Q_MINUTE"] = "60"  # real time
    e.g4q("submit")
    e.until_true(lambda: e.job()["tries"] == 1)
    e.until_true(lambda: "next_try" in e.job())
    assert 50 < e.job()["next_try"] - time.time() <= 60


def test_gpu_is_released_when_results_never_download(e):
    e.flag("no_sync")
    e.script("open('outputs/a', 'w').write('x')")
    e.g4q("submit", "--linger", "20")
    assert "could not be fully downloaded" in e.until("FAILED")["note"] and e.gpu_free()


def test_missing_log_counts_as_not_downloaded(e):
    e.flag("no_log")
    e.script("print('precious')")
    e.g4q("submit", "--linger", "1000")
    e.until("HELD")
    (e.fake / "no_log").unlink()
    e.g4q("fetch", 1)
    e.until("COMPLETED")
    assert "precious" in e.file("output.log").read_text()


def test_release_is_retried(e):
    e.flag("bad_stop", 4)
    e.script("print('hi')")
    e.g4q("submit")
    e.until("COMPLETED")
    assert e.gpu_free() and "may still be on" not in e.events()


def test_vm_releases_itself_when_the_mac_is_away(e):
    import http.server
    import threading
    asked = threading.Event()

    class Backend(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/unassign"
            asked.set()
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    e.env["TBE_RUNTIME_ADDR"] = "127.0.0.1:%d" % server.server_port
    e.script("import time; time.sleep(3)")
    with (e.project / "g4q.toml").open("a") as f:
        f.write("linger_minutes = 1\n")
    e.g4q("submit")
    e.until("RUNNING")
    e.kill_worker()  # the same as a closed lid: nobody is watching
    job = e.fake / "vm" / "g4q_job.json"
    assert json.loads(job.read_text())["linger_minutes"] == 1
    assert not asked.wait(10)  # still waiting for the Mac
    assert asked.wait(65)
    server.shutdown()


def test_cpu_is_the_default(e):
    (e.project / "g4q.toml").unlink()
    e.script("print('hi')")
    e.g4q("run", "train.py")
    assert e.job()["gpu"] == "CPU" and e.job()["state"] == "COMPLETED"
    assert "--gpu" not in (e.fake / "calls").read_text() and e.gpu_free()
    e.g4q("run", "--gpu", "T4", "train.py")
    assert e.job(2)["gpu"] == "T4" and "--gpu T4" in (e.fake / "calls").read_text()


def run_check(e, name):
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "checks", "check_%s.py" % name)],
                       env=e.env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize("hardware", ["CPU", "T4", "L4", "G4", "A100"])
def test_checks_connect_print_and_disconnect(e, hardware):
    code, out = run_check(e, hardware.lower())
    assert code == 0 and "RESULT %s: OK" % hardware in out, out
    assert "CPU    :" in out and "Disconnected" in out and e.gpu_free()
    calls = (e.fake / "calls").read_text()
    assert ("--gpu " + hardware in calls) == (hardware != "CPU") and calls.count("new -s") == 1


def test_check_reports_colabs_answer(e):
    e.flag("http503", 1)
    code, out = run_check(e, "a100")
    assert code == 1 and "HTTP 503" in out and "issues/282" in out and "RESULT A100: FAILED" in out
    e.flag("bad_stop", 2)
    assert run_check(e, "t4")[0] == 0 and e.gpu_free()
