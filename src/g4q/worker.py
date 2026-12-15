"""The background process that waits for a GPU and runs jobs one at a time."""
import hashlib
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time

from g4q import colab, store
from g4q.remote_job import Splitter

POLL = float(os.environ.get("G4Q_POLL", "15"))        # seconds between checks on a job
MINUTE = float(os.environ.get("G4Q_MINUTE", "60"))    # tests shrink this
SETUP_TRIES = 3
IDLE_MINUTES = 15


class Cancelled(Exception):
    pass


class Failed(Exception):
    """The job cannot succeed as it is. Do not try again."""


class Lost(Exception):
    """Colab took the machine away, or it stopped answering."""


class SetupFailed(Exception):
    """Something broke before the script started, so trying again is safe."""


def notify(title, text):
    if shutil.which("osascript"):
        subprocess.run(["osascript", "-e", "on run a", "-e",
                        "display notification (item 2 of a) with title (item 1 of a)",
                        "-e", "end run", title, text[:200]],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def sha256(file):
    h = hashlib.sha256()
    with open(file, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class Runner:
    def __init__(self, job):
        self.job, self.id = job, job["id"]
        self.process = None
        self.usage_at = 0

    def path(self, *parts):
        return store.path(self.id, *parts)

    def run_dir(self, *parts):
        return self.path("run%d" % self.job["attempt"], *parts)

    def state(self, state, note=""):
        changed = (state, note) != (self.job["state"], self.job["note"])
        self.job.update(state=state, note=note)
        store.save(self.job)
        if changed:
            store.event(self.job, state + (": " + note if note else ""))

    def wait(self, seconds):
        end = time.time() + seconds
        while True:
            if store.marked(self.id, "cancel"):
                raise Cancelled()
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(1, left))

    # ------------------------------------------------------------ getting a GPU
    def allocate(self):
        job, gpu, unknown, told = self.job, self.job["gpu"], 0, False
        self.release_leftover()
        job["session"] = "g4q-%d-%04x" % (self.id, random.getrandbits(16))
        store.save(job)  # so a restarted worker can find the GPU if we die here
        while True:
            self.wait(0)
            before = colab.sessions()
            result, message = colab.new(job["session"], gpu)
            job["tries"] += 1
            if result == "ok":
                return
            if result == "no_access":
                raise Failed("Colab says this account cannot use a %s: %s" % (gpu, message))
            if result == "timeout":
                self.check_stray(before, gpu)
            unknown = unknown + 1 if result == "unknown" else 0
            if unknown >= 5:
                raise Failed("Colab kept refusing: " + message)
            if result == "sign_in" and not told:
                notify("g4q needs you to sign in", "Run `colab usage` in a terminal")
                told = True
            note = {"sign_in": "sign-in expired: run `colab usage`, then it continues",
                    "offline": "no connection to Colab"}.get(result, "no %s free" % gpu)
            if result == "unknown":
                note = "unexpected reply: " + message
            pause = job["every_minutes"] * MINUTE * random.uniform(0.9, 1.1)
            job["next_try"] = time.time() + pause
            self.state("PENDING", note)
            self.wait(pause)

    def check_stray(self, before, gpu):
        """After a timeout the GPU may exist without us knowing its name.

        It could also be a notebook you just opened, so never stop it; but do
        not ask for more GPUs on top of it either.
        """
        known = {endpoint for _, endpoint, _ in before or []}
        for name, endpoint, hardware in colab.sessions() or []:
            if name == "?" and hardware == gpu and endpoint not in known:
                raise Failed("a request timed out and a new %s is running. If it is not yours, "
                             "run `colab stop -s %s`, then submit again" % (gpu, endpoint))

    def release_leftover(self):
        """Free a GPU that a crashed worker got for this job but never used."""
        name = self.job.get("session")
        if name and any(s[0] == name for s in colab.sessions() or []):
            self.release()

    def release(self):
        name = self.job.get("session")
        if not name:
            return
        for pause in (3, 10, 30, 0):
            if colab.stop(name):
                store.event(self.job, "GPU released")
                self.job["session"] = None
                store.save(self.job)
                return
            time.sleep(pause * MINUTE / 60)
        store.event(self.job, "WARNING: GPU may still be on. Run: colab stop -s " + name)
        notify("Job %d: the GPU may still be on" % self.id, "Run: colab stop -s " + name)

    # ------------------------------------------------------------ starting a job
    def send(self, local, remote):
        for pause in (2, 10, 0):
            ok, out = colab.upload(self.job["session"], local, remote)
            if ok:
                return
            self.wait(pause * MINUTE / 60)
        raise SetupFailed("upload failed: " + colab.last_line(out))

    def send_pieces(self, remote, write):
        """Send what `write(file)` produces as /content/<remote>.00000 and so on."""
        tmp = self.run_dir("send")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        out = Splitter(os.path.join(tmp, remote), colab.PART)
        write(out)
        out.close()
        for name in sorted(os.listdir(tmp)):
            self.send(os.path.join(tmp, name), "/content/" + name)
        shutil.rmtree(tmp)

    def launch(self):
        job = self.job
        job["attempt"] += 1
        job["started"] = job.get("started") or time.time()
        job["sync_version"] = 0
        shutil.rmtree(self.run_dir(), ignore_errors=True)
        os.makedirs(self.run_dir())
        self.state("SETUP", "got a %s, sending files" % job["gpu"])
        notify("Job %d got a %s" % (self.id, job["gpu"]), job["script"])

        def code(out):
            with open(self.path("in.tar.gz"), "rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)

        def previous(out):
            with tarfile.open(fileobj=out, mode="w|") as t:
                t.add(self.path("outputs"), "outputs")

        self.send_pieces("g4q_in", code)
        if job["attempt"] > 1 and os.path.isdir(self.path("outputs")):
            self.send_pieces("g4q_prev", previous)
        if job["requirements"]:
            self.state("SETUP", "installing requirements")
            ok, out = colab.install(job["session"], self.path("requirements.txt"))
            if not ok:
                store.event(job, out.strip()[-3000:])
                if colab.OFFLINE.search(out) or "ReadTimeout" in out:
                    raise SetupFailed("installing requirements was interrupted")
                raise Failed("installing requirements failed; see `g4q log %d`" % self.id)
        cfg = {k: job[k] for k in ("script", "args", "hours", "sync_minutes", "attempt")}
        cfg.update(tick=float(os.environ.get("G4Q_TICK", "10")), part=colab.PART)
        store.write_json(self.run_dir("job.json"), cfg)
        self.send(self.run_dir("job.json"), "/content/g4q_job.json")
        if os.path.exists(self.path("secrets.json")):
            self.send(self.path("secrets.json"), "/content/g4q_secrets.json")
        self.wait(0)
        with open(self.run_dir("exec.log"), "w") as log:
            self.process = colab.start_script(
                job["session"], os.path.join(os.path.dirname(__file__), "remote_job.py"), log)
        self.state("RUNNING", "")

    # ------------------------------------------------------- following a running job
    def fetch_status(self):
        file = self.run_dir("status.json")
        ok, _ = colab.download(self.job["session"], "/content/g4q/status.json", file)
        return store.read_json(file) if ok else None

    def fetch_parts(self, name, last):
        """Fetch new parts, and the newest local one again because it may have grown."""
        have = len(store.parts(self.id, name, self.job["attempt"]))
        for i in range(max(0, have - 1), last + 1):
            part = "%s.%05d" % (name, i)
            if not colab.download(self.job["session"], "/content/g4q/" + part,
                                  self.run_dir(part))[0]:
                return

    def fetch_outputs(self, sync):
        """Download one version of outputs/, check it, then swap it into place."""
        tmp = self.path("incoming")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        tar = os.path.join(tmp, "outputs.tar")
        with open(tar, "wb") as whole:
            for i in range(sync["parts"]):
                piece = os.path.join(tmp, "piece")
                remote = "/content/g4q/sync.%d.%05d" % (sync["version"], i)
                for pause in (2, 10, 0):
                    if colab.download(self.job["session"], remote, piece)[0]:
                        break
                    self.wait(pause * MINUTE / 60)
                else:
                    return False
                with open(piece, "rb") as f:
                    shutil.copyfileobj(f, whole)
        if sha256(tar) != sync["sha256"]:
            return False
        with tarfile.open(tar) as t:
            t.extractall(tmp, filter="data")
        shutil.rmtree(self.path("outputs.old"), ignore_errors=True)
        if os.path.isdir(self.path("outputs")):
            os.rename(self.path("outputs"), self.path("outputs.old"))
        os.rename(os.path.join(tmp, "outputs"), self.path("outputs"))
        shutil.rmtree(self.path("outputs.old"), ignore_errors=True)
        shutil.rmtree(tmp)
        self.job["sync_version"] = sync["version"]
        self.job["synced"] = time.time()
        store.save(self.job)
        return True

    def alive(self):
        """True, False, or None when Colab cannot be asked."""
        listed = colab.sessions()
        return None if listed is None else any(s[0] == self.job["session"] for s in listed)

    def follow(self):
        """Follow the job until it ends. Returns its exit code."""
        misses = gone = frozen = 0
        beat, seen = None, os.path.exists(self.run_dir("status.json"))
        while True:
            status = self.fetch_status()
            if status is None:
                misses += 1
                alive = self.alive()
                client_ended = self.process and self.process.poll() is not None
                if not seen and alive and misses >= (4 if client_ended else 20):
                    with open(self.run_dir("exec.log"), errors="replace") as f:
                        store.event(self.job, f.read()[-3000:])
                    raise SetupFailed("the script could not be started")
                gone = gone + 1 if alive is False else 0
                if gone >= 3:
                    raise Lost("Colab ended the session")
                if misses >= 3:
                    self.state("RUNNING", "cannot reach Colab; the job itself keeps going"
                               if alive is None else "waiting for news from the job")
                self.wait(min(60 * MINUTE / 60, POLL * misses))
                continue
            misses = gone = 0
            seen = True
            frozen = frozen + 1 if status["beat"] == beat else 0
            beat = status["beat"]
            self.fetch_parts("log", status["log"])
            self.fetch_parts("metrics", status["metrics"])
            self.state("RUNNING", "")
            if status["exit"] is not None:
                return self.finish(status)
            if frozen >= 20:
                raise Lost("the machine stopped responding (often out of memory)")
            sync = status["sync"]
            if sync and sync["version"] > self.job["sync_version"]:
                self.fetch_outputs(sync)
            self.watch_costs()
            self.wait(POLL)

    def finish(self, status):
        sync = status["sync"]
        for pause in (10, 60, 180, 0):
            if not sync or sync["version"] == self.job["sync_version"] or self.fetch_outputs(sync):
                if status["sync_error"]:
                    break
                return status["exit"]
            self.wait(pause * MINUTE / 60)
        if status["sync_error"]:
            store.event(self.job, "Colab could not package outputs/ (%s). To rescue files by hand: "
                        "colab ssh -s %s, then cd /content/work/outputs"
                        % (status["sync_error"], self.job["session"]))
        self.job["exit"] = status["exit"]
        self.state("HELD", "the script ended (exit code %s) but its results did not fully "
                   "download. THE GPU IS STILL ON. Run `g4q fetch %d` to try again, or "
                   "`g4q cancel %d` to give up" % (status["exit"], self.id, self.id))
        notify("Job %d needs you: the GPU is still on" % self.id, "Run: g4q fetch %d" % self.id)
        return None

    def watch_costs(self):
        """Warn once if the GPU sits idle or the compute units are about to run out."""
        if time.time() - self.usage_at >= 5 * MINUTE:
            self.usage_at = time.time()
            use = colab.usage()
            if use:
                store.write_json(os.path.join(store.HOME, "account.json"), dict(use, t=time.time()))
                if use["rate"] > 0 and use["balance"] / use["rate"] < 1:
                    self.warn("low_units", "less than 1 hour of compute units left")
        recent = [m for m in store.metrics(self.id, 60000) if "gpu" in m]
        recent = [m for m in recent if m["t"] > recent[-1]["t"] - IDLE_MINUTES * MINUTE]
        long_enough = recent and recent[-1]["t"] - recent[0]["t"] > 0.9 * IDLE_MINUTES * MINUTE
        if long_enough and max(m["gpu"] for m in recent) < 5:
            self.warn("idle", "the GPU has been idle for %d minutes" % IDLE_MINUTES)

    def warn(self, kind, text):
        if kind not in self.job["warned"]:
            self.job["warned"].append(kind)
            store.save(self.job)
            store.event(self.job, "WARNING: " + text)
            notify("Job %d" % self.id, text)

    # ------------------------------------------------------------ the whole story
    def once(self):
        """Run one attempt, from wherever a previous worker left it."""
        if self.job["state"] == "SETUP":
            self.release_leftover()
            self.state("PENDING", "restarted")
        if self.job["state"] == "HELD":
            store.unmark(self.id, "fetch")
            self.state("RUNNING", "fetching results")
        if self.job["state"] == "PENDING":
            self.allocate()
            self.launch()
        return self.follow()

    def run(self):
        while True:
            try:
                code = self.once()
                if code is None:
                    return  # HELD: the GPU stays on until you decide
                if code == 0:
                    self.state("COMPLETED", "results in " + self.path("outputs"))
                else:
                    self.state("FAILED", "the script ended with exit code %d" % code)
            except Cancelled:
                self.state("CANCELLED")
            except Failed as e:
                self.state("FAILED", str(e))
            except SetupFailed as e:
                self.job["setup_failures"] += 1
                self.job["attempt"] -= 1
                self.again(str(e), self.job["setup_failures"] < SETUP_TRIES)
            except Lost as e:
                self.again(str(e), self.job["attempt"] <= self.job["retries"])
            except Exception as e:
                self.state("FAILED", "g4q error: %s: %s" % (type(e).__name__, e))
            self.release()
            if self.process and self.process.poll() is None:
                self.process.kill()
            if self.job["state"] != "PENDING":
                break
        self.job["ended"] = time.time()
        store.save(self.job)
        if os.path.exists(self.path("secrets.json")):
            os.remove(self.path("secrets.json"))
        notify("Job %d %s" % (self.id, self.job["state"]), self.job["note"])

    def again(self, reason, allowed):
        if allowed:
            self.state("PENDING", reason + "; trying again")
        else:
            self.state("FAILED", reason)


def next_job():
    todo = [j for j in store.all_jobs() if j["state"] in store.ACTIVE or (
        j["state"] == "HELD" and (store.marked(j["id"], "fetch") or store.marked(j["id"], "cancel")))]
    return min(todo, key=lambda j: (j["state"] == "PENDING", j["id"]), default=None)


def main():
    lock = store.try_lock(block_seconds=5)
    if not lock:
        return  # another worker is already on it
    while job := next_job():
        Runner(job).run()


def command():
    cmd = [sys.executable, "-m", "g4q", "_worker"]
    # Stops idle sleep while jobs are queued. It cannot stop lid-closed sleep.
    return (["caffeinate", "-i"] if shutil.which("caffeinate") else []) + cmd


def start():
    store.init()
    with open(os.path.join(store.HOME, "worker.log"), "a") as log:
        subprocess.Popen(command(), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True, cwd=store.HOME)
