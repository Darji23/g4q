"""Runs inside the Colab VM, in the notebook kernel. Standard library only.

It keeps the kernel busy for the whole job, which is what keeps the VM alive.
Everything it has to say goes into files under /content/g4q, so the Mac can
disconnect, sleep and come back without losing anything:

status.json       heartbeat, how many parts exist, exit code
log.00000 ...     the script's output
metrics.00000 ... one JSON line per GPU sample
sync.<v>.00000    version <v> of outputs/, as a tar cut into pieces
"""
import glob
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time

ROOT = os.environ.get("G4Q_ROOT", "/content")
DIR = os.path.join(ROOT, "g4q")
WORK = os.path.join(ROOT, "work")


class Parts:
    """Appends text to name.00000, then name.00001 and so on."""

    def __init__(self, name, limit=128 * 1024):
        self.name, self.limit, self.index, self.size = name, limit, 0, 0
        self.file = open(self.path(), "w", encoding="utf-8")

    def path(self):
        return os.path.join(DIR, "%s.%05d" % (self.name, self.index))

    def write(self, text):
        if self.size > self.limit:
            self.file.close()
            self.index, self.size = self.index + 1, 0
            self.file = open(self.path(), "w", encoding="utf-8")
        self.file.write(text)
        self.file.flush()
        self.size += len(text)


class Splitter:
    """A write-only file that cuts what it receives into fixed-size pieces."""

    def __init__(self, prefix, limit):
        self.prefix, self.limit, self.count, self.left = prefix, limit, 0, 0
        self.file, self.sha, self.total = None, hashlib.sha256(), 0

    def write(self, data):
        self.sha.update(data)
        self.total += len(data)
        view = memoryview(data)
        while view:
            if not self.left:
                self.close()
                self.file = open("%s.%05d" % (self.prefix, self.count), "wb")
                self.count, self.left = self.count + 1, self.limit
            n = self.file.write(view[:self.left])
            self.left -= n
            view = view[n:]
        return len(data)

    def close(self):
        if self.file:
            self.file.close()


class Joined(io.RawIOBase):
    """Reads pieces made by Splitter back as one stream."""

    def __init__(self, prefix):
        self.files = [open(p, "rb") for p in sorted(glob.glob(prefix + ".[0-9]*"))]

    def readable(self):
        return True

    def readinto(self, buf):
        while self.files:
            n = self.files[0].readinto(buf)
            if n:
                return n
            self.files.pop(0).close()
        return 0


def unpack(prefix, dest):
    with tarfile.open(fileobj=io.BufferedReader(Joined(prefix)), mode="r|*") as t:
        t.extractall(dest)
    for p in glob.glob(prefix + ".[0-9]*"):
        os.remove(p)


def gpu_sample():
    """One reading from nvidia-smi, plus the VM's own memory."""
    row = {"t": round(time.time(), 1)}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--format=csv,noheader,nounits", "--query-gpu="
             "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,name"],
            capture_output=True, text=True, timeout=10).stdout.splitlines()[0].split(", ")
        for key, value in zip(("gpu", "mem", "mem_total", "temp", "power"), out):
            try:
                row[key] = float(value)
            except ValueError:
                pass  # "[N/A]"
        row["name"] = out[5]
    except (OSError, IndexError, subprocess.SubprocessError):
        pass
    try:
        with open("/proc/meminfo") as f:
            info = dict(line.split(":") for line in f)
        kb = {k: int(v.split()[0]) for k, v in info.items()}
        row["ram"] = round((kb["MemTotal"] - kb["MemAvailable"]) / 1024)
        row["ram_total"] = round(kb["MemTotal"] / 1024)
    except (OSError, KeyError, ValueError):
        pass
    return row


class Job:
    def __init__(self, cfg, secrets):
        self.cfg, self.lock, self.sync_lock = cfg, threading.Lock(), threading.Lock()
        self.secrets = secrets
        self.log, self.metrics = Parts("log"), Parts("metrics")
        self.status = {"beat": 0, "exit": None, "sync": None, "sync_error": None}
        self.seen, self.done = None, threading.Event()

    def publish(self, **changes):
        with self.lock:
            self.status.update(changes, log=self.log.index, metrics=self.metrics.index)
            tmp = os.path.join(DIR, "status.tmp")
            with open(tmp, "w") as f:
                json.dump(self.status, f)
            os.replace(tmp, os.path.join(DIR, "status.json"))

    def watch(self):
        while not self.done.wait(self.cfg["tick"]):
            self.metrics.write(json.dumps(gpu_sample()) + "\n")
            self.publish(beat=self.status["beat"] + 1)

    def sync(self):
        """Publish a new version of outputs/ if anything in it changed."""
        with self.sync_lock:
            try:
                files = [os.path.join(d, f) for d, _, fs in os.walk("outputs") for f in fs]
                now = sorted((f, os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files)
                if now == self.seen:
                    return
                version = (self.status["sync"] or {"version": 0})["version"] + 1
                out = Splitter(os.path.join(DIR, "sync.%d" % version), self.cfg["part"])
                try:
                    with tarfile.open(fileobj=out, mode="w|") as t:
                        t.add("outputs")
                finally:
                    out.close()
                self.seen = now
                self.publish(sync_error=None, sync={"version": version, "parts": out.count,
                                                    "sha256": out.sha.hexdigest(),
                                                    "bytes": out.total})
                for old in glob.glob(os.path.join(DIR, "sync.%d.*" % (version - 2))):
                    os.remove(old)
            except (OSError, tarfile.TarError) as e:
                # Usually a file that changed while being read. The next round retries.
                self.publish(sync_error="%s: %s" % (type(e).__name__, e))

    def sync_loop(self):
        while not self.done.wait(self.cfg["sync_minutes"] * 60):
            self.sync()

    def clean(self, text):
        for value in self.secrets.values():
            if len(value) >= 6:
                text = text.replace(value, "[hidden]")
        return text

    def copy_output(self, pipe):
        """Log every line; keep at most one progress-bar update per 5 seconds."""
        held, last = "", 0
        for line in io.TextIOWrapper(pipe, encoding="utf-8", errors="replace", newline=""):
            if line.endswith("\r"):
                if line.strip():
                    held = line[:-1]
                    if time.time() - last >= 5:
                        self.log.write(self.clean(held) + "\n")
                        held, last = "", time.time()
                continue
            held = ""
            self.log.write(self.clean(line.rstrip("\r\n")) + "\n")
        if held:
            self.log.write(self.clean(held) + "\n")

    def run(self):
        child_env = dict(os.environ, **self.secrets)
        # The notebook's plot backend does not exist outside the notebook.
        child_env.update(PYTHONUNBUFFERED="1", MPLBACKEND="Agg",
                         G4Q_ATTEMPT=str(self.cfg["attempt"]))
        self.metrics.write(json.dumps(gpu_sample()) + "\n")
        self.publish()
        p = subprocess.Popen([sys.executable, "-u", self.cfg["script"]] + self.cfg["args"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             env=child_env, start_new_session=True)

        def out_of_time():
            self.log.write("[g4q] stopped: the time limit was reached\n")
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timer = threading.Timer(self.cfg["hours"] * 3600, out_of_time)
        timer.daemon = True
        if self.cfg["hours"]:
            timer.start()
        threading.Thread(target=self.watch, daemon=True).start()
        if self.cfg["sync_minutes"]:
            threading.Thread(target=self.sync_loop, daemon=True).start()
        self.copy_output(p.stdout)
        code = p.wait()
        timer.cancel()
        self.sync()
        self.done.set()
        self.publish(exit=code)


def main():
    with open(os.path.join(ROOT, "g4q_job.json")) as f:
        cfg = json.load(f)
    secrets, secret_file = {}, os.path.join(ROOT, "g4q_secrets.json")
    if os.path.exists(secret_file):
        with open(secret_file) as f:
            secrets = json.load(f)
        os.remove(secret_file)
    shutil.rmtree(DIR, ignore_errors=True)
    os.makedirs(DIR)
    os.makedirs(WORK, exist_ok=True)
    unpack(os.path.join(ROOT, "g4q_in"), WORK)
    if glob.glob(os.path.join(ROOT, "g4q_prev.[0-9]*")):
        unpack(os.path.join(ROOT, "g4q_prev"), WORK)
    os.chdir(WORK)
    os.makedirs("outputs", exist_ok=True)
    Job(cfg, secrets).run()


if __name__ == "__main__":
    main()
