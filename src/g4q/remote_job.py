"""Runs inside the Colab VM, in the notebook kernel. Standard library only.

It keeps the kernel busy for the whole job, which is what keeps the VM alive.
Everything it has to say goes into files under /content/g4q, so the Mac can
disconnect, sleep and come back without losing anything:

status.json       heartbeat, how many parts exist, exit code
log.00000 ...     the script's output
metrics.00000 ... one JSON line per GPU sample
sync.<v>.00000    version <v> of the results, as a tar cut into pieces

The results are outputs/ plus every other file the script created or changed:
files/ holds those from the working folder, content/ those from /content.

If nobody collects the results in time, the VM releases itself (see `linger`).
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
import urllib.request

ROOT = os.environ.get("G4Q_ROOT", "/content")
DIR = os.path.join(ROOT, "g4q")
WORK = os.path.join(ROOT, "work")
IGNORE = {"__pycache__", "node_modules", "venv", "sample_data", "drive"}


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


def stamp(path):
    s = os.stat(path)
    return s.st_size, s.st_mtime_ns


def loose_files():
    """Map archive name -> path, for regular files that are not in outputs/."""
    found = {}
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORE and not d.startswith(".")
                   and os.path.join(folder, d) not in (DIR, os.path.join(WORK, "outputs"))]
        for path in (os.path.join(folder, f) for f in files):
            if os.path.isfile(path) and not os.path.islink(path):
                inside = path.startswith(WORK + os.sep)
                found[os.path.join("files" if inside else "content",
                                   os.path.relpath(path, WORK if inside else ROOT))] = path
    return found


def restore():
    """Put the results of the previous attempt back where they came from."""
    tmp = os.path.join(DIR, "prev")
    os.makedirs(tmp)
    unpack(os.path.join(ROOT, "g4q_prev"), tmp)
    for name, dest in (("outputs", os.path.join(WORK, "outputs")), ("files", WORK), ("content", ROOT)):
        if os.path.isdir(os.path.join(tmp, name)):
            shutil.copytree(os.path.join(tmp, name), dest, dirs_exist_ok=True)
    shutil.rmtree(tmp)


def release_vm():
    """What google.colab.runtime.unassign() does, without needing a browser tab."""
    for _ in range(10):
        try:
            url = "http://%s/unassign" % os.environ["TBE_RUNTIME_ADDR"]
            urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=30).close()
            return
        except (OSError, KeyError) as e:
            print("could not release the VM:", repr(e), flush=True)
            time.sleep(30)


def linger(minutes):
    """Wait for the Mac to collect the results and stop this VM; if it never does, stop it here.

    The Mac touches g4q/keep while it is collecting, so a slow download is not cut off.
    """
    last, keep = time.time(), os.path.join(DIR, "keep")
    while time.time() < last + minutes * 60:
        time.sleep(min(5, minutes * 60))
        if os.path.exists(keep):
            last = max(last, os.stat(keep).st_mtime)
    release_vm()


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
    def __init__(self, cfg, secrets, original):
        self.original = original  # files that were there before the script
        self.cfg, self.lock, self.sync_lock = cfg, threading.Lock(), threading.Lock()
        self.secrets = secrets
        self.log, self.metrics = Parts("log"), Parts("metrics")
        self.status = {"beat": 0, "exit": None, "sync": None, "sync_error": None, "skipped": []}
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

    def extra(self):
        """New or changed files outside outputs/, smallest first, up to the size limit."""
        new, skipped, room = {}, [], self.cfg["extra_mb"] * 1e6
        sizes = {}
        for name, path in loose_files().items():
            try:
                now = stamp(path)
            except OSError:
                continue  # a temporary file that just went away
            if self.original.get(name) != now:
                sizes[name] = now[0]
                new[name] = path
        for name in sorted(new, key=sizes.get):
            room -= sizes[name]
            if room < 0:
                skipped.append("%s (%.0f MB)" % (name, sizes[name] / 1e6))
                del new[name]
        return new, skipped

    def sync(self):
        """Publish a new version of the results if anything in them changed."""
        with self.sync_lock:
            try:
                files = [os.path.join(d, f) for d, _, fs in os.walk("outputs") for f in fs]
                extra, skipped = self.extra()
                now = sorted((f, *stamp(f)) for f in files + list(extra.values()))
                self.status["skipped"] = skipped[:20]
                if now == self.seen:
                    return
                version = (self.status["sync"] or {"version": 0})["version"] + 1
                out = Splitter(os.path.join(DIR, "sync.%d" % version), self.cfg["part"])
                try:
                    with tarfile.open(fileobj=out, mode="w|") as t:
                        t.add("outputs")
                        for name, path in extra.items():
                            t.add(path, name)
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
                         G4Q_ATTEMPT=str(self.cfg["attempt"]), G4Q_SECRETS=",".join(self.secrets))
        script = self.cfg["script"]
        command = [sys.executable, "-u", script] + self.cfg["args"]
        if script.endswith(".ipynb"):
            child_env["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
            copy = os.path.basename(script)[:-len(".ipynb")] + ".executed.ipynb"
            command = [sys.executable, "-u", os.path.join(ROOT, "g4q_notebook.py"), script,
                       os.path.abspath(os.path.join("outputs", copy))]
        self.metrics.write(json.dumps(gpu_sample()) + "\n")
        self.publish()
        p = subprocess.Popen(command, stdin=subprocess.DEVNULL,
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
    prev = glob.glob(os.path.join(ROOT, "g4q_prev.[0-9]*"))
    original = {name: stamp(path) for name, path in loose_files().items() if path not in prev}
    if prev:
        restore()
    os.chdir(WORK)
    os.makedirs("outputs", exist_ok=True)
    job = Job(cfg, secrets, original)
    try:
        job.run()
    finally:
        linger(cfg["linger_minutes"])


if __name__ == "__main__":
    main()
