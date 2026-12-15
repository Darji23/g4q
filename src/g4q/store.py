"""Job files on disk, under ~/.g4q/jobs/<id>/.

job.json      state and settings (after submit, only the worker writes it)
events.log    what the queue did
in.tar.gz     the copy of your code taken at submit
run<N>/       log and GPU metrics of attempt N, in small numbered parts
outputs/      your results, refreshed while the job runs
files/        other files the script made in its folder (content/: in /content)
output.log    everything the script printed, written when the job ends
errors.log    why it failed and the last error, only if it failed
"""
import fcntl
import glob
import json
import os
import time

HOME = os.path.abspath(os.path.expanduser(os.environ.get("G4Q_HOME", "~/.g4q")))
JOBS = os.path.join(HOME, "jobs")
ACTIVE = ("PENDING", "SETUP", "RUNNING", "HELD")
RESULTS = ("outputs", "files", "content")


def init():
    os.makedirs(JOBS, mode=0o700, exist_ok=True)
    os.chmod(HOME, 0o700)


def path(job_id, *parts):
    return os.path.join(JOBS, str(job_id), *parts)


def write_json(file, data, mode=0o600):
    tmp = file + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, file)


def read_json(file):
    try:
        with open(file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def new_id():
    init()
    n = max([int(d) for d in os.listdir(JOBS) if d.isdigit()], default=0) + 1
    while True:
        try:
            os.mkdir(path(n), 0o700)
            return n
        except FileExistsError:
            n += 1


def load(job_id):
    return read_json(path(job_id, "job.json"))


def save(job):
    write_json(path(job["id"], "job.json"), job)


def all_jobs():
    if not os.path.isdir(JOBS):
        return []
    ids = sorted(int(d) for d in os.listdir(JOBS) if d.isdigit())
    return [j for j in map(load, ids) if j]


def event(job, text):
    with open(path(job["id"], "events.log"), "a") as f:
        f.write("[%s] %s\n" % (time.strftime("%m-%d %H:%M:%S"), text))


def mark(job_id, name):
    """Leave a request ("cancel" or "fetch") for the worker to pick up."""
    open(path(job_id, name), "w").close()


def marked(job_id, name):
    return os.path.exists(path(job_id, name))


def unmark(job_id, name):
    if marked(job_id, name):
        os.remove(path(job_id, name))


def parts(job_id, name, attempt=None):
    """Local part files of "log" or "metrics", oldest first."""
    runs = [attempt] if attempt else range(1, (load(job_id) or {}).get("attempt", 0) + 1)
    return [p for n in runs for p in sorted(glob.glob(path(job_id, "run%d" % n, name + ".[0-9]*[0-9]")))]


def read_parts(job_id, name, tail=None):
    """Join the parts; with tail, only about the last `tail` bytes."""
    chunks, size = [], 0
    for p in reversed(parts(job_id, name)):
        with open(p, errors="replace") as f:
            chunks.append(f.read())
        size += len(chunks[-1])
        if tail and size >= tail:
            break
    text = "".join(reversed(chunks))
    return text[-tail:] if tail else text


def metrics(job_id, tail=None):
    rows = []
    for line in read_parts(job_id, "metrics", tail).splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a part caught mid-write, or a cut first line
        if isinstance(row, dict):
            rows.append(row)
    return rows


def try_lock(block_seconds=0):
    """Return the open lock file if this process is now the only worker."""
    init()
    lock = open(os.path.join(HOME, "lock"), "a")
    end = time.time() + block_seconds
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except OSError:
            if time.time() >= end:
                lock.close()
                return None
            time.sleep(0.25)


def worker_alive():
    lock = try_lock()
    if lock is None:
        return True
    lock.close()
    return False
