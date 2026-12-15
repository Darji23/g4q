"""Command line for g4q."""
import argparse
import fnmatch
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib

from g4q import colab, store, worker

CONFIG = "g4q.toml"
TEMPLATE = """\
# Settings for `g4q submit`, run from this folder.

script = "train.py"
args = []                          # for example ["--epochs", "3"]
gpu = "G4"                         # G4, L4, T4, A100 or H100
requirements = ""                  # for example "requirements.txt"

# NAMES of API keys your script needs. Values come from your terminal or .env.
secrets = []                       # for example ["HF_TOKEN"]

# Files and folders not to send, on top of .git, .venv, .env and outputs.
exclude = []                       # for example ["data", "*.ckpt"]

hours = 0                          # stop the script after this many hours; 0 = no limit
every_minutes = 5                  # how often to ask for a GPU
sync_minutes = 15                  # how often outputs/ is copied to your Mac; 0 = only at the end

# If Colab ends the session early, start again this many times, with the last
# copy of outputs/ put back. Only useful if your script resumes from outputs/.
retries = 0
"""
DEFAULTS = tomllib.loads(TEMPLATE)
SKIP = [".git", ".venv", "venv", "__pycache__", "node_modules", "outputs", ".env", ".env.*",
        ".DS_Store", ".ipynb_checkpoints", "*.pem", "id_rsa", "id_ed25519"]
PLIST = os.path.expanduser("~/Library/LaunchAgents/com.g4q.queue.plist")


def die(text):
    sys.exit("g4q: " + text)


def need(job_id):
    return store.load(job_id) or die("there is no job %d" % job_id)


def read_config(folder):
    file = os.path.join(folder, CONFIG)
    if not os.path.exists(file):
        return None
    try:
        with open(file, "rb") as f:
            cfg = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        die("%s is not valid: %s" % (file, e))
    for key, value in cfg.items():
        if key not in DEFAULTS:
            die("%s: unknown setting '%s'. Known: %s" % (CONFIG, key, ", ".join(DEFAULTS)))
        want = (int, float) if isinstance(DEFAULTS[key], int) else type(DEFAULTS[key])
        if not isinstance(value, want) or isinstance(value, bool):
            die("%s: '%s' has the wrong type" % (CONFIG, key))
    return cfg


def find_secrets(names, folder):
    """Take each key from the environment, or else from the project's .env file."""
    values, env_file = {}, os.path.join(folder, ".env")
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                m = re.match(r"\s*(?:export\s+)?(\w+)\s*=\s*(.*?)\s*$", line)
                if m:
                    values[m[1]] = m[2].strip("\"'")
    found = {n: os.environ.get(n) or values.get(n) for n in names}
    missing = [n for n, v in found.items() if not v]
    if missing:
        die("no value for %s. Add it to .env or export it first" % ", ".join(missing))
    return found


def pack(file, folder, script, extra, exclude):
    """Copy the code now, like sbatch, so later edits do not change a queued job."""
    rules = SKIP + [e.rstrip("/") for e in exclude]

    def keep(info):
        rel = os.path.normpath(info.name)
        if any(fnmatch.fnmatch(rel, r) or fnmatch.fnmatch(os.path.basename(rel), r) for r in rules):
            return None
        return info

    with tarfile.open(file, "w:gz") as t:
        if folder:
            t.add(folder, ".", filter=keep)
        else:
            t.add(script, os.path.basename(script))
        for f in extra:
            t.add(f, os.path.basename(f))


def cmd_init(_):
    if os.path.exists(CONFIG):
        die(CONFIG + " already exists")
    with open(CONFIG, "w") as f:
        f.write(TEMPLATE)
    print("Created %s. Set `script` in it, then run: g4q submit" % CONFIG)


def cmd_submit(a):
    folder = os.path.abspath(a.project or ".")
    cfg = read_config(folder)
    if cfg is None and not a.script:
        die("give a script, or run `g4q init` in your project first")
    whole = bool(a.project) or cfg is not None  # else: send just the one script
    opt = dict(DEFAULTS, **(cfg or {}))
    for key in ("gpu", "requirements", "hours", "every_minutes", "sync_minutes", "retries"):
        if getattr(a, key) is not None:
            opt[key] = getattr(a, key)
    if a.script:
        opt.update(script=a.script, args=a.args)
    secrets = find_secrets(dict.fromkeys(opt["secrets"] + a.secret), folder)
    script = os.path.join(folder, opt["script"])
    inside = os.path.relpath(script, folder)
    if whole and inside.startswith(".."):
        die("the script must be inside " + folder)
    req = os.path.join(folder, opt["requirements"]) if opt["requirements"] else None
    for f in [script, req] + a.file:
        if f and not os.path.isfile(f):
            die("file not found: " + f)
    if not script.endswith(".py"):
        die("only .py scripts can be queued. The README shows how to run notebooks and .sh files")
    if opt["gpu"].upper() not in ("G4", "L4", "T4", "A100", "H100"):
        die("unknown GPU " + opt["gpu"])
    if opt["every_minutes"] < 1 or opt["sync_minutes"] < 0 or opt["hours"] < 0 or opt["retries"] < 0:
        die("every_minutes must be at least 1, and the other numbers cannot be negative")
    if not shutil.which(colab.BIN):
        die("`colab` is not installed. Run: brew install google-colab-cli")
    # In the foreground, so that a first sign-in can ask for its code here.
    if subprocess.run([colab.BIN, "usage"]).returncode != 0:
        die("Colab did not answer. Check your connection, then try: colab usage")

    n = store.new_id()
    try:
        pack(store.path(n, "in.tar.gz"), folder if whole else None, script, a.file, opt["exclude"])
        size = os.path.getsize(store.path(n, "in.tar.gz")) / 1e6
        if size > 2000:
            die("that is %.0f MB of code and data. Use `exclude`, and download big data "
                "inside the script" % size)
        if req:
            shutil.copy(req, store.path(n, "requirements.txt"))
        if secrets:
            store.write_json(store.path(n, "secrets.json"), secrets)
    except BaseException:
        shutil.rmtree(store.path(n))
        raise
    store.save(dict(
        id=n, script=inside if whole else os.path.basename(script), args=opt["args"],
        project=os.path.basename(folder) if whole else "", gpu=opt["gpu"].upper(),
        requirements=bool(req), hours=opt["hours"], every_minutes=opt["every_minutes"],
        sync_minutes=opt["sync_minutes"], retries=opt["retries"], state="PENDING",
        note="queued", submitted=time.time(), session=None, attempt=0, tries=0,
        setup_failures=0, sync_version=0, warned=[]))
    worker.start()
    print("Submitted job %d (%.1f MB). Follow it with `g4q log %d -f` or `g4q monitor`."
          % (n, size, n))
    if size > 100:
        print("That is a big upload. Use `exclude` in %s if it has files the job does not need."
              % CONFIG)


def describe(job):
    if job["state"] == "PENDING" and job["tries"]:
        left = max(0, job.get("next_try", 0) - time.time())
        return "%s (try %d, next in %d min)" % (job["note"], job["tries"], round(left / 60))
    if job["state"] == "RUNNING" and not job["note"]:
        rows = store.metrics(job["id"], 4000)
        if rows and "gpu" in rows[-1]:
            m = rows[-1]
            return "GPU %d%%, memory %.0f of %.0f GB" % (
                m["gpu"], m.get("mem", 0) / 1024, m.get("mem_total", 0) / 1024)
    return job["note"]


def cmd_list(_):
    jobs = store.all_jobs()
    print("%-4s %-10s %-5s %-12s %-24s %s" % ("ID", "STATE", "GPU", "SUBMITTED", "SCRIPT", "NOTE"))
    for j in jobs:
        print("%-4d %-10s %-5s %-12s %-24s %s" % (
            j["id"], j["state"], j["gpu"],
            time.strftime("%m-%d %H:%M", time.localtime(j["submitted"])),
            j["script"][-24:], describe(j)))
    if any(j["state"] in store.ACTIVE for j in jobs) and not store.worker_alive():
        print("\nThe queue is not running. Start it with: g4q start")


def cmd_log(a):
    need(a.id)
    with open(store.path(a.id, "events.log")) as f:
        print(f.read(), end="")
    print("-" * 60)
    shown = 0
    while True:
        # Check the state first, so the last lines are never missed.
        ended = need(a.id)["state"] not in store.ACTIVE
        text = store.read_parts(a.id, "log")
        sys.stdout.write(text[shown:])
        sys.stdout.flush()
        shown = len(text)
        if ended or not a.follow:
            break
        time.sleep(2)
    job = need(a.id)
    print("-" * 60 + "\n%s  %s" % (job["state"], describe(job)))


def cmd_cancel(a):
    job = need(a.id)
    if job["state"] not in store.ACTIVE + ("HELD",):
        die("job %d is already %s" % (a.id, job["state"]))
    store.mark(a.id, "cancel")
    worker.start()
    print("Cancelling job %d. Its GPU, if it has one, will be released." % a.id)


def cmd_fetch(a):
    if need(a.id)["state"] != "HELD":
        die("job %d is not waiting for a download" % a.id)
    store.mark(a.id, "fetch")
    worker.start()
    print("Trying again. Follow it with: g4q log %d -f" % a.id)


def cmd_start(_):
    worker.start()
    print("The queue is running.")


def cmd_autostart(a):
    if sys.platform != "darwin":
        die("autostart is only for macOS")
    target = "gui/%d" % os.getuid()
    subprocess.run(["launchctl", "bootout", target, PLIST], stderr=subprocess.DEVNULL)
    if a.switch == "off":
        if os.path.exists(PLIST):
            os.remove(PLIST)
        print("Autostart is off.")
        return
    store.init()
    os.makedirs(os.path.dirname(PLIST), exist_ok=True)
    with open(PLIST, "wb") as f:
        plistlib.dump(plist(), f)
    if subprocess.run(["launchctl", "bootstrap", target, PLIST]).returncode != 0:
        die("macOS refused to load " + PLIST)
    print("Autostart is on: the queue restarts at login, and within 5 minutes if it stops.")


def plist():
    log = os.path.join(store.HOME, "worker.log")
    return {"Label": "com.g4q.queue", "ProgramArguments": worker.command(), "RunAtLoad": True,
            "StartInterval": 300, "WorkingDirectory": store.HOME, "StandardOutPath": log,
            "StandardErrorPath": log, "EnvironmentVariables": {
                "PATH": os.environ["PATH"], "G4Q_HOME": store.HOME}}


def cmd_doctor(_):
    good = True

    def check(ok, yes, no):
        nonlocal good
        good = good and bool(ok)
        print(("ok    " + yes) if ok else ("FIX   " + no))
        return ok

    if check(shutil.which(colab.BIN), "colab is installed",
             "colab is missing. Run: brew install google-colab-cli"):
        print("      " + colab.last_line(colab.run("version")[1]))
        use = colab.usage()
        if check(use, "signed in to Colab", "cannot read your account. Run: colab usage"):
            check(use["balance"] > 0, "%.1f compute units left" % use["balance"],
                  "you have no compute units left")
        listed = colab.sessions() or []
        ours = {j.get("session") for j in store.all_jobs()}
        for name, endpoint, hardware in listed:
            print("      active on Colab: %s %s%s" % (
                hardware, name if name != "?" else endpoint,
                "" if name in ours else "  (not started by g4q)"))
    waiting = [j for j in store.all_jobs() if j["state"] in store.ACTIVE]
    if waiting:
        check(store.worker_alive(), "the queue is running", "the queue is stopped. Run: g4q start")
    for j in store.all_jobs():
        if j["state"] == "HELD":
            check(False, "", "job %d holds a GPU. Run: g4q fetch %d" % (j["id"], j["id"]))
    sys.exit(0 if good else 1)


def cmd_monitor(a):
    from g4q import monitor
    monitor.serve(a.port, not a.no_browser)


def parser():
    p = argparse.ArgumentParser(prog="g4q", description="A SLURM-style queue and monitor for Google Colab GPUs.")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND", required=True)

    def add(name, fn, text):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        return s

    add("init", cmd_init, "create g4q.toml in this folder")
    s = add("submit", cmd_submit, "queue a job; put g4q options before the script name")
    s.add_argument("-p", "--project", metavar="FOLDER", help="send this folder (default: this one, if it has g4q.toml)")
    s.add_argument("-f", "--file", action="append", default=[], help="extra file to send (repeatable)")
    s.add_argument("-r", "--requirements", help="requirements file to install first")
    s.add_argument("-s", "--secret", action="append", default=[], metavar="NAME", help="API key to pass, by name (repeatable)")
    s.add_argument("--gpu", help="G4 (default), L4, T4, A100 or H100")
    s.add_argument("--hours", type=float, help="stop the script after this many hours")
    s.add_argument("--every", type=float, dest="every_minutes", metavar="MIN", help="minutes between requests for a GPU (default 5)")
    s.add_argument("--sync", type=float, dest="sync_minutes", metavar="MIN", help="minutes between copies of outputs/ (default 15)")
    s.add_argument("--retries", type=int, help="restarts allowed if Colab ends the session (default 0)")
    s.add_argument("script", nargs="?")
    s.add_argument("args", nargs=argparse.REMAINDER, help="passed to your script")
    add("list", cmd_list, "show all jobs")
    s = add("log", cmd_log, "show a job's history and output")
    s.add_argument("id", type=int)
    s.add_argument("-f", "--follow", action="store_true", help="keep following")
    add("cancel", cmd_cancel, "cancel a job and release its GPU").add_argument("id", type=int)
    add("fetch", cmd_fetch, "retry the download of a HELD job").add_argument("id", type=int)
    s = add("monitor", cmd_monitor, "open the live dashboard in your browser")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")
    add("start", cmd_start, "start the queue if it is not running")
    add("autostart", cmd_autostart, "start the queue at login (macOS)").add_argument("switch", choices=["on", "off"])
    add("doctor", cmd_doctor, "check that everything is set up")
    return p


def main():
    if sys.argv[1:] == ["_worker"]:
        return worker.main()
    a = parser().parse_args()
    try:
        a.fn(a)
    except KeyboardInterrupt:
        print()
    except BrokenPipeError:
        os._exit(0)
