"""Command line for g4q."""
import argparse
import ast
import fnmatch
import json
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
gpu = "CPU"                        # CPU, T4, L4, G4, A100 or H100. "A100,L4" takes whichever is free first
requirements = ""                  # for example "requirements.txt"

# NAMES of API keys your script needs. Values come from your terminal or .env.
secrets = []                       # for example ["HF_TOKEN"]

# Files and folders not to send, on top of .git, .venv, .env and outputs.
exclude = []                       # for example ["data", "*.ckpt"]

hours = 0                          # stop the script after this many hours; 0 = no limit
every_minutes = 1                  # how often to ask for a GPU
sync_minutes = 15                  # how often results are copied to your Mac; 0 = only at the end
extra_mb = 2000                    # limit for files the script makes outside outputs/

# The GPU is released as soon as the results are on your Mac. If your Mac is asleep when
# the script ends, the GPU waits this many minutes for it, then releases itself.
linger_minutes = 30

# If Colab ends the session early, start again this many times, with the last
# copy of the results put back. Only useful if your script resumes from them.
retries = 0
"""
DEFAULTS = tomllib.loads(TEMPLATE)
GPUS = ("CPU", "T4", "L4", "G4", "A100", "H100")
INTERACTIVE = re.compile(r"drive\.mount|files\.upload|userdata\.get|(?<![\w.])input\(")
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


def find_secrets(names, folders):
    """Take each key from the environment, or else from a .env file in one of the folders."""
    values = {}
    for env_file in (os.path.join(d, ".env") for d in folders):
        if not os.path.exists(env_file):
            continue
        with open(env_file) as f:
            for line in f:
                m = re.match(r"\s*(?:export\s+)?(\w+)\s*=\s*(.*?)\s*$", line)
                if m:
                    values.setdefault(m[1], m[2].strip("\"'"))
    found = {n: os.environ.get(n) or values.get(n) for n in names}
    missing = [n for n, v in found.items() if not v]
    if missing:
        die("no value for %s. Add it to .env or export it first" % ", ".join(missing))
    return found


def source(file):
    """The Python code in a script or notebook, as a list of separately parseable pieces."""
    with open(file, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if not file.endswith(".ipynb"):
        return [text]
    try:
        nb = json.loads(text)
        cells = nb["cells"]
        language = nb.get("metadata", {}).get("kernelspec", {}).get("language", "python")
    except (ValueError, KeyError, TypeError, AttributeError):
        die("%s is not a valid notebook" % file)
    if language.lower() != "python":
        die("%s is a %s notebook; only Python ones can run" % (file, language))
    code = ["".join(c.get("source", "")) for c in cells if c.get("cell_type") == "code"]
    return [re.sub(r"(?m)^(\s*)[!%].*$", r"\1pass", c) for c in code]


def local_imports(script):
    """Files and packages next to the script that it imports, directly or through each other."""
    folder, found, todo = os.path.dirname(script), [], [script]
    while todo:
        names = set()
        for code in source(todo.pop()):
            try:
                tree = ast.parse(code)
            except (SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names |= {n.name.split(".")[0] for n in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names.add(node.module.split(".")[0])
        for name in sorted(names):
            path = os.path.join(folder, name)
            if os.path.isdir(path):
                files = [os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs if f.endswith(".py")]
            else:
                path += ".py"
                files = [path] if os.path.isfile(path) else []
            if files and path != script and path not in found:
                found.append(path)
                todo += files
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
            t.add(f, os.path.basename(os.path.normpath(f)), filter=keep)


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
    opt = dict(DEFAULTS, **(cfg or {}))
    for key in ("gpu", "requirements", "hours", "every_minutes", "sync_minutes", "retries", "linger_minutes"):
        if getattr(a, key) is not None:
            opt[key] = getattr(a, key)
    if a.script:
        opt.update(script=a.script, args=a.args)
    script = os.path.abspath(os.path.join(folder, os.path.expanduser(opt["script"])))
    inside = os.path.relpath(script, folder)
    # Send the whole folder if it is a g4q project, else just the script and what it imports.
    whole = bool(a.project) or (cfg is not None and not inside.startswith(".."))
    secrets = find_secrets(dict.fromkeys(opt["secrets"] + a.secret), [folder, os.path.dirname(script)])
    if whole and inside.startswith(".."):
        die("the script must be inside " + folder)
    req = os.path.join(folder, opt["requirements"]) if opt["requirements"] else None
    for f in [script, req]:
        if f and not os.path.isfile(f):
            die("file not found: " + f)
    for f in a.file:
        if not os.path.exists(f):
            die("file not found: " + f)
    if not script.endswith((".py", ".ipynb")):
        die("only .py and .ipynb files can run. The README shows how to run .sh files")
    if script.endswith(".ipynb") and opt["args"]:
        die("a notebook cannot take arguments")
    gpus = list(dict.fromkeys(g.strip().upper() for g in opt["gpu"].split(",") if g.strip()))
    for g in gpus or [opt["gpu"]]:
        if g not in GPUS:
            die("unknown GPU '%s'. Known: %s" % (g, ", ".join(GPUS)))
    asks = sorted({m.rstrip("(") for code in source(script) for m in INTERACTIVE.findall(code)})
    if asks:
        print("Note: %s needs you in a browser, so it will probably fail in a queued job. Send "
              "files with -f, and API keys with -s." % ", ".join(asks))
    extra = a.file + ([] if whole else local_imports(script))
    if extra:
        print("Sending with it: " + ", ".join(os.path.basename(os.path.normpath(f)) for f in extra))
    if opt["linger_minutes"] < 1 or opt["extra_mb"] < 0:
        die("linger_minutes must be at least 1, and extra_mb cannot be negative")
    if opt["every_minutes"] < 1 or opt["sync_minutes"] < 0 or opt["hours"] < 0 or opt["retries"] < 0:
        die("every_minutes must be at least 1, and the other numbers cannot be negative")
    if not shutil.which(colab.BIN):
        die("`colab` is not installed. Run: brew install google-colab-cli")
    # In the foreground, so that a first sign-in can ask for its code here.
    if subprocess.run([colab.BIN, "usage"]).returncode != 0:
        die("Colab did not answer. Check your connection, then try: colab usage")

    n = store.new_id()
    try:
        pack(store.path(n, "in.tar.gz"), folder if whole else None, script, extra, opt["exclude"])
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
        project=os.path.basename(folder) if whole else "", gpu=" or ".join(gpus),
        gpus=gpus, linger_minutes=opt["linger_minutes"], extra_mb=opt["extra_mb"],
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
    return n


def cmd_run(a):
    a.id, a.follow = cmd_submit(a), True
    print("Ctrl-C stops watching, not the job. To stop the job: g4q cancel %d" % a.id)
    cmd_log(a)


def describe(job):
    if job["state"] == "PENDING" and job["tries"]:
        left = max(0, job.get("next_try", 0) - time.time())
        return "%s (try %d, next in %d s)" % (job["note"], job["tries"], left)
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
    live = a.follow and sys.stdout.isatty()
    shown = {"events": 0, "log": 0}
    while True:
        # Check the state first, so the last lines are never missed.
        job = need(a.id)
        over = job["state"] not in store.ACTIVE and (job.get("ended") or not store.worker_alive())
        with open(store.path(a.id, "events.log"), "a+", errors="replace") as f:
            f.seek(0)
            texts = {"events": f.read(), "log": store.read_parts(a.id, "log")}
        for name, text in texts.items():
            new = text[shown[name]:]
            if new:
                sys.stdout.write(("\r\033[K" if live else "") + new)
            shown[name] = len(text)
        if live and job["state"] == "PENDING":
            sys.stdout.write("\r\033[K" + describe(job))
        sys.stdout.flush()
        if over or not a.follow:
            break
        time.sleep(2)
    print("-" * 60 + "\n%s  %s" % (job["state"], describe(job)))
    if over:
        print("Everything from this job is in " + store.path(a.id))


def cmd_cancel(a):
    job = need(a.id)
    if job["state"] not in store.ACTIVE:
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


def options(s):
    s.add_argument("-p", "--project", metavar="FOLDER", help="send this folder (default: this one, if it has g4q.toml)")
    s.add_argument("-f", "--file", action="append", default=[], help="extra file or folder to send (repeatable)")
    s.add_argument("-r", "--requirements", help="requirements file to install first")
    s.add_argument("-s", "--secret", action="append", default=[], metavar="NAME", help="API key to pass, by name (repeatable)")
    s.add_argument("--gpu", help="CPU (default), T4, L4, G4, A100 or H100; A100,L4 takes whichever is free first")
    s.add_argument("--hours", type=float, help="stop the script after this many hours")
    s.add_argument("--every", type=float, dest="every_minutes", metavar="MIN", help="minutes between requests for a GPU (default 1)")
    s.add_argument("--sync", type=float, dest="sync_minutes", metavar="MIN", help="minutes between copies of the results (default 15)")
    s.add_argument("--retries", type=int, help="restarts allowed if Colab ends the session (default 0)")
    s.add_argument("--linger", type=float, dest="linger_minutes", metavar="MIN", help="if your Mac is asleep when the script ends, release the GPU after this long (default 30)")
    s.add_argument("script", nargs="?")
    s.add_argument("args", nargs=argparse.REMAINDER, help="passed to your script")


def parser():
    p = argparse.ArgumentParser(prog="g4q", description="A SLURM-style queue and monitor for Google Colab GPUs.")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND", required=True)

    def add(name, fn, text):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        return s

    add("init", cmd_init, "create g4q.toml in this folder")
    options(add("run", cmd_run, "queue a .py or .ipynb file and watch it; put g4q options before the file name"))
    options(add("submit", cmd_submit, "queue a job without watching it; put g4q options before the file name"))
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
