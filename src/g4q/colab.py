"""The only module that talks to Colab, always through the official `colab` CLI.

If a CLI update changes a message or a command, this is the file to fix.
Checked against google-colab-cli 0.8.1.
"""
import os
import re
import subprocess

BIN = os.environ.get("G4Q_COLAB", "colab")
PART = 20 * 1000 * 1000  # the CLI holds a whole file in memory, so send 20 MB pieces

SIGN_IN = "authorize colab-cli"
NO_ACCESS = re.compile(r"Backend rejected accelerator|unsupported value")
REFUSED = re.compile(r"Allocation refused")
ERROR = re.compile(r"Backend returned (HTTP 5\d\d)")
LIMITED = re.compile(r"Too Many Requests")
TIMED_OUT = re.compile(r"Allocation request .* timed out|ReadTimeout", re.S)
OFFLINE = re.compile(r"ConnectionError|ConnectTimeout|Max retries exceeded|NameResolution"
                     r"|TransportError|nodename nor servname|Connection aborted")


def env():
    return dict(os.environ, COLUMNS="250", COLAB_CLI_ASSIGN_RETRIES="0",
                COLAB_CLI_REQUEST_TIMEOUT="300")


def run(*args, timeout=600):
    """Run a command. Returns (succeeded, combined output)."""
    try:
        r = subprocess.run([BIN, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, errors="replace", env=env(),
                           timeout=timeout)
        return r.returncode == 0, r.stdout
    except subprocess.TimeoutExpired:
        return False, "ReadTimeout: `colab %s` took too long" % args[0]


def last_line(out):
    lines = [x for x in out.strip().splitlines() if x.strip()]
    return lines[-1].strip()[:300] if lines else "no message"


def sessions():
    """Return [(name, endpoint, hardware)], or None if Colab could not be asked."""
    ok, out = run("sessions")
    if not ok or SIGN_IN in out:
        return None
    return re.findall(r"^\[([^\]]+)\] (\S+) \| Hardware: (\S+)", out, re.M)


def new(session, gpu):
    """Ask for a GPU, or for a machine without one if `gpu` is "CPU". Returns (result, message).

    result: ok, refused, error, limited, offline, timeout, sign_in, no_access or unknown
    """
    ok, out = run("new", "-s", session, *([] if gpu == "CPU" else ["--gpu", gpu]), timeout=1500)
    if ok:
        return "ok", ""
    for result, found in (("sign_in", SIGN_IN in out), ("no_access", NO_ACCESS.search(out)),
                          ("limited", LIMITED.search(out)), ("refused", REFUSED.search(out)),
                          ("error", ERROR.search(out)), ("timeout", TIMED_OUT.search(out)),
                          ("offline", OFFLINE.search(out))):
        if found:
            return result, found[1] if result == "error" else last_line(out)
    return "unknown", last_line(out)


def stop(session):
    ok, out = run("stop", "-s", session)
    return ok or "not found" in out


def upload(session, local, remote):
    return run("upload", "-s", session, local, remote)


def download(session, remote, local):
    """Download to a temporary name first, so `local` is never half written."""
    ok, out = run("download", "-s", session, remote, local + ".part")
    if ok:
        os.replace(local + ".part", local)
    return ok, out


def install(session, requirements):
    return run("install", "-s", session, "-r", requirements, timeout=3600)


def start_script(session, file, log):
    """Start `file` in the notebook kernel and return the local process.

    --timeout 0 matters: by default the CLI gives up after 30 quiet seconds.
    """
    return subprocess.Popen([BIN, "exec", "-s", session, "-f", file, "--timeout", "0"],
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            env=env())


def usage():
    """Return {"balance", "rate"} in compute units, or None."""
    ok, out = run("usage")
    b = re.search(r"balance:\s*([\d.]+)", out)
    r = re.search(r"rate:\s*([\d.]+)", out)
    return {"balance": float(b[1]), "rate": float(r[1])} if ok and b and r else None
