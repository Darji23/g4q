#!/usr/bin/env python3
"""A stand-in for the `colab` CLI. Files in $FAKE decide how it behaves."""
import os
import shutil
import signal
import subprocess
import sys

F, a = os.environ["FAKE"], sys.argv[1:]
VM, SESSION = os.path.join(F, "vm"), os.path.join(F, "session")


def flag(name):
    return os.path.exists(os.path.join(F, name))


def take(name):
    """Use up one of the N failures written in a flag file."""
    if not flag(name):
        return False
    with open(os.path.join(F, name)) as f:
        n = int(f.read() or 0)
    if n > 0:
        with open(os.path.join(F, name), "w") as f:
            f.write(str(n - 1))
    return n > 0


def opt(name):
    return a[a.index(name) + 1] if name in a else None


def kill_vm():
    try:
        with open(os.path.join(F, "pid")) as f:
            pid = int(f.read())
        subprocess.run(["pkill", "-9", "-P", str(pid)])
        os.kill(pid, signal.SIGKILL)
    except (OSError, ValueError):
        pass


with open(os.path.join(F, "calls"), "a") as f:
    f.write(" ".join(a) + "\n")
current = open(SESSION).read() if flag("session") else ""
if flag("offline"):
    sys.exit("requests.exceptions.ConnectionError: Max retries exceeded")
if take("signed_out"):
    sys.exit("To authorize colab-cli, visit this URL in any browser:\nEOFError")

if a[0] == "usage":
    print("Current balance: 52.40 compute units\nUsage rate: %s/hr\nActive assignments: 0" % ("8.70" if current else "0.00"))
elif a[0] == "version":
    print("Version: fake")
elif a[0] == "new":
    gpu = opt("--gpu") or "CPU"
    if take("deny") or take("deny_" + gpu):
        sys.exit("[colab] Allocation refused (precondition failed). This can mean too many active sessions")
    if take("http503"):
        sys.exit("[colab] Backend returned HTTP 503 while allocating G4. If this is")
    if flag("reject") or flag("reject_" + gpu):
        sys.exit("[colab] Backend rejected accelerator 'G4'. You may not have quota")
    if take("stray"):
        open(os.path.join(F, "extra"), "w").write("gpu-stray")
        sys.exit("[colab] Allocation request for G4 timed out. Run `colab sessions`")
    if current:
        sys.exit("SECOND GPU REQUESTED")
    shutil.rmtree(VM, ignore_errors=True)
    os.makedirs(VM)
    with open(SESSION, "w") as f:
        f.write(opt("-s"))
    with open(os.path.join(F, "hardware"), "w") as f:
        f.write(gpu)
elif a[0] == "sessions":
    if current:
        hardware = open(os.path.join(F, "hardware")).read() if flag("hardware") else "G4"
        print("[%s] gpu-abc | Hardware: %s | Shape: STANDARD | Variant: GPU" % (current, hardware))
    if flag("extra"):
        print("[?] gpu-stray | Hardware: G4 | Shape: STANDARD | Variant: GPU")
    if not current and not flag("extra"):
        print("[colab] No active sessions found on server.")
elif a[0] == "stop":
    if take("bad_stop"):
        sys.exit("requests.exceptions.ConnectionError: Max retries exceeded")
    if opt("-s") not in (current, "gpu-abc") or not current:
        sys.exit("[colab] Session not found.")
    kill_vm()
    os.remove(SESSION)
elif current != opt("-s"):
    sys.exit("[colab] Session '%s' not found." % opt("-s"))
elif a[0] == "upload":
    if take("bad_upload"):
        sys.exit("[colab] Upload failed: 500")
    shutil.copy(a[3], a[4].replace("/content", VM))
elif a[0] == "download":
    src = a[3].replace("/content", VM)
    if not os.path.exists(src) or (flag("no_sync") and "/sync." in src) or (flag("no_log") and "/log." in src):
        sys.exit("[colab] Download failed: File or directory not found")
    shutil.copy(src, a[4])
    if "/sync." in src and take("corrupt"):
        open(a[4], "ab").write(b"x")
elif a[0] == "install":
    if flag("bad_install"):
        sys.exit("No matching distribution found for nope")
elif a[0] == "exec":
    p = subprocess.Popen([sys.executable, opt("-f")], env=dict(os.environ, G4Q_ROOT=VM), start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=open(os.path.join(F, "vm.log"), "w"), stderr=subprocess.STDOUT)
    with open(os.path.join(F, "pid"), "w") as f:
        f.write(str(p.pid))
    if flag("drop"):
        sys.exit("RuntimeError: Connection was lost.")
    code = p.wait()
    print(open(os.path.join(F, "vm.log")).read())
    sys.exit(code)
