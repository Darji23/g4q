"""Shared by the check_*.py files: connect, print what the machine is, always disconnect.

Each check makes ONE request, through the same code g4q uses. A check that connects
uses a small amount of compute units, until the runtime is deleted at the end.
"""
import os
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from g4q import colab  # noqa: E402

HINTS = {
    "error": "Colab gave no reason. If this GPU works in the browser, it is a known problem of the CLI:\n"
             "https://github.com/googlecolab/google-colab-cli/issues/282",
    "refused": "Too many active runtimes, or a usage or capacity limit. See: colab sessions",
    "no_access": "Your Colab plan does not include this hardware.",
    "sign_in": "Run `colab usage` and sign in, then try again.",
    "offline": "Colab could not be reached. Check your connection.",
}


def say(text):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), text), flush=True)


def disconnect(name, before):
    """Delete our runtime and check with Colab that it is gone. Returns whether it is."""
    for _ in range(5):
        colab.stop(name)
        now = colab.sessions()
        if now is not None and not any(s[0] == name for s in now):
            break
        time.sleep(3)
    else:
        say("WARNING: the runtime may still be on. Run: colab stop -s " + name)
        return False
    say("Disconnected: our runtime is not on Colab's list")
    known = {s[1] for s in before or []}
    for other, endpoint, hardware in now:
        if before is not None and other == "?" and endpoint not in known:
            say("WARNING: a new %s runtime appeared. If it is not yours, run: colab stop -s %s"
                % (hardware, endpoint))
            return False
    use = colab.usage()
    if use:
        say("%.2f compute units left, using %.2f an hour now" % (use["balance"], use["rate"]))
    return True


def check(hardware):
    name = "g4q-check-%s-%s" % (hardware.lower(), uuid.uuid4().hex[:4])
    before = colab.sessions()
    good = False
    try:
        say("Asking Colab for: " + hardware)
        began = time.time()
        result, message = colab.new(name, hardware)
        took = time.time() - began
        if result == "ok":
            say("Connected after %.0f seconds" % took)
            good, out = colab.run("exec", "-s", name, "-f", os.path.join(HERE, "machine_info.py"),
                                  "--timeout", "120", timeout=300)
            print(out.rstrip())
        else:
            say("NOT connected after %.0f seconds. Colab's answer: %s (%s)" % (took, message, result))
            if result in HINTS:
                print(HINTS[result])
    except KeyboardInterrupt:
        say("Stopped by you")
    finally:
        gone = disconnect(name, before)
    print("\nRESULT %s: %s" % (hardware, "OK" if good and gone else "FAILED"))
    sys.exit(0 if good and gone else 1)
