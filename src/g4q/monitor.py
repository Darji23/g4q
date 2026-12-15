"""The local dashboard: a read-only web server on your own machine."""
import functools
import http.server
import json
import os
import re
import time
import webbrowser

from g4q import store

PAGE = os.path.join(os.path.dirname(__file__), "monitor.html")
POINTS = 400
FIELDS = ("gpu", "mem", "mem_total", "temp", "power", "ram", "ram_total")
LOSS = re.compile(r"(?<![\w-])(?<!val )(?<!test )(?<!eval )(?<!validation )(?:train_)?loss"
                  r"[\"']?\s*[:=]?\s*(\d+\.?\d*(?:e[-+]?\d+)?)", re.I)


def thin(rows):
    """Average neighbours so that a long job still gives at most POINTS rows."""
    size = max(1, -(-len(rows) // POINTS))
    out = []
    for i in range(0, len(rows), size):
        group = rows[i:i + size]
        row = {"t": group[-1]["t"]}
        for key in FIELDS:
            values = [g[key] for g in group if key in g]
            if values:
                row[key] = round(sum(values) / len(values), 1)
        out.append(row)
    return out


@functools.lru_cache(maxsize=4096)
def losses_in(file, size, mtime):
    with open(file, errors="replace") as f:
        return [float(x) for x in LOSS.findall(f.read())]


def losses(job_id):
    values = []
    for p in store.parts(job_id, "log"):
        s = os.stat(p)
        values += losses_in(p, s.st_size, s.st_mtime_ns)
    size = max(1, -(-len(values) // POINTS))
    return [[i + 1, values[i]] for i in range(size - 1, len(values), size)]


def state():
    jobs = []
    for j in reversed(store.all_jobs()):
        jobs.append({k: j.get(k) for k in (
            "id", "state", "note", "script", "args", "project", "gpu", "submitted", "started",
            "ended", "tries", "next_try", "attempt", "retries", "synced", "warned")})
    return {"now": time.time(), "worker": store.worker_alive(), "jobs": jobs,
            "account": store.read_json(os.path.join(store.HOME, "account.json"))}


def detail(job_id):
    if not store.load(job_id):
        return None
    rows = store.metrics(job_id)
    try:
        with open(store.path(job_id, "events.log"), errors="replace") as f:
            events = f.read()[-8000:]
    except OSError:
        events = ""
    return {"id": job_id, "metrics": thin(rows), "last": rows[-1] if rows else None,
            "loss": losses(job_id), "log": store.read_parts(job_id, "log", 60000),
            "events": events, "outputs": store.path(job_id, "outputs")}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        # Refuse other host names, so a web page cannot reach this server by DNS tricks.
        if self.headers.get("Host", "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
            return self.reply(403, "text/plain", b"forbidden")
        if self.path == "/":
            with open(PAGE, "rb") as f:
                return self.reply(200, "text/html; charset=utf-8", f.read())
        data = None
        if self.path == "/api/state":
            data = state()
        elif m := re.fullmatch(r"/api/job/(\d+)", self.path):
            data = detail(int(m[1]))
        if data is None:
            return self.reply(404, "text/plain", b"not found")
        self.reply(200, "application/json", json.dumps(data).encode())

    def reply(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def serve(port, browser):
    for p in range(port, port + 10):
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("g4q: no free port near %d" % port)
    url = "http://127.0.0.1:%d" % p
    print("Monitor: %s  (Ctrl-C closes it; your jobs keep running)" % url)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
