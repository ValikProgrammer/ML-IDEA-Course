"""One command to work on the whole course in the browser.

    /home/vector/Desktop/NUP/ML/venv/bin/python start.py

Starts, all bound to localhost only:
  * Jupyter Lab   (opens the task.ipynb tasks)
  * a task index  http://localhost:8000   (every task, one click to open it)
  * marimo, started on demand: clicking a task.py task launches a marimo for
    that task, with the task's own folder as working directory (the tasks read
    xinputs.npz by relative path, so marimo must not run from the course root)
and opens the index in your browser. Ctrl+C stops everything.

Jupyter and marimo run without a login token -- fine for a single-user
machine because they only listen on 127.0.0.1.
"""

import html
import http.server
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
INDEX_PORT = 8000
JUPYTER_PORT = None  # chosen at start-up (first free port from 8888)
MARIMO_PROCS = {}    # task.py relpath -> (process, port)
ENV = {}
LOCK = threading.Lock()
SKIP_DIRS = {".venv", "venv", ".idea", "__pycache__", ".ipynb_checkpoints", "utils"}


def free_port(start):
    port = start
    while True:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1


def wait_for_port(port, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.3)
    return False


def marimo_url(rel):
    """Start (or reuse) a marimo server for this task.py; return its URL."""
    with LOCK:
        proc, port = MARIMO_PROCS.get(rel, (None, None))
        if proc is None or proc.poll() is not None:
            task_py = (ROOT / rel).resolve()
            if ROOT not in task_py.parents or task_py.name != "task.py":
                raise ValueError("not a task file")
            port = free_port(2718)
            proc = subprocess.Popen(
                [sys.executable, "-m", "marimo", "edit", "--headless", "--no-token",
                 "--host=127.0.0.1", f"--port={port}", task_py.name],
                cwd=task_py.parent, env=ENV,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            MARIMO_PROCS[rel] = (proc, port)
            wait_for_port(port)
    return f"http://localhost:{port}/"


def lesson_order(name):
    m = re.match(r"(\d+)\.", name)
    return (int(m.group(1)) if m else 10**6, name)


def collect_tasks():
    """[(course, [(lesson_name, kind, relpath, status), ...]), ...] in course order."""
    info = yaml.safe_load((ROOT / "course-info.yaml").read_text())
    courses = []
    for course in info.get("content", []):
        lessons = []
        course_dir = ROOT / course
        if not course_dir.is_dir():
            continue
        for task_dir in sorted(
            (p for p in course_dir.iterdir() if p.is_dir() and p.name not in SKIP_DIRS),
            key=lambda p: lesson_order(p.name),
        ):
            if (task_dir / "task.ipynb").is_file():
                kind, target = "jupyter", task_dir / "task.ipynb"
            elif (task_dir / "task.py").is_file():
                kind, target = "marimo", task_dir / "task.py"
            else:
                kind, target = "quiz", None
            status = ""
            task_info = task_dir / "task-info.yaml"
            if task_info.is_file():
                try:
                    status = (yaml.safe_load(task_info.read_text()) or {}).get("status", "")
                except yaml.YAMLError:
                    pass
            rel = str(target.relative_to(ROOT)) if target else ""
            lessons.append((task_dir.name, kind, rel, status))
        courses.append((course, lessons))
    return courses


def link(kind, rel):
    if kind == "jupyter":
        return f"http://localhost:{JUPYTER_PORT}/lab/tree/{urllib.parse.quote(rel)}"
    if kind == "marimo":
        return f"/marimo?path={urllib.parse.quote(rel)}"
    return ""


def render_index():
    out = [
        "<!doctype html><meta charset=utf-8><title>Mathematics in Deep Learning</title>",
        "<style>body{font:16px system-ui;max-width:760px;margin:2rem auto;padding:0 1rem}"
        "h2{margin-top:2rem}li{margin:.35rem 0}.k{color:#777;font-size:.85em;margin-left:.5rem}"
        ".Solved{color:#2a7}.Failed{color:#c33}</style>",
        "<h1>Mathematics in Deep Learning</h1>",
        f"<p><a href='http://localhost:{JUPYTER_PORT}/lab'>Jupyter Lab: all files</a> · "
        "<span class=k>task.py tasks start their own marimo on first click (takes a few seconds)</span></p>",
    ]
    for course, lessons in collect_tasks():
        out.append(f"<h2>{html.escape(course)}</h2><ul>")
        for name, kind, rel, status in lessons:
            label = html.escape(name)
            if kind == "quiz":
                out.append(f"<li>{label}<span class=k>quiz, answer it in the IDE</span></li>")
                continue
            cls = html.escape(status)
            out.append(
                f"<li><a href='{html.escape(link(kind, rel))}' target=_blank>{label}</a>"
                f"<span class=k>{kind}</span>"
                f"<span class='k {cls}'>{cls if cls and cls != 'Unchecked' else ''}</span></li>"
            )
        out.append("</ul>")
    return "\n".join(out).encode()


class IndexHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/marimo":
            rel = urllib.parse.parse_qs(parsed.query).get("path", [""])[0]
            try:
                target = marimo_url(rel)
            except ValueError:
                self.send_error(400)
                return
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()
            return
        body = render_index()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    global JUPYTER_PORT
    ENV.update(os.environ)
    ENV["PYTHONPATH"] = str(ROOT) + os.pathsep + ENV.get("PYTHONPATH", "")
    JUPYTER_PORT = free_port(8888)

    procs = [
        subprocess.Popen(
            [sys.executable, "-m", "jupyter", "lab", "--no-browser", "--ip=127.0.0.1",
             f"--port={JUPYTER_PORT}", "--ServerApp.port_retries=0",
             "--IdentityProvider.token=", "--ServerApp.password=",
             f"--ServerApp.root_dir={ROOT}"],
            cwd=ROOT, env=ENV),
    ]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", INDEX_PORT), IndexHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    wait_for_port(JUPYTER_PORT)
    url = f"http://localhost:{INDEX_PORT}/"
    print(f"\nTask index: {url}   (Ctrl+C to stop everything)\n")
    webbrowser.open(url)
    try:
        while procs[0].poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        procs += [p for p, _ in MARIMO_PROCS.values()]
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
