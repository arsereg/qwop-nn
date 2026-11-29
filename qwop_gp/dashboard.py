"""Tiny local web dashboard (stdlib only): live stats, STOP button, watch-best button."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HTML = (Path(__file__).resolve().parent / "dashboard.html").read_bytes()
ROOT = Path(__file__).resolve().parent.parent


def serve(state, run_dir: Path, port: int) -> ThreadingHTTPServer:
    watchers: list[subprocess.Popen] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the console clean
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, HTML, "text/html; charset=utf-8")
            elif self.path.startswith("/api/state"):
                self._send(200, json.dumps(state.snapshot()).encode())
            elif self.path.startswith("/api/brain"):
                with state.lock:
                    brain = state.brain
                    body = json.dumps({"id": state.brain_id, **(brain or {})}).encode()
                self._send(200 if brain else 404, body)
            else:
                self._send(404, b"{}")

        def do_POST(self):
            if self.path == "/api/stop":
                if not state.stop_requested:
                    state.stop_requested = True
                    state.phase = "stopping after this generation"
                    state.say("STOP requested from dashboard - finishing current generation...")
                self._send(200, b'{"ok":true}')
            elif self.path.startswith("/api/brain"):
                kind = "best" if "kind=best" in self.path else "random"
                state.brain_request = kind
                self._send(200, b'{"ok":true}')
            elif self.path == "/api/watch":
                best = run_dir / "best.json"
                if not best.exists():
                    self._send(409, b'{"ok":false,"error":"no best program yet"}')
                    return
                watchers[:] = [w for w in watchers if w.poll() is None]
                if len(watchers) >= 2:
                    self._send(429, b'{"ok":false,"error":"two replay windows are already open"}')
                    return
                watchers.append(subprocess.Popen(
                    [sys.executable, str(ROOT / "watch.py"), "--best", str(best)], cwd=str(ROOT)))
                state.say("opened a browser window replaying the current best program")
                self._send(200, b'{"ok":true}')
            else:
                self._send(404, b"{}")

    srv = None
    for p in range(port, port + 20):  # fall back to the next free port if busy
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f"no free port in {port}-{port + 19} for the dashboard")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
