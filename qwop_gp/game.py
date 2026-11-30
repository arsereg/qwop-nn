"""Playwright wrapper around the real QWOP game at foddy.net/legacy/Athletics.html.

The game files are fetched from foddy.net once and cached in ``game_cache/`` so that
parallel workers don't hammer the site. ``QWOP.min.js`` is patched on the fly so the
game instance is reachable from ``window.__qwop``; ``harness.js`` is injected to run
episodes.
"""
from __future__ import annotations

import os
import time
import urllib.parse
from pathlib import Path

from playwright.sync_api import Route, sync_playwright

GAME_URL = "https://foddy.net/legacy/Athletics.html"
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "game_cache"
HARNESS = (Path(__file__).resolve().parent / "harness.js").read_text()

READY_NEEDLE = 'ready:function(){var t=window.document.getElementById("gameContent")'
READY_PATCH = 'ready:function(){window.__qwop=this;var t=window.document.getElementById("gameContent")'

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "application/javascript",
    ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg",
    ".fnt": "text/plain", ".css": "text/css", ".parcel": "application/octet-stream",
}


def _cache_path(url: str) -> Path:
    p = urllib.parse.urlparse(url).path.lstrip("/") or "index.html"
    return CACHE_DIR / p


def _handle_route(route: Route) -> None:
    url = route.request.url
    host = urllib.parse.urlparse(url).netloc
    if not host.endswith("foddy.net"):
        route.abort()  # analytics, fonts, etc. — not needed
        return
    path = _cache_path(url)
    if path.is_file():
        body = path.read_bytes()
    else:
        try:
            resp = route.fetch()
        except Exception:
            route.abort()
            return
        if resp.status != 200:
            route.fulfill(response=resp)
            return
        body = resp.body()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: many workers fetch the game at once on a cold cache, and a
        # reader must never see a half-written file.
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(body)
        os.replace(tmp, path)
    if path.name == "QWOP.min.js":
        text = body.decode("utf-8")
        if READY_NEEDLE not in text:
            raise RuntimeError("Could not patch QWOP.min.js (game code changed?)")
        body = text.replace(READY_NEEDLE, READY_PATCH, 1).encode("utf-8")
    route.fulfill(status=200, body=body,
                  content_type=CONTENT_TYPES.get(path.suffix, "application/octet-stream"))


class QWOPGame:
    """One browser + one page running the real game."""

    def __init__(self, headless: bool = True, fast: bool = True):
        self._pw = self.browser = self.context = None
        try:
            self._start(headless, fast)
        except BaseException:
            # Stop Playwright if startup fails partway; otherwise the next attempt in
            # this process fails with "using Playwright Sync API inside the asyncio loop".
            self.close()
            raise

    def _start(self, headless: bool, fast: bool) -> None:
        self._pw = sync_playwright().start()
        args = ["--mute-audio", "--autoplay-policy=no-user-gesture-required"]
        if headless:
            args += ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        self.browser = self._pw.chromium.launch(headless=headless, args=args)
        self.context = self.browser.new_context(viewport={"width": 900, "height": 720})
        self.context.route("**/*", _handle_route)
        self.context.add_init_script(HARNESS)
        self.page = self.context.new_page()
        self.page.goto(GAME_URL, wait_until="load")
        self.page.wait_for_function("window.QH && window.QH.ready()", timeout=120_000)
        if fast:
            self.page.evaluate("QH.takeover()")

    def run_batch(self, sources: list[str], opts: dict) -> list[dict]:
        return self.page.evaluate("([s, o]) => QH.runBatch(s, o)", [sources, opts])

    def start_live(self, source: str, threshold: float, speed: float = 1.0) -> None:
        self.page.evaluate("([s, t, v]) => { QH.liveSpeed = v; return QH.startLive(s, t); }",
                           [source, threshold, speed])

    def live_state(self) -> dict:
        return self.page.evaluate("QH.liveState")

    def close(self) -> None:
        for obj, name in ((self.context, "close"), (self.browser, "close"), (self._pw, "stop")):
            if obj is None:
                continue
            try:
                getattr(obj, name)()
            except Exception:
                pass
        self._pw = self.browser = self.context = None


if __name__ == "__main__":  # quick smoke test: random-ish programs, timing
    g = QWOPGame()
    opts = {"maxSteps": 1500, "stallSteps": 300, "threshold": 0.3}
    srcs = ["return [f[1], f[2]];", "return [f[1], -f[2]];", "return [1, -1];", "return [0, 0];"]
    t0 = time.time()
    res = g.run_batch(srcs, opts)
    dt = time.time() - t0
    for s, r in zip(srcs, res):
        print(s, r)
    steps = sum(r["steps"] for r in res)
    print(f"{steps} steps in {dt:.2f}s -> {steps / dt:.0f} steps/s ({steps / dt * 0.04:.0f}x real time)")
    print("determinism:", g.run_batch(srcs[:1], opts)[0]["fitness"] == res[0]["fitness"])
    g.close()
