"""Parallel evaluation: N worker processes, each owning its own headless Chromium
running the real game. Programs are sent in chunks; results come back in order."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
import traceback


def _worker_main(wid: int, tasks: mp.Queue, results: mp.Queue, ready: mp.Queue) -> None:
    # Own session: a Ctrl+C in the terminal must not kill the browsers mid-generation;
    # the parent decides when to stop.
    try:
        os.setsid()
    except OSError:
        pass
    parent = os.getppid()
    from .game import QWOPGame

    game = None
    while game is None:
        try:
            game = QWOPGame(headless=True, fast=True)
        except Exception as e:  # network hiccup on first download, etc.
            ready.put((wid, f"error: {e}"))
            time.sleep(3)
    ready.put((wid, "ok"))
    while True:
        try:
            item = tasks.get(timeout=5)
        except queue.Empty:
            if os.getppid() != parent:  # trainer died: don't leave browsers behind
                break
            continue
        if item is None:
            break
        task_id, sources, opts = item
        try:
            res = game.run_batch(sources, opts)
        except Exception:
            err = traceback.format_exc(limit=2)
            # browser may have crashed: rebuild it and retry once
            try:
                game.close()
                game = QWOPGame(headless=True, fast=True)
                res = game.run_batch(sources, opts)
            except Exception:
                res = [{"fitness": -100.0, "distance": 0.0, "error": err} for _ in sources]
        results.put((task_id, res))
    game.close()


class EvalPool:
    def __init__(self, n_workers: int, log=print):
        ctx = mp.get_context("spawn")
        self.n = n_workers
        self.tasks: mp.Queue = ctx.Queue()
        self.results: mp.Queue = ctx.Queue()
        ready: mp.Queue = ctx.Queue()
        self.procs = [ctx.Process(target=_worker_main, args=(i, self.tasks, self.results, ready),
                                  daemon=True) for i in range(n_workers)]
        for p in self.procs:
            p.start()
        ok = 0
        while ok < n_workers:
            wid, status = ready.get()
            if status == "ok":
                ok += 1
                log(f"  worker {wid} ready ({ok}/{n_workers})")
            else:
                log(f"  worker {wid}: {status} (retrying)")
        self._next = 0

    def evaluate(self, sources: list[str], opts: dict, chunk: int = 4) -> list[dict]:
        ids = {}
        for start in range(0, len(sources), chunk):
            tid = self._next
            self._next += 1
            ids[tid] = start
            self.tasks.put((tid, sources[start:start + chunk], opts))
        out: list = [None] * len(sources)
        pending = set(ids)
        while pending:
            try:
                tid, res = self.results.get(timeout=600)
            except queue.Empty:
                raise RuntimeError("workers stopped responding")
            if tid not in pending:
                continue
            pending.discard(tid)
            s = ids[tid]
            out[s:s + len(res)] = res
        return out

    def kill(self) -> None:
        for p in self.procs:
            if p.is_alive():
                p.kill()

    def close(self) -> None:
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
