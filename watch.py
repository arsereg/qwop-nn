#!/usr/bin/env python3
"""Replay the best evolved program in a visible browser, playing the real game.

    python watch.py                          # runs/default/best.json
    python watch.py --best path/to/best.json --speed 0.5 --loops 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from qwop_gp.game import QWOPGame

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gp", "nn"], default="gp")
    ap.add_argument("--best", default=None, help="path to a best.json (overrides --model)")
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    ap.add_argument("--loops", type=int, default=0, help="number of attempts (0 = until window closed)")
    args = ap.parse_args()

    path = args.best or str(ROOT / "runs" / ("nn" if args.model == "nn" else "default") / "best.json")
    best = json.loads(Path(path).read_text())
    r = best["result"]
    print(f"Best program from generation {best['generation']}: "
          f"{r['distance']:.2f} m in {r['time']:.1f}s during training")
    if best.get("model") == "nn":
        print("Neural network:", best["pretty"]["arch"], f"({best['pretty']['size']} weights)")
    else:
        print("Q/W :", best["pretty"]["QW"])
        print("O/P :", best["pretty"]["OP"])

    game = QWOPGame(headless=False, fast=False)
    n = 0
    try:
        while args.loops == 0 or n < args.loops:
            n += 1
            game.start_live(best["source"], best.get("threshold", 0.3), args.speed)
            t0 = time.time()
            while True:
                time.sleep(0.25)
                s = game.live_state()
                if s.get("done") or s.get("step", 0) * 0.04 > 120:
                    break
            outcome = "finished" if s.get("finished") else "fell" if s.get("fell") else "ok"
            print(f"attempt {n}: {s.get('score')} m ({outcome}) "
                  f"after {time.time() - t0:.1f}s")
            time.sleep(2.5)
    except Exception as e:  # window closed by the user
        if "closed" not in str(e).lower():
            raise
    finally:
        game.close()


if __name__ == "__main__":
    main()
