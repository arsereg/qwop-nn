#!/usr/bin/env python3
"""Train QWOP runners with genetic programming, in parallel, until you press STOP.

    python train.py                 # genetic programming (formulas), resumes runs/default
    python train.py --model nn      # neural network trained with CMA-ES, resumes runs/nn
    python train.py --fresh         # start over
    python train.py --workers 6     # number of parallel headless browsers

Open the dashboard (opens automatically) at http://127.0.0.1:8765 and press
"Stop training" whenever you like; Ctrl+C in the terminal works too. Progress is
checkpointed so the next run continues where you left off.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import threading
import time
import webbrowser
from pathlib import Path

from qwop_gp.dashboard import serve
from qwop_gp.evolve import Config, Trainer, TrainState
from qwop_gp.neuro import NeuroTrainer, NNConfig

ROOT = Path(__file__).resolve().parent


def main() -> None:
    cpu = os.cpu_count() or 4
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["gp", "nn"], default="gp",
                    help="gp = evolved formulas, nn = neural network trained with CMA-ES")
    ap.add_argument("--run", default=None, help="run name under runs/ (default: 'default' for gp, 'nn' for nn)")
    ap.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint")
    ap.add_argument("--workers", type=int, default=max(1, cpu - 2), help="parallel browsers")
    ap.add_argument("--islands", type=int, default=4)
    ap.add_argument("--pop", type=int, default=80, help="GP: programs per island")
    ap.add_argument("--hidden", default="16,16", help="NN: hidden layer sizes, e.g. 16,16 or 32")
    ap.add_argument("--popsize", type=int, default=64, help="NN: CMA-ES networks per generation")
    ap.add_argument("--grow-after", type=int, default=150,
                    help="NN: add neurons after this many generations without improvement (0 = never)")
    ap.add_argument("--grow-by", type=int, default=2, help="NN: neurons added per growth step")
    ap.add_argument("--max-hidden", type=int, default=64, help="NN: maximum neurons per hidden layer")
    ap.add_argument("--max-seconds", type=float, default=100, help="game-time limit per attempt")
    ap.add_argument("--speed-weight", type=float, default=10,
                    help="bonus for speed, in metres of distance at 3 m/s (0 = distance only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true", help="don't auto-open the dashboard")
    args = ap.parse_args()

    args.run = args.run or ("nn" if args.model == "nn" else "default")
    run_dir = ROOT / "runs" / args.run
    if args.fresh and run_dir.exists():
        backup = run_dir.with_name(f"{args.run}-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.move(str(run_dir), str(backup))
        print(f"previous run moved to {backup}")

    state = TrainState()
    if args.model == "nn":
        hidden = tuple(int(h) for h in args.hidden.split(",") if h.strip())
        ncfg = NNConfig(workers=args.workers, hidden=hidden, popsize=args.popsize,
                        max_steps=int(args.max_seconds / 0.04), seed=args.seed,
                        speed_weight=args.speed_weight, grow_after=args.grow_after,
                        grow_by=args.grow_by, max_hidden=args.max_hidden)
        trainer = NeuroTrainer(ncfg, run_dir, state, resume=not args.fresh)
    else:
        cfg = Config(workers=args.workers, islands=args.islands, island_pop=args.pop,
                     max_steps=int(args.max_seconds / 0.04), seed=args.seed,
                     speed_weight=args.speed_weight)
        trainer = Trainer(cfg, run_dir, state, resume=not args.fresh)

    srv = serve(state, run_dir, args.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"\n  Dashboard: {url}   (press 'Stop training' there, or Ctrl+C here)\n")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    def on_sigint(sig, frame):
        if state.stop_requested:
            print("\nsecond Ctrl+C: exiting immediately (last checkpoint is kept)")
            if trainer.pool:
                trainer.pool.kill()
            os._exit(1)
        state.stop_requested = True
        state.phase = "stopping after this generation"
        state.say("Ctrl+C - finishing current generation, then saving (Ctrl+C again to force quit)")

    signal.signal(signal.SIGINT, on_sigint)

    t = threading.Thread(target=trainer.run, daemon=True)
    t.start()
    while t.is_alive():
        t.join(0.5)
    print(f"\nDone. Best program: {run_dir / 'best.json'}")
    print("Replay it with:  python watch.py" + (" --model nn" if args.model == "nn" else ""))
    time.sleep(1.5)  # let the dashboard show the final 'stopped' state


if __name__ == "__main__":
    main()
