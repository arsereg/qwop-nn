"""Neuroevolution: a small neural network controller trained with CMA-ES.

The network reads the same 17 sensors as the GP programs and outputs two values:
output 0 drives Q/W, output 1 drives O/P (same thresholds as the GP mode).
Its weights are compiled into a JavaScript policy and run inside the real game by
the same parallel browser workers.
"""
from __future__ import annotations

import json
import math
import pickle
import random
import statistics
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

with warnings.catch_warnings():  # cma warns when matplotlib is missing; we don't plot
    warnings.simplefilter("ignore")
    import cma

from . import gp
from .evolve import REWARD_CHANGED_NOTE, REWARD_VERSION, TrainState, maybe_trace, run_pool
from .pool import EvalPool

# Fixed input scaling so every sensor lands roughly in [-1, 1] (inputs go through tanh).
INPUT_SCALES = [0.02, 1, 1, 1, 1, 0.3, 0.3, 0.3, 0.5, 0.3, 1, 1, 1, 1, 0.5, 0.5, 0.5]
assert len(INPUT_SCALES) == gp.N_FEATURES
OUTPUT_NAMES = ["Q/W", "O/P"]


def layer_sizes(hidden: tuple[int, ...]) -> list[int]:
    return [gp.N_FEATURES, *hidden, 2]


def n_params(hidden: tuple[int, ...]) -> int:
    ls = layer_sizes(hidden)
    return sum(ls[i] * ls[i + 1] + ls[i + 1] for i in range(len(ls) - 1))


def program_source(params, hidden: tuple[int, ...]) -> str:
    """JS factory: builds the network once and returns policy(f) -> [qw, op].
    Layout per layer: weight matrix (out x in, row-major) followed by biases."""
    ls = layer_sizes(hidden)
    w = ",".join(f"{v:.5g}" for v in params)
    s = ",".join(str(v) for v in INPUT_SCALES)
    return (
        "//factory\n"
        f"const L=[{','.join(map(str, ls))}],S=new Float64Array([{s}]),W=new Float64Array([{w}]);"
        "const A=L.map(n=>new Float64Array(n));"
        "const fn=function(f){const a0=A[0];for(let i=0;i<L[0];i++)a0[i]=Math.tanh(f[i]*S[i]);"
        "let o=0;for(let l=1;l<L.length;l++){const p=A[l-1],q=A[l],n=L[l-1],m=L[l];"
        "for(let j=0;j<m;j++){let s=W[o+n*m+j];const r=o+j*n;for(let i=0;i<n;i++)s+=W[r+i]*p[i];"
        "q[j]=Math.tanh(s);}o+=n*m+m;}const out=A[L.length-1];return [out[0],out[1]];};"
        "fn.acts=A;fn.layers=L;fn.weights=Array.from(W);return fn;"
    )


def grow_params(params, hidden: tuple[int, ...], layer: int, k: int, rng: np.random.Generator,
                in_std: float = 0.5):
    """Dynamic Node Creation (Ash, 1989), done function-preserving:
    add ``k`` neurons to hidden layer ``layer`` (0-based). The new neurons get random
    incoming weights but ZERO outgoing weights, so the grown network computes exactly
    the same outputs as before; the optimizer then learns to use them.
    Returns (new_params, new_hidden, mask) where mask marks the new coordinates."""
    ls = layer_sizes(hidden)
    params = np.asarray(params, dtype=float)
    chunks, o = [], 0
    for l in range(1, len(ls)):
        n, m = ls[l - 1], ls[l]
        chunks.append([params[o:o + n * m].reshape(m, n), params[o + n * m:o + n * m + m]])
        o += n * m + m
    assert o == len(params), "parameter vector does not match the network shape"
    masks = [[np.zeros_like(w), np.zeros_like(b)] for w, b in chunks]
    h = layer + 1                       # index of the grown layer in ls
    w, b = chunks[h - 1]                # weights INTO the grown layer: add k rows
    chunks[h - 1] = [np.vstack([w, rng.normal(0, in_std, (k, w.shape[1]))]), np.concatenate([b, np.zeros(k)])]
    mw, mb = masks[h - 1]
    masks[h - 1] = [np.vstack([mw, np.ones((k, w.shape[1]))]), np.concatenate([mb, np.ones(k)])]
    w, b = chunks[h]                    # weights OUT of the grown layer: add k zero columns
    chunks[h] = [np.hstack([w, np.zeros((w.shape[0], k))]), b]
    mw, mb = masks[h]
    masks[h] = [np.hstack([mw, np.ones((mw.shape[0], k))]), mb]
    flat = lambda cs: np.concatenate([np.concatenate([w.ravel(), b]) for w, b in cs])
    new_hidden = tuple(v + k if i == layer else v for i, v in enumerate(hidden))
    return flat(chunks), new_hidden, flat(masks).astype(bool)


@dataclass
class NNConfig:
    workers: int = 8
    hidden: tuple = (16, 16)
    popsize: int = 64             # CMA-ES lambda (solutions per generation)
    max_popsize: int = 512        # IPOP restarts double the population up to this
    sigma0: float = 0.5
    max_steps: int = 2500
    stall_steps: int = 250
    threshold: float = 0.3
    speed_weight: float = 10.0    # speed bonus, in metres of distance at 3 m/s
    grow_after: int = 150         # plateau length (gens) that triggers adding neurons; 0 = never
    grow_by: int = 2              # neurons added per growth step
    max_hidden: int = 64          # no hidden layer grows beyond this
    seed: int | None = None


class NeuroTrainer:
    model = "nn"

    def __init__(self, cfg: NNConfig, run_dir: Path, state: TrainState, resume: bool = True):
        self.cfg = cfg
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state = state
        self.resume = resume
        self.rng = random.Random(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)
        self.hidden = tuple(cfg.hidden)
        self.n = n_params(self.hidden)
        self.gen = 0
        self.restarts = 0
        self.growths = 0
        # generation in which each hidden neuron was added (0 = part of the original network)
        self.births: list[list[int]] = [[0] * h for h in self.hidden]
        self.grown_trace = None  # (source, label) of the freshly grown network, shown next
        self.popsize = cfg.popsize
        self.es = None
        self.best_params: np.ndarray | None = None
        self.stale = 0
        self.last_pop: list = []
        self.pool: EvalPool | None = None
        self._update_config()

    def _update_config(self) -> None:
        self.state.config = {**asdict(self.cfg), "model": "nn", "parameters": self.n,
                             "layers": layer_sizes(self.hidden)}

    def _event(self, label: str) -> None:
        with self.state.lock:
            self.state.events.append({"gen": self.gen, "label": label})

    # ------------------------------------------------------------------ CMA-ES
    def new_es(self, x0=None, sigma=None, stds=None):
        if x0 is None:
            x0 = np.zeros(self.n)
        opts = {
            "popsize": self.popsize, "verbose": -9, "verb_log": 0, "verb_disp": 0,
            "seed": self.rng.randrange(1, 2**31 - 1),
            "tolfun": 1e-3, "tolflatfitness": 30, "tolstagnation": 300,
            "tolconditioncov": 1e14, "maxiter": 10**9,
        }
        if stds is not None:
            opts["CMA_stds"] = list(stds)  # per-weight step-size multipliers
        self.es = cma.CMAEvolutionStrategy(list(x0), sigma or self.cfg.sigma0, opts)

    def restart(self, why: str) -> None:
        self.restarts += 1
        self.popsize = min(self.popsize * 2, self.cfg.max_popsize)
        # alternate: refine around the best network found so far / explore from scratch
        if self.restarts % 2 == 1 and self.best_params is not None:
            self.new_es(self.best_params, self.cfg.sigma0 * 0.4)
            how = "around the best network so far"
        else:
            self.new_es(None, self.cfg.sigma0)
            how = "from scratch"
        self.stale = 0
        self._event(f"restart #{self.restarts}")
        self.state.say(f"CMA-ES restart #{self.restarts} ({why}): popsize {self.popsize}, {how}")

    # ------------------------------------------------------ growing the network
    def grow_layer(self) -> int | None:
        """Smallest hidden layer that may still grow (ties: the one nearer the inputs)."""
        if self.cfg.grow_after <= 0 or self.best_params is None:
            return None
        options = [(size, i) for i, size in enumerate(self.hidden) if size < self.cfg.max_hidden]
        return min(options)[1] if options else None

    def grow(self, why: str) -> None:
        layer = self.grow_layer()
        k = min(self.cfg.grow_by, self.cfg.max_hidden - self.hidden[layer])
        old_layers = layer_sizes(self.hidden)
        params, self.hidden, mask = grow_params(self.best_params, self.hidden, layer, k, self.np_rng)
        self.births[layer] += [self.gen] * k
        self.n = len(params)
        self.best_params = params
        self.growths += 1
        # Continue from the (unchanged) best network: existing weights get small steps,
        # the new neurons' weights get large ones so they are explored first.
        sigma = self.cfg.sigma0 * 0.4
        self.new_es(params, sigma, stds=np.where(mask, 2.5, 1.0))
        self.stale = 0
        self._update_config()
        self._event(f"+{k} neurons")
        # Show the grown network in the Brain view right away: same behaviour as the best
        # network, plus the new neurons (whose output weights are still zero).
        self.grown_trace = (program_source(params, self.hidden),
                            f"best network just grew: +{k} neurons in hidden layer {layer + 1} "
                            f"(not wired to the outputs yet)")
        self.state.brain_request = "grown"
        self.state.say(
            f"learning plateaued ({why}): added {k} neuron{'s' if k > 1 else ''} to hidden layer "
            f"{layer + 1}: {' → '.join(map(str, old_layers))}  ⇒  "
            f"{' → '.join(map(str, layer_sizes(self.hidden)))} ({self.n} weights). "
            f"The network still behaves identically; CMA-ES now learns to use the new neurons.")

    # ------------------------------------------------------------- persistence
    @property
    def ckpt_path(self) -> Path:
        return self.dir / "checkpoint.json"

    def save(self) -> None:
        if self.es is not None:
            tmp = self.dir / "cma.pkl.tmp"
            tmp.write_bytes(pickle.dumps(self.es))
            tmp.replace(self.dir / "cma.pkl")
        data = {
            "model": "nn", "generation": self.gen, "config": asdict(self.cfg),
            "restarts": self.restarts, "popsize": self.popsize, "stale": self.stale,
            "hidden_current": list(self.hidden), "growths": self.growths, "births": self.births,
            "events": self.state.events,
            "best_params": None if self.best_params is None else self.best_params.tolist(),
            "history": self.state.history, "best": self.state.best,
            "evaluations": self.state.evaluations, "reward_version": REWARD_VERSION,
        }
        tmp = self.ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.ckpt_path)
        if self.state.best:
            (self.dir / "best.json").write_text(json.dumps(self.state.best))

    def load(self) -> bool:
        if not (self.resume and self.ckpt_path.exists()):
            return False
        data = json.loads(self.ckpt_path.read_text())
        if data.get("model") != "nn":
            raise SystemExit(f"{self.dir} holds a GP run; use another --run name for the neural net")
        if "speed_weight" not in data["config"]:
            self.state.say("note: this run was started before speed was part of the reward; "
                           "scores from now on include the speed bonus")
        # The network may have grown: the checkpoint's current size wins over --hidden.
        self.hidden = tuple(data.get("hidden_current", data["config"]["hidden"]))
        self.cfg.hidden = tuple(data["config"]["hidden"])
        self.n = n_params(self.hidden)
        self.growths = data.get("growths", 0)
        births = data.get("births")
        if not births or [len(b) for b in births] != list(self.hidden):
            births = [[0] * h for h in self.hidden]  # older checkpoint: no birth records
        self.births = births
        self._update_config()
        self.gen = data["generation"]
        self.restarts = data.get("restarts", 0)
        self.popsize = data.get("popsize", self.cfg.popsize)
        self.stale = data.get("stale", 0)
        if data.get("best_params"):
            self.best_params = np.array(data["best_params"])
        with self.state.lock:
            self.state.history = data.get("history", [])
            self.state.best = data.get("best")
            self.state.evaluations = data.get("evaluations", 0)
            self.state.generation = self.gen
            self.state.events = data.get("events", [])
        if self.best_params is not None and len(self.best_params) != self.n:
            self.best_params = None  # stale (older format); a new best will replace it
        pkl = self.dir / "cma.pkl"
        if data.get("reward_version", 1) != REWARD_VERSION:
            # Old scores aren't comparable with the new reward. Keep the weights as the
            # starting point, but re-earn the best and start CMA-ES fresh around them.
            self.state.say(REWARD_CHANGED_NOTE)
            with self.state.lock:
                self.state.best = None
            self.stale = 0
            self.popsize = self.cfg.popsize  # fresh search: --popsize applies again
            self.new_es(self.best_params)
        elif pkl.exists():
            self.es = pickle.loads(pkl.read_bytes())
        else:
            self.new_es(self.best_params)
        return True

    # ---------------------------------------------------------------- the loop
    def opts(self) -> dict:
        return {"maxSteps": self.cfg.max_steps, "stallSteps": self.cfg.stall_steps,
                "threshold": self.cfg.threshold, "speedWeight": self.cfg.speed_weight}

    def run(self) -> None:
        st, cfg = self.state, self.cfg
        st.phase = "launching browsers"
        st.say(f"launching {cfg.workers} headless browsers running the real QWOP game...")
        pool = EvalPool(cfg.workers, log=st.say)
        self.pool = pool
        try:
            if self.load():
                st.say(f"resumed neural-net run at generation {self.gen}")
            else:
                self.new_es()
                st.say(f"new neural-net run: layers {layer_sizes(self.hidden)}, "
                       f"{self.n} weights, CMA-ES popsize {self.popsize}")
            st.phase = "training"
            while not st.stop_requested:
                t0 = time.time()
                self.gen += 1
                X = self.es.ask()
                srcs = [program_source(x, self.hidden) for x in X]
                results = run_pool(st, pool, srcs, self.opts())
                fits = [r["fitness"] for r in results]
                self.es.tell(X, [-f for f in fits])  # CMA-ES minimizes
                self.last_pop = list(zip(X, srcs, results))
                self.after_generation(X, srcs, results, time.time() - t0)
                maybe_trace(st, pool, self.pick_for_trace, self.opts())
                # Plateau handling: first grow the network (Dynamic Node Creation); once
                # every hidden layer is at --max-hidden, fall back to IPOP restarts.
                can_grow = self.grow_layer() is not None
                limit = cfg.grow_after if can_grow else 400
                stop = self.es.stop()
                if stop or self.stale >= limit:
                    why = (f"CMA-ES converged: {', '.join(stop.keys())}" if stop
                           else f"no improvement for {self.stale} generations")
                    self.grow(why) if can_grow else self.restart(why)
                if self.gen % 5 == 0:
                    self.save()
        finally:
            st.phase = "saving"
            try:
                self.save()
                st.say(f"checkpoint saved to {self.ckpt_path}")
            finally:
                st.phase = "stopping browsers"
                pool.close()
                st.phase = "stopped"
                st.running = False
                st.say("training stopped")

    def pick_for_trace(self, kind: str):
        meta = {"births": [list(b) for b in self.births]}
        if kind == "grown" and self.grown_trace:
            src, label = self.grown_trace
            self.grown_trace = None
            return src, label, meta
        if kind in ("best", "grown") and self.state.best:
            return (self.state.best["source"],
                    f"best network (generation {self.state.best['generation']})", meta)
        if not self.last_pop:
            return None
        k = self.rng.randrange(len(self.last_pop))
        _, src, res = self.last_pop[k]
        return src, (f"random brain: sample #{k + 1} of {len(self.last_pop)} "
                     f"in generation {self.gen} (scored {res['fitness']:.1f})"), meta

    def after_generation(self, X, srcs, results, gen_time: float) -> None:
        st = self.state
        fits = [r["fitness"] for r in results]
        i = int(np.argmax(fits))
        champ = results[i]
        row = {
            "gen": self.gen, "best": round(max(fits), 3), "mean": round(statistics.mean(fits), 3),
            "median": round(statistics.median(fits), 3),
            "best_dist": round(max(r.get("distance", 0) for r in results), 2),
            "time": round(gen_time, 2), "evals": st.evaluations,
        }
        improved = False
        with st.lock:
            st.generation = self.gen
            st.history.append(row)
            if st.best is None or champ["fitness"] > st.best["fitness"] + 1e-9:
                improved = True
                self.best_params = np.array(X[i])
                st.best = {
                    "model": "nn", "generation": self.gen, "fitness": champ["fitness"],
                    "result": champ, "source": srcs[i], "threshold": self.cfg.threshold,
                    "layers": layer_sizes(self.hidden), "params": [round(float(v), 5) for v in X[i]],
                    "pretty": {"arch": " → ".join(map(str, layer_sizes(self.hidden))) + "  (tanh)",
                               "size": self.n},
                }
            sigma = float(self.es.sigma)
            st.panel = {
                "title": "CMA-ES optimizer",
                "columns": ["Setting", "Value"],
                "rows": [
                    ["network", " → ".join(map(str, layer_sizes(self.hidden)))],
                    ["weights", f"{self.n}"],
                    ["neurons added", f"{sum(self.hidden) - sum(self.cfg.hidden)} in {self.growths} growth"
                                      f"{'s' if self.growths != 1 else ''}"
                     if self.cfg.grow_after > 0 else "off"],
                    ["population (λ)", f"{self.popsize}"],
                    ["step size σ", f"{sigma:.4f}"],
                    ["restarts", f"{self.restarts}"],
                    ["gens since best", f"{self.stale}" + (
                        f" (grows at {self.cfg.grow_after})" if self.grow_layer() is not None else "")],
                ],
            }
        self.stale = 0 if improved else self.stale + 1
        msg = (f"gen {self.gen:5d} | best {row['best']:7.2f} | mean {row['mean']:6.2f} | "
               f"furthest {row['best_dist']:6.2f} m | σ {sigma:.3f} | {gen_time:5.1f}s | "
               f"{st.evals_per_sec:5.0f} evals/s | sim {st.sim_speedup:6.0f}x")
        st.say(msg + ("  ** new best **" if improved else ""))
        if improved:
            (self.dir / "best.json").write_text(json.dumps(st.best))
