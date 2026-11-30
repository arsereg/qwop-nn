"""Island-model genetic programming loop that runs until stopped."""
from __future__ import annotations

import json
import random
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import gp
from .pool import EvalPool


@dataclass
class Config:
    workers: int = 8
    islands: int = 4
    island_pop: int = 80
    elites: int = 2
    tournament: int = 5
    p_crossover: float = 0.60
    p_mutation: float = 0.35
    migrate_every: int = 8
    migrants: int = 3
    local_search: int = 12        # constant-tuning variants of each island's best per gen
    restart_after: int = 60       # gens without island improvement -> partial restart
    max_steps: int = 2500         # 100 s of game time
    stall_steps: int = 250        # end episode after 10 s without forward progress
    threshold: float = 0.3
    speed_weight: float = 10.0    # speed bonus, in metres of distance at 3 m/s
    parsimony: float = 0.002      # fitness penalty per node
    seed: int | None = None


@dataclass
class TrainState:
    """Shared between the training thread and the dashboard."""
    running: bool = True
    stop_requested: bool = False
    phase: str = "starting"
    generation: int = 0
    evaluations: int = 0
    evals_per_sec: float = 0.0
    sim_speedup: float = 0.0
    started_at: float = field(default_factory=time.time)
    history: list = field(default_factory=list)     # per-generation stats
    best: dict | None = None                        # best-ever individual + stats
    islands: list = field(default_factory=list)
    panel: dict | None = None                       # model-specific table for the dashboard
    brain: dict | None = None                       # latest recorded episode for the Brain view
    brain_id: int = 0
    events: list = field(default_factory=list)      # chart markers, e.g. network growth
    brain_request: str | None = None                # "random" / "best", set by the dashboard
    last_trace: float = 0.0
    log: list = field(default_factory=list)
    config: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def say(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with self.lock:
            self.log.append(line)
            del self.log[:-200]

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "running": self.running, "stop_requested": self.stop_requested,
                "phase": self.phase, "generation": self.generation,
                "evaluations": self.evaluations, "evals_per_sec": self.evals_per_sec,
                "sim_speedup": self.sim_speedup, "uptime": time.time() - self.started_at,
                "history": self.history[-2000:], "best": self.best,
                "islands": self.islands, "log": self.log[-60:], "config": self.config,
                "panel": self.panel, "brain_id": self.brain_id, "events": self.events[-200:],
                "brain_label": self.brain["label"] if self.brain else None,
                "brain_kind": self.brain.get("kind") if self.brain else None,
            }


# Bump when the reward changes so resumed runs drop scores that are no longer comparable.
#   1: game's own finish (a foot landing past 100 m), speed bonus capped at 0.5 m
#   2: crossing the 100 m line is the finish, speed bonus up to 10 m
REWARD_VERSION = 2
REWARD_CHANGED_NOTE = ("note: the reward changed since this run was saved (100 m finish line, "
                       "bigger speed bonus); keeping the population but re-scoring the best")


def run_pool(state: TrainState, pool: EvalPool, srcs: list[str], opts: dict) -> list[dict]:
    """Evaluate programs on all workers and update the throughput stats."""
    t0 = time.time()
    results = pool.evaluate(srcs, opts, chunk=max(1, min(8, len(srcs) // (pool.n * 3) or 1)))
    dt = max(time.time() - t0, 1e-6)
    steps = sum(r.get("steps", 0) for r in results)
    with state.lock:
        state.evaluations += len(srcs)
        state.evals_per_sec = len(srcs) / dt
        state.sim_speedup = steps * 0.04 / dt
    return results


TRACE_EVERY = 20.0  # seconds between automatic new "random brain" recordings


def maybe_trace(state: TrainState, pool: EvalPool, pick, opts: dict) -> None:
    """Record one full episode (body + activations) for the dashboard's Brain view,
    every TRACE_EVERY seconds or when the dashboard asks for one."""
    kind = state.brain_request
    if kind is None and time.time() - state.last_trace < TRACE_EVERY:
        return
    state.brain_request = None
    state.last_trace = time.time()
    picked = pick(kind or "random")
    if not picked:
        return
    src, label, *rest = picked          # optional 3rd item: extra metadata for the view
    try:
        trace = pool.evaluate([src], {**opts, "trace": True, "traceSteps": opts["maxSteps"]}, chunk=1)[0]
    except Exception as e:  # visualization must never break training
        state.say(f"brain trace failed: {e}")
        return
    if not trace.get("trace"):
        return
    trace["label"] = label
    trace["kind"] = kind or "random"
    if rest:
        trace.update(rest[0])
    with state.lock:
        state.brain = trace
        state.brain_id += 1


def _score(res: dict, ind: dict, cfg: Config) -> float:
    return res["fitness"] - cfg.parsimony * gp.ind_size(ind)


class Trainer:
    def __init__(self, cfg: Config, run_dir: Path, state: TrainState, resume: bool = True):
        self.cfg = cfg
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state = state
        self.rng = random.Random(cfg.seed)
        self.cache: dict[str, dict] = {}
        self.islands: list[list[dict]] = []
        self.island_best: list[float] = []
        self.island_stale: list[int] = []
        self.gen = 0
        self.pending_eval: list[dict] = []
        self.pool: EvalPool | None = None
        self.resume = resume
        state.config = asdict(cfg)

    # ----------------------------------------------------------------- persistence
    @property
    def ckpt_path(self) -> Path:
        return self.dir / "checkpoint.json"

    def save(self) -> None:
        data = {
            "model": "gp", "generation": self.gen, "config": asdict(self.cfg),
            "islands": [[{"A": i["A"], "B": i["B"]} for i in isl] for isl in self.islands],
            "island_best": self.island_best, "island_stale": self.island_stale,
            "history": self.state.history, "best": self.state.best,
            "evaluations": self.state.evaluations, "reward_version": REWARD_VERSION,
        }
        tmp = self.ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.ckpt_path)
        if self.state.best:
            (self.dir / "best.json").write_text(json.dumps(self.state.best, indent=2))

    def load(self) -> bool:
        if not (self.resume and self.ckpt_path.exists()):
            return False
        data = json.loads(self.ckpt_path.read_text())
        if data.get("model", "gp") != "gp":
            raise SystemExit(f"{self.dir} holds a neural-net run; use another --run name for GP")
        if "speed_weight" not in data.get("config", {}):
            self.state.say("note: this run was started before speed was part of the reward; "
                           "scores from now on include the speed bonus")
        self.gen = data["generation"]
        self.islands = data["islands"]
        self.island_best = data.get("island_best", [-1e9] * len(self.islands))
        self.island_stale = data.get("island_stale", [0] * len(self.islands))
        with self.state.lock:
            self.state.history = data.get("history", [])
            self.state.best = data.get("best")
            self.state.evaluations = data.get("evaluations", 0)
            self.state.generation = self.gen
        if data.get("reward_version", 1) != REWARD_VERSION:
            # Old scores aren't comparable with the new reward: re-earn them.
            self.state.say(REWARD_CHANGED_NOTE)
            self.state.best = None
            self.island_best = [-1e9] * len(self.islands)
            self.island_stale = [0] * len(self.islands)
        # adapt to a changed island count / size
        while len(self.islands) < self.cfg.islands:
            self.islands.append([gp.new_individual(self.rng) for _ in range(self.cfg.island_pop)])
            self.island_best.append(-1e9)
            self.island_stale.append(0)
        self.islands = self.islands[: self.cfg.islands]
        for isl in self.islands:
            while len(isl) < self.cfg.island_pop:
                isl.append(gp.new_individual(self.rng))
            del isl[self.cfg.island_pop:]
        return True

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, pool: EvalPool, inds: list[dict]) -> None:
        opts = {"maxSteps": self.cfg.max_steps, "stallSteps": self.cfg.stall_steps,
                "threshold": self.cfg.threshold, "speedWeight": self.cfg.speed_weight}
        # Bound memory. Must happen BEFORE lookups: clearing after evaluation would drop
        # results that this batch already relied on (KeyError below).
        if len(self.cache) > 300_000:
            self.cache.clear()
        srcs, seen = [], set()
        for ind in inds:
            src = gp.program_source(ind)
            ind["_src"] = src
            if src not in self.cache and src not in seen:
                seen.add(src)
                srcs.append(src)
        if srcs:
            results = run_pool(self.state, pool, srcs, opts)
            for s, r in zip(srcs, results):
                self.cache[s] = r
        for ind in inds:
            ind["res"] = self.cache[ind["_src"]]
            ind["score"] = _score(ind["res"], ind, self.cfg)

    # ------------------------------------------------------------------- operators
    def tournament(self, pop: list[dict]) -> dict:
        cands = self.rng.sample(pop, min(self.cfg.tournament, len(pop)))
        return max(cands, key=lambda i: (i["score"], -gp.ind_size(i)))

    def breed(self, pop: list[dict]) -> list[dict]:
        cfg = self.cfg
        ranked = sorted(pop, key=lambda i: i["score"], reverse=True)
        nxt = [{"A": i["A"], "B": i["B"]} for i in ranked[: cfg.elites]]
        while len(nxt) < cfg.island_pop:
            r = self.rng.random()
            if r < cfg.p_crossover:
                child = gp.crossover(self.rng, self.tournament(pop), self.tournament(pop))
                if self.rng.random() < 0.15:
                    child = gp.mutate(self.rng, child)
            elif r < cfg.p_crossover + cfg.p_mutation:
                child = gp.mutate(self.rng, self.tournament(pop))
            else:
                p = self.tournament(pop)
                child = {"A": p["A"], "B": p["B"]}
            if gp.valid(child):
                nxt.append(child)
        return nxt

    def local_search(self, pool: EvalPool) -> None:
        """Lamarckian learning: tune the numeric constants of each island's champion
        with a (1+lambda) evolution strategy; improvements are written back."""
        if self.cfg.local_search <= 0:
            return
        variants, owners = [], []
        for k, isl in enumerate(self.islands):
            champ = max(isl, key=lambda i: i["score"])
            if not gp.has_constants(champ):
                continue
            for _ in range(self.cfg.local_search):
                sigma = self.rng.choice([0.02, 0.05, 0.1, 0.25])
                v = {"A": gp.perturb_constants(self.rng, champ["A"], sigma, 0.5),
                     "B": gp.perturb_constants(self.rng, champ["B"], sigma, 0.5)}
                variants.append(v)
                owners.append((k, champ))
        if not variants:
            return
        self.evaluate(pool, variants)
        for v, (k, champ) in zip(variants, owners):
            if v["score"] > champ["score"]:
                champ.update(A=v["A"], B=v["B"], res=v["res"], score=v["score"], _src=v["_src"])

    def migrate(self) -> None:
        n = len(self.islands)
        if n < 2:
            return
        best = [sorted(isl, key=lambda i: i["score"], reverse=True)[: self.cfg.migrants]
                for isl in self.islands]
        for k in range(n):
            dest = self.islands[(k + 1) % n]
            dest.sort(key=lambda i: i["score"])
            for j, m in enumerate(best[k]):
                dest[j] = dict(m)
        self.state.say(f"migration: top {self.cfg.migrants} moved around the ring of {n} islands")

    # ---------------------------------------------------------------------- loop
    def run(self) -> None:
        st, cfg = self.state, self.cfg
        st.phase = "launching browsers"
        st.say(f"launching {cfg.workers} headless browsers running the real QWOP game...")
        pool = EvalPool(cfg.workers, log=st.say)
        self.pool = pool
        try:
            if self.load():
                st.say(f"resumed from checkpoint at generation {self.gen}")
            else:
                seeds = gp.seeded_individuals(self.rng)
                self.islands = []
                for k in range(cfg.islands):
                    isl = [dict(s) for s in seeds[k::cfg.islands]]
                    while len(isl) < cfg.island_pop:
                        isl.append(gp.new_individual(self.rng))
                    self.islands.append(isl)
                self.island_best = [-1e9] * cfg.islands
                self.island_stale = [0] * cfg.islands
                st.say(f"new run: {cfg.islands} islands x {cfg.island_pop} programs")
            st.phase = "training"
            flat = [i for isl in self.islands for i in isl]
            self.evaluate(pool, flat)

            while not st.stop_requested:
                t0 = time.time()
                self.gen += 1
                self.islands = [self.breed(isl) for isl in self.islands]
                self.evaluate(pool, [i for isl in self.islands for i in isl])
                self.local_search(pool)
                if self.gen % cfg.migrate_every == 0:
                    self.migrate()
                self.after_generation(time.time() - t0)
                maybe_trace(self.state, pool, self.pick_for_trace,
                            {"maxSteps": cfg.max_steps, "stallSteps": cfg.stall_steps,
                             "threshold": cfg.threshold, "speedWeight": cfg.speed_weight})
                if self.pending_eval:
                    self.evaluate(pool, self.pending_eval)
                    self.pending_eval = []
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
        if kind == "best" and self.state.best:
            return self.state.best["source"], f"best program (generation {self.state.best['generation']})"
        k = self.rng.randrange(len(self.islands))
        isl = self.islands[k]
        j = self.rng.randrange(len(isl))
        ind = isl[j]
        if "_src" not in ind:
            return None
        return ind["_src"], (f"random program: island #{k}, #{j + 1} of {len(isl)} "
                             f"(scored {ind['res']['fitness']:.1f})")

    def after_generation(self, gen_time: float) -> None:
        st, cfg = self.state, self.cfg
        all_inds = [i for isl in self.islands for i in isl]
        fits = [i["res"]["fitness"] for i in all_inds]
        dists = [i["res"].get("distance", 0) for i in all_inds]
        champ = max(all_inds, key=lambda i: i["res"]["fitness"])
        isl_info = []
        for k, isl in enumerate(self.islands):
            b = max(isl, key=lambda i: i["score"])
            if b["score"] > self.island_best[k] + 1e-6:
                self.island_best[k] = b["score"]
                self.island_stale[k] = 0
            else:
                self.island_stale[k] += 1
            if self.island_stale[k] >= cfg.restart_after:
                keep = sorted(isl, key=lambda i: i["score"], reverse=True)[: max(cfg.elites, 4)]
                fresh = [gp.new_individual(self.rng) for _ in range(cfg.island_pop - len(keep))]
                self.islands[k] = keep + fresh
                self.pending_eval.extend(fresh)
                self.island_stale[k] = 0
                st.say(f"island {k} stagnated for {cfg.restart_after} gens: re-seeded with fresh programs")
            isl_info.append({"island": k, "best": round(b["res"]["fitness"], 2),
                             "distance": round(b["res"].get("distance", 0), 2),
                             "stale": self.island_stale[k],
                             "mean_size": round(statistics.mean(gp.ind_size(i) for i in isl), 1)})
        row = {
            "gen": self.gen, "best": round(max(fits), 3),
            "mean": round(statistics.mean(fits), 3),
            "median": round(statistics.median(fits), 3),
            "best_dist": round(max(dists), 2),
            "time": round(gen_time, 2), "evals": st.evaluations,
        }
        improved = False
        with st.lock:
            st.generation = self.gen
            st.history.append(row)
            st.islands = isl_info
            st.panel = {
                "title": "Islands",
                "columns": ["Island", "Best fit", "Dist (m)", "Stale gens", "Avg size"],
                "rows": [[f"#{i['island']}", f"{i['best']:.2f}", f"{i['distance']:.1f}",
                          str(i["stale"]), str(i["mean_size"])] for i in isl_info],
            }
            if st.best is None or champ["res"]["fitness"] > st.best["fitness"] + 1e-9:
                improved = True
                st.best = {
                    "model": "gp", "generation": self.gen, "fitness": champ["res"]["fitness"],
                    "result": champ["res"], "A": champ["A"], "B": champ["B"],
                    "source": champ["_src"], "pretty": gp.describe(champ),
                    "threshold": cfg.threshold,
                }
        msg = (f"gen {self.gen:5d} | best {row['best']:7.2f} | mean {row['mean']:6.2f} | "
               f"furthest {row['best_dist']:6.2f} m | {gen_time:5.1f}s | "
               f"{st.evals_per_sec:5.0f} evals/s | sim {st.sim_speedup:6.0f}x")
        st.say(msg + ("  ** new best **" if improved else ""))
        if improved:
            (self.dir / "best.json").write_text(json.dumps(st.best, indent=2))
