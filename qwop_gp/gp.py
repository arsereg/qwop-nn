"""Tree-based genetic programming for QWOP controllers.

An individual is a pair of expression trees ``(A, B)``. Every physics step (25 Hz)
both trees are evaluated on the runner's sensor vector:

* ``A > +thr`` presses **Q**, ``A < -thr`` presses **W**  (thighs + arms)
* ``B > +thr`` presses **O**, ``B < -thr`` presses **P**  (calves)

Trees are nested lists: ``["add", left, right]``, terminals are ``"f<i>"`` strings
(sensor ``i``) or floats (ephemeral constants). Trees are compiled to JavaScript and
executed inside the game page.
"""
from __future__ import annotations

import math
import random
from typing import Any

# Must match FEATURE_NAMES in harness.js
TERMINALS = ["T", "S1", "C1", "S2", "TA", "TW", "VX", "VY", "TH", "HH",
             "LH", "RH", "LK", "RK", "LF", "RF", "DH"]
N_FEATURES = len(TERMINALS)

# name -> (arity, js template)
FUNCTIONS: dict[str, tuple[int, str]] = {
    "add": (2, "({0}+{1})"),
    "sub": (2, "({0}-{1})"),
    "mul": (2, "({0}*{1})"),
    "div": (2, "D({0},{1})"),
    "max": (2, "Math.max({0},{1})"),
    "min": (2, "Math.min({0},{1})"),
    "neg": (1, "(-{0})"),
    "abs": (1, "Math.abs({0})"),
    "sin": (1, "Math.sin({0})"),
    "cos": (1, "Math.cos({0})"),
    "tanh": (1, "Math.tanh({0})"),
    "ifgt": (4, "G({0},{1},{2},{3})"),
}
FUNC_NAMES = list(FUNCTIONS)

Tree = Any  # list | str | float

MAX_DEPTH = 9
MAX_SIZE = 90  # per tree


# --------------------------------------------------------------------------- basics
def is_func(n: Tree) -> bool:
    return isinstance(n, list)


def rand_terminal(rng: random.Random) -> Tree:
    r = rng.random()
    if r < 0.30:
        return round(rng.uniform(-2.0, 2.0), 3)
    if r < 0.55:  # oscillators / time are especially useful for gaits
        return f"f{rng.choice([1, 2, 3])}"
    return f"f{rng.randrange(N_FEATURES)}"


def gen_tree(rng: random.Random, depth: int, full: bool) -> Tree:
    if depth <= 0 or (not full and depth < 3 and rng.random() < 0.35):
        return rand_terminal(rng)
    name = rng.choice(FUNC_NAMES)
    arity = FUNCTIONS[name][0]
    return [name] + [gen_tree(rng, depth - 1, full) for _ in range(arity)]


def size(n: Tree) -> int:
    return 1 + sum(size(c) for c in n[1:]) if is_func(n) else 1


def depth(n: Tree) -> int:
    return 1 + max(depth(c) for c in n[1:]) if is_func(n) else 0


def paths(n: Tree, prefix=()):
    """All node paths (tuples of child indices)."""
    yield prefix
    if is_func(n):
        for i, c in enumerate(n[1:], start=1):
            yield from paths(c, prefix + (i,))


def get(n: Tree, path) -> Tree:
    for i in path:
        n = n[i]
    return n


def replace(n: Tree, path, sub: Tree) -> Tree:
    if not path:
        return sub
    n = list(n)
    n[path[0]] = replace(n[path[0]], path[1:], sub)
    return n


def clone(n: Tree) -> Tree:
    return [n[0]] + [clone(c) for c in n[1:]] if is_func(n) else n


def pick_path(rng: random.Random, n: Tree, internal_bias: float = 0.9):
    ps = list(paths(n))
    internal = [p for p in ps if is_func(get(n, p))]
    if internal and rng.random() < internal_bias:
        return rng.choice(internal)
    leaves = [p for p in ps if not is_func(get(n, p))]
    return rng.choice(leaves or ps)


# ------------------------------------------------------------------ compile / print
def to_js(n: Tree) -> str:
    if is_func(n):
        return FUNCTIONS[n[0]][1].format(*(to_js(c) for c in n[1:]))
    if isinstance(n, str):
        return f"f[{n[1:]}]"
    return repr(float(n))


def program_source(ind: dict) -> str:
    """Body of the JS function ``(f) => [a, b]`` executed by harness.js."""
    return ("const D=(a,b)=>(Math.abs(b)>1e-6?a/b:1),G=(a,b,c,d)=>(a>b?c:d);"
            f"return [{to_js(ind['A'])},{to_js(ind['B'])}];")


def to_str(n: Tree) -> str:
    if is_func(n):
        args = ", ".join(to_str(c) for c in n[1:])
        return f"{n[0]}({args})"
    if isinstance(n, str):
        return TERMINALS[int(n[1:])]
    return f"{n:g}"


def simplify(n: Tree) -> Tree:
    """Light constant folding to keep printed/serialized programs readable."""
    if not is_func(n):
        return n
    kids = [simplify(c) for c in n[1:]]
    if all(isinstance(k, (int, float)) for k in kids):
        try:
            v = _eval_const(n[0], kids)
            if math.isfinite(v):
                return round(v, 4)
        except (ValueError, OverflowError, ZeroDivisionError):
            pass
    return [n[0]] + kids


def _eval_const(name, k):
    if name == "add": return k[0] + k[1]
    if name == "sub": return k[0] - k[1]
    if name == "mul": return k[0] * k[1]
    if name == "div": return k[0] / k[1] if abs(k[1]) > 1e-6 else 1.0
    if name == "max": return max(k)
    if name == "min": return min(k)
    if name == "neg": return -k[0]
    if name == "abs": return abs(k[0])
    if name == "sin": return math.sin(k[0])
    if name == "cos": return math.cos(k[0])
    if name == "tanh": return math.tanh(k[0])
    if name == "ifgt": return k[2] if k[0] > k[1] else k[3]
    raise ValueError(name)


# -------------------------------------------------------------------- individuals
def new_individual(rng: random.Random, min_d=2, max_d=5) -> dict:
    d = rng.randint(min_d, max_d)
    full = rng.random() < 0.5
    return {"A": gen_tree(rng, d, full), "B": gen_tree(rng, d, full)}


def seeded_individuals(rng: random.Random) -> list[dict]:
    """A few hand-made rhythmic gaits to bootstrap the search."""
    seeds = []
    for _ in range(6):
        k1, k2 = round(rng.uniform(0.5, 2), 3), round(rng.uniform(0.5, 2), 3)
        seeds.append({"A": ["mul", k1, "f1"], "B": ["mul", k2, "f2"]})
        seeds.append({"A": ["mul", k1, "f3"], "B": ["neg", ["mul", k2, "f1"]]})
    return seeds


def ind_size(ind: dict) -> int:
    return size(ind["A"]) + size(ind["B"])


def valid(ind: dict) -> bool:
    return all(depth(ind[k]) <= MAX_DEPTH and size(ind[k]) <= MAX_SIZE for k in "AB")


def crossover(rng: random.Random, p1: dict, p2: dict) -> dict:
    child = {"A": p1["A"], "B": p1["B"]}
    keys = ["A", "B"] if rng.random() < 0.2 else [rng.choice("AB")]
    for k in keys:
        donor_key = k if rng.random() < 0.85 else ("B" if k == "A" else "A")
        pa = pick_path(rng, child[k])
        pb = pick_path(rng, p2[donor_key])
        child[k] = replace(child[k], pa, clone(get(p2[donor_key], pb)))
    return child


def mutate(rng: random.Random, ind: dict) -> dict:
    child = {"A": ind["A"], "B": ind["B"]}
    k = rng.choice("AB")
    t = child[k]
    r = rng.random()
    if r < 0.35:  # subtree mutation
        p = pick_path(rng, t, 0.6)
        t = replace(t, p, gen_tree(rng, rng.randint(1, 3), False))
    elif r < 0.60:  # point mutation
        p = pick_path(rng, t, 0.5)
        n = get(t, p)
        if is_func(n):
            ar = FUNCTIONS[n[0]][0]
            same = [f for f in FUNC_NAMES if FUNCTIONS[f][0] == ar]
            t = replace(t, p, [rng.choice(same)] + n[1:])
        else:
            t = replace(t, p, rand_terminal(rng))
    elif r < 0.85:  # constant perturbation
        t = perturb_constants(rng, t, 0.3)
    else:  # hoist (shrinks bloat)
        p = pick_path(rng, t, 1.0)
        sub = get(t, p)
        if is_func(sub):
            t = clone(get(sub, pick_path(rng, sub, 0.5)))
    child[k] = t
    return child


def perturb_constants(rng: random.Random, t: Tree, sigma: float, prob: float = 1.0) -> Tree:
    if is_func(t):
        return [t[0]] + [perturb_constants(rng, c, sigma, prob) for c in t[1:]]
    if isinstance(t, (int, float)) and rng.random() < prob:
        return round(t + rng.gauss(0, sigma) * max(1.0, abs(t)), 4)
    return t


def has_constants(ind: dict) -> bool:
    def any_c(t):
        return any_c_list(t[1:]) if is_func(t) else isinstance(t, (int, float))

    def any_c_list(ts):
        return any(any_c(c) for c in ts)

    return any_c(ind["A"]) or any_c(ind["B"])


def describe(ind: dict) -> dict:
    return {"QW": to_str(simplify(ind["A"])), "OP": to_str(simplify(ind["B"])),
            "size": ind_size(ind)}
