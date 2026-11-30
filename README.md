# QWOP Learner

**Machine learning that teaches itself to run in [QWOP](https://foddy.net/legacy/Athletics.html), the real game, in parallel, until you press Stop.**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Playwright](https://img.shields.io/badge/browser-Playwright%20%2B%20Chromium-2EAD33?logo=playwright&logoColor=white)
![Models](https://img.shields.io/badge/models-Genetic%20Programming%20%7C%20Neural%20Net%20(CMA--ES)-orange)
![GPU](https://img.shields.io/badge/GPU-not%20needed-lightgrey)

![Training dashboard](docs/dashboard.png)

---

## Highlights

- **Plays the real game.** Every attempt runs Bennett Foddy's actual QWOP in headless Chromium. Nothing is re-implemented or approximated.
- **Two learning approaches:**
  - **Genetic programming** evolves readable formulas that press the keys.
  - **Neural network** has its weights trained by **CMA-ES** (neuroevolution).
- **Parallel and fast.** One browser per CPU core, each simulating about **1,600× faster than real time**.
- **Runs until you stop it.** Press **Stop training** on the dashboard (or Ctrl+C) and it saves a checkpoint. Run the same command again to resume.
- **Rewards finishing the 100 m, then speed.** Crossing the line always wins, finishers are ranked by time, and speed counts heavily before that.
- **Grows its own brain.** When learning stalls, neurons are added to the network without changing how it currently plays (*Dynamic Node Creation*).
- **Live brain view.** Watch a runner and every neuron of its network fire, step by step. Hover any neuron to see what it measures.
- **Repeatable.** The same program always gets the same score.

---

## Quick start

```bash
git clone <your-repo-url> qwop && cd qwop
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

Train a neural network with every feature on (speed reward and network growth are on by default):

```bash
python train.py --model nn
```

A dashboard opens at **http://127.0.0.1:8765**. Leave it running. When you're done, click **Stop training**. To continue later, run the same command again.

Watch the best runner play the real game in a visible browser:

```bash
python watch.py --model nn
```

---

## Recommended commands

| Goal | Command |
|---|---|
| Neural network, defaults (speed reward + growth) | `python train.py --model nn` |
| Same, with every setting written out | `python train.py --model nn --speed-weight 10 --grow-after 150 --grow-by 2 --max-hidden 64` |
| Start with a small network and let it grow as needed | `python train.py --model nn --hidden 8,8 --grow-after 100 --run nn-small` |
| Reward speed even more strongly | `python train.py --model nn --speed-weight 20` |
| Distance only, no speed bonus | `python train.py --model nn --speed-weight 0` |
| Fixed-size network (no growth) | `python train.py --model nn --grow-after 0` |
| Genetic programming (formulas) | `python train.py` |
| Bigger GP population | `python train.py --islands 6 --pop 100` |
| Start over (the old run is moved aside, not deleted) | `python train.py --model nn --fresh` |
| Use more or fewer CPU cores | `python train.py --model nn --workers 12` |
| Longer attempts once runners are good | `python train.py --model nn --max-seconds 150` |

> **Tip:** use `--run <name>` to keep several experiments side by side. Each run lives in `runs/<name>/` and resumes independently.

---

## The dashboard

| Panel | What it shows |
|---|---|
| **Top bar** | Status, **Watch best run** (opens a real game window), **Stop training** |
| **KPIs** | Generation, best distance and fitness, programs evaluated, throughput, uptime |
| **Fitness chart** | Best score, population mean and furthest distance per generation. **Green markers** show when the network grew. |
| **Best program** | Distance, time, average speed and outcome, plus the formulas (GP) or architecture (NN) |
| **Brain view** | A recorded attempt replayed with the runner and the live network |
| **Optimizer / Islands** | CMA-ES settings (network size, σ, neurons added, restarts) or GP island stats |
| **Log** | One line per generation, growth events, restarts |

### Brain view

![Brain view](docs/brain-view.png)

- **Left:** the runner, drawn from the game's real body shapes, with the **Q W O P** keys lighting up as they're pressed.
- **Right:** every neuron, coloured by its activation (**orange = positive, blue = negative**). Each connection glows by `|weight × input|`, the signal actually flowing through it at that moment.
- **Hover any neuron** for a tooltip:
  - **input neurons** explain what they measure (e.g. *TA · Torso lean: positive = leaning forward*) and show their live value;
  - **hidden neurons** show their activation and the generation they were added in, if they were grown;
  - **outputs** show which key is being pressed right now.
- **Growth is animated.** When the network grows, the grown best network is recorded immediately. The new neurons **pulse in with a green ring**, and they start with no outgoing signal because their output weights begin at zero. Neurons added earlier keep a green outline.
- **Controls:** **New random brain** (a random network from the current generation), **Best brain** (the champion), pause, speed (¼× to 4×), and a slider to scrub. A new random brain is recorded every 20 seconds.

---

## How it works

```mermaid
flowchart LR
    subgraph main["train.py"]
        T["Trainer<br/>GP islands or CMA-ES"]
        D["Dashboard<br/>127.0.0.1:8765"]
    end
    T -- "programs compiled to JS" --> P["EvalPool"]
    P --> W1["Worker 1<br/>headless Chromium<br/>+ real QWOP"]
    P --> W2["Worker 2"]
    P --> WN["Worker N"]
    W1 & W2 & WN -- "distance, time, fell?" --> T
    T -- "stats + recorded attempts" --> D
    D -- "Stop / Watch / New brain" --> T
```

### Running the real game, fast

1. Each worker opens foddy.net's QWOP in headless Chromium through Playwright. The game files are downloaded **once** into `game_cache/` (git-ignored), so the site isn't hit repeatedly.
2. `QWOP.min.js` is patched in memory with one line (`window.__qwop = this`) so the game object can be reached from the page.
3. The game always advances its Box2D physics in fixed **0.04 s** steps. The harness (`qwop_gp/harness.js`) turns off rendering and calls the game's own `update()` in a tight loop. The physics and rules are the game's own, just without waiting for the screen.
4. Each attempt starts from an identical state: all keys released and a fresh physics world. The same program therefore always scores the same, whatever ran before it and in whichever browser.

### What the controllers see and do

Every step (25 times per game second), the controller reads **17 sensors** and sets two outputs:

| Output | `> +0.3` | `< −0.3` | Moves |
|---|---|---|---|
| 1 | **Q** | **W** | thighs and arms |
| 2 | **O** | **P** | calves |

<details>
<summary><b>The 17 sensors</b></summary>

| Name | Meaning |
|---|---|
| `T` | time since the start (s) |
| `S1`, `C1` | rhythm clock: sine and cosine, one cycle every 0.8 s |
| `S2` | slow rhythm clock: sine, one cycle every 1.6 s |
| `TA` | torso lean (+ = forward) |
| `TW` | torso rotation speed |
| `VX` | forward speed |
| `VY` | vertical speed (+ = rising) |
| `TH` | torso height vs. start |
| `HH` | head height above the torso |
| `LH`, `RH` | left / right hip angle (thigh vs. torso) |
| `LK`, `RK` | left / right knee angle (calf vs. thigh) |
| `LF`, `RF` | left / right foot height vs. start |
| `DH` | leg spread (`LH − RH`) |

</details>

### Model 1: Genetic programming (`--model gp`, default)

- Each individual is a **pair of expression trees**, one per output. They are built from `add sub mul div max min neg abs sin cos tanh ifgt` plus sensors and constants.
- **4 islands × 80 programs**, with tournament selection, subtree crossover, subtree/point/constant/hoist mutation, elitism and a size penalty against bloat.
- The best programs **migrate** around a ring of islands every 8 generations. Islands that stall for 60 generations are partly re-seeded.
- **Constant tuning:** in every generation, each island's champion has its numbers tuned by a (1+λ) evolution strategy, and the improvements are kept.
- The result is a **readable formula** shown on the dashboard.

### Model 2: Neural network + CMA-ES (`--model nn`)

- A **17 → 16 → 16 → 2** tanh network (594 weights). The weights are compiled into a small JavaScript function and run by the same browsers.
- **CMA-ES** (pycma) proposes 64 networks per generation and adapts its search distribution towards the best ones.
- **When learning stalls**, the network grows (see below). Once it can't grow any more, CMA-ES **restarts with double the population** (IPOP), alternating between refining the best network and starting fresh.
- The full optimizer state is checkpointed (`cma.pkl`), so Stop/resume continues exactly where it left off.

#### Growing the network (Dynamic Node Creation)

After `--grow-after` generations without a new best (default **150**), or when CMA-ES converges:

1. **2 neurons** (`--grow-by`) are added to the **smallest hidden layer**, up to `--max-hidden` (64) per layer. With the default layers this alternates between them: `16,16 → 18,16 → 18,18 → …`
2. The growth is **function-preserving**. New neurons get random *incoming* weights but **zero outgoing weights**, so the network plays **exactly** as before (verified in the real game: identical scores).
3. CMA-ES continues from the best network, taking **small steps on the existing weights and large steps on the new ones**, so it explores what the new neurons can add.
4. Each growth appears as a **green marker** on the chart and is shown live in the brain view. The grown size is kept across Stop/resume.

![Network growth in the brain view](docs/growth.png)

*Right after a growth: the 2 neurons added earlier (bottom of hidden layer 1) have a green outline, and the 2 just added (bottom of hidden layer 2) pulse in. Their output connections are still empty, so the runner behaves exactly as before.*

### The reward: finish the 100 m, as fast as possible

Scores are measured in metres:

| Situation | Score |
|---|---|
| Didn't finish | distance reached **+ speed bonus** (up to `--speed-weight`, default **10 m**) |
| Fell over | as above, **−1 m** |
| Finished the 100 m | **110 + 1000 / seconds** (50 s → 130, 100 s → 120) |

- **The race ends at 100 m.** The torso crossing the 100 m line counts as the finish. The game itself only registers a finish when a *foot* lands past the line, so a knee-shuffling runner would otherwise carry on past 100 m and never finish.
- The **speed bonus** is based on the average speed up to the furthest point reached, scaled so that **3 m/s** earns the full bonus (10 m by default, about 3.3 m per m/s). A noticeably faster runner can therefore beat one that crawled a few metres further.
- **Finishing always beats not finishing**, and among finishers the **fastest time wins**.
- An attempt ends when the runner falls, finishes, makes no progress for 10 s, or hits the time limit (`--max-seconds`, default 100). With the 100 s limit, a runner must average **over 1 m/s** to finish.
- Runs saved under an older reward are resumed with their population or network kept, but their best score is re-earned under the current reward.

---

## Command reference

### `train.py`

| Option | Default | Description |
|---|---|---|
| `--model {gp,nn}` | `gp` | `gp` = evolved formulas, `nn` = neural network trained with CMA-ES |
| `--run NAME` | `default` (gp) / `nn` (nn) | run folder under `runs/`; resumes automatically |
| `--fresh` | off | start over (the previous run folder is moved aside with a timestamp) |
| `--workers N` | CPU cores − 2 | parallel headless browsers |
| `--max-seconds S` | `100` | game-time limit per attempt |
| `--speed-weight M` | `10` | speed bonus in metres of distance, earned in full at 3 m/s (`0` = distance only) |
| `--port P` | `8765` | dashboard port (the next free port is used if it's busy) |
| `--seed N` | random | random seed |
| `--no-browser` | off | don't open the dashboard automatically |
| **Neural network** | | |
| `--hidden A,B` | `16,16` | starting hidden layer sizes (e.g. `8,8`, `32`, `32,16`) |
| `--popsize N` | `64` | CMA-ES networks per generation |
| `--grow-after G` | `150` | generations without improvement before adding neurons (`0` = never) |
| `--grow-by K` | `2` | neurons added per growth |
| `--max-hidden N` | `64` | maximum neurons per hidden layer |
| **Genetic programming** | | |
| `--islands N` | `4` | number of islands |
| `--pop N` | `80` | programs per island |

### `watch.py`

| Option | Default | Description |
|---|---|---|
| `--model {gp,nn}` | `gp` | which run's best to replay (`runs/default` or `runs/nn`) |
| `--best PATH` | | replay a specific `best.json` instead |
| `--speed X` | `1.0` | playback speed (`0.5` = slow motion) |
| `--loops N` | `0` | number of attempts (`0` = until you close the window) |

---

## Output

Everything for a run is stored in `runs/<name>/`:

| File | Contents |
|---|---|
| `best.json` | best program or network: score, distance, speed, readable form, compiled JS |
| `checkpoint.json` | population / optimizer progress, history, events, network size |
| `cma.pkl` | full CMA-ES state (neural network runs only) |

---

## Project structure

```
qwop/
├── train.py               # entry point: trainer + dashboard + Stop handling
├── watch.py               # replay the best program in a visible browser
├── requirements.txt
├── docs/                  # README images
└── qwop_gp/
    ├── game.py            # Playwright wrapper, game cache, one-line JS patch
    ├── harness.js         # in-page runner: sensors, reward, repeatable resets, replays
    ├── pool.py            # parallel worker processes (one browser each)
    ├── gp.py              # expression trees, crossover, mutation, JS compiler
    ├── evolve.py          # island GP loop, shared helpers, brain-view recording
    ├── neuro.py           # neural net → JS, CMA-ES trainer, network growth
    ├── dashboard.py       # local web server (stdlib only)
    └── dashboard.html     # dashboard UI, brain view, tooltips
```

---

## FAQ

<details>
<summary><b>Will a GPU make it faster?</b></summary>

No. The game's physics is Box2D running as JavaScript on the CPU, and rendering is switched off during training. More CPU cores help, since each worker is one browser on one core: use `--workers`.
</details>

<details>
<summary><b>What happens when I press Stop?</b></summary>

The current generation finishes, a checkpoint is saved, and all browsers are closed. A second Ctrl+C quits immediately and keeps the last checkpoint.
</details>

<details>
<summary><b>Can I change settings on a run that's already going?</b></summary>

Yes. Stop it and restart it with new flags, and it resumes from the checkpoint. The network's current (grown) size always comes from the checkpoint, not from `--hidden`.
</details>

<details>
<summary><b>Why does the runner do the knee-shuffle?</b></summary>

Shuffling on the knees is the safest way to gain distance without falling, so both models find it early. An upright gait, and finishing the 100 m, which is worth a lot more, take longer training. The speed reward and network growth are there to help the search get past that plateau.
</details>

---

## Credits

QWOP is © [Bennett Foddy](https://foddy.net). This project does not include or redistribute the game. Each user's own machine fetches it from foddy.net at runtime and caches it locally (`game_cache/`, git-ignored).
