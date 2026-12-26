# Pilot network

One network that replaces the firmware's whole PID chain (sticks and sensors -> 4 motors). It learns in the simulator
(`sim/`): it starts as a copy of the PID (`pid/`, docs/tuned-pid.md), then PPO improves it on whole simulated flights.
`accept` compares it with the PID on flights it never saw; only a network that passes goes on the drone.

- `rl_pilot.py`: training, acceptance test, export of the weights to `firmware/src/nn_pilot_weights.h`
- `farm.py`: uses every core of the machine it runs on (workers that fly the drones), and the fastest of CPU / CUDA / Mac GPU
- `train.sh`: a whole training run from zero, as Condor, Eagle, Hawk and Ibis were made (below)
- `nn_core_check.py`: compiles the drone's own network code (`firmware/src/nn_core.hpp`) and flies it in the simulator,
  before a network is flashed
- `requirements-cuda.txt`: the exact packages of the Linux machine the networks were trained on
- `out/`: one folder per network, with its exams and training log (gitignored)

Set up Python once, from the repo root:

```
uv venv .venv --python 3.12
CFLAGS="-Dfdopen=fdopen" uv pip install --python .venv/bin/python -r requirements.txt
```

Then, also from the repo root:

```
.venv/bin/python -m nn.rl_pilot train --policy nn/out/NAME.zip --steps 2e7   # all cores (PILOT_CORES=N limits it)
.venv/bin/python -m nn.rl_pilot accept --policy nn/out/NAME.zip
.venv/bin/python -m nn.rl_pilot export --policy nn/out/NAME.zip
.venv/bin/python -m nn.nn_core_check nn/out/NAME.zip
```

## Training a network again, from zero

```
nn/train.sh hawk 1       # recipe, seed; about an hour or more with a GPU, exams included
```

It copies the PID, trains, flies the six exams and prints the score. Everything lands in `nn/out/hawk-1/`: the network (`hawk-1.zip`),
the exams (`accept.txt`), the training log (`train.log`) and the exact packages used (`env.txt`). Then `export` and `nn_core_check` as above.

**`hawk` is the standard recipe**: Condor's on today's simulator; it made the network on the drone. New ones build on it.

| Recipe | Trained on commit | What it does | Scores (our PID 0.70) |
|---|---|---|---|
| `condor` | `e8b4aca` | 50M steps: whole flights first, from 25M on also flights that start in the air | seeds 1, 2, 3: 0.85, 0.81, 0.81 |
| `eagle` | `63bc627` | 60M easy steps (whole flights, a battery that hardly drops, simpler scoring), then 20M with everything real | seeds 1, 2: 0.79, 0.85 |
| **`hawk`** | `20bbd24` | as `condor`, on the simulator with all fixes (the edge check as in firmware 0.11.22) | seed 1: 0.85 |
| `ibis` | `20bbd24` | as `eagle`, on that same simulator | seed 1: 0.84 |

- **The script trains on the recipe's own commit**, not on the code as it is today, so later changes cannot alter a recipe. The exams do
  run on today's code: one rule for all networks. All settings are in `nn/rl_pilot.py` of that commit.
- **The same commit, seed and machine repeat a run**: Condor seed 2, started twice, gave the same numbers digit for digit at all 10 checks
  of the first, unfinished run (18M of 50M steps). Another machine, GPU or PyTorch version may round differently and end in a different network; not tested.
- **Another seed is another network**, up to 0.06 better or worse with the same recipe; which recipe is better cannot be told from 2-3 seeds. To get a good one, train a few seeds, keep the best, and examine that one
  again on more flights (`accept --exams 12`), since the best of several is partly luck.
- These runs were made on Linux with an RTX 3090; its exact packages are in `requirements-cuda.txt` (install command inside).

### Names

Birds in alphabetical order, oldest first; the number is the seed. Older commits and logs use the old numbers:

| Name | Was | |
|---|---|---|
| Condor-1, -2, -3 | p26 | recipe `condor`; Condor-1 was on the drone until firmware 0.11.22 |
| Eagle-1, -2 | p28 | recipe `eagle` |
| Falcon-1 | | Condor with a new reward: stages weighed by what they add to the score, points for milestones, the delay ramped in slowly. Commit `df1d3db`. Lost its height in mid-air; without the stage weights it kept its height but scored the same 0.77. Not kept |
| Hawk-1 | | recipe `hawk`; on the drone from firmware 0.11.23, flown for real |
| Ibis-1 | | recipe `ibis`, not flown yet |

The next recipe starts with J. Only networks that can be trained again are listed: Albatross (p20), Buzzard (p22), Dove (p27) and Goshawk, in
comments and older commits, were removed. Numbers without a bird (p11-p19, p21, p23-p25, in comments) are early experiments that were not kept.

### The score

**0 = the stock drone, 1 = our goal**: how much of the way a pilot has come. Take-off, hold, move, landing and crashes count the same.

- 0: the maker's firmware in the simulator (`rl_pilot original`): it crashes in 5% of the flights and goes 30 cm past its take-off height.
- 1: the best that is possible, not a perfect world. Wind, hits, furniture and the control delay stay; the drone is the one fitted on our logs and
  its sensors are right, both things a better pilot could make up for. Each stage's best result of five pilots, and no crashes. Both ends are fixed in
  `rl_pilot.py` (`STOCK`, `GOAL`).

`accept` flies six exams of 768 flights the network never saw. To pass, a network needs clearly smaller errors than our PID's (1.15 times, no stage
under 0.90), no more crashes, and nothing one would notice in flight (`verdict`). `--exams 1` is quicker, but too few for a close verdict.

| | take-off | hold | move | landing | crashes | **total** | exam |
|---|---|---|---|---|---|---|---|
| **Condor-1** | 0.79 | 0.88 | 0.81 | 0.89 | 0.85 | **0.85** | pass |
| **Hawk-1** (on the drone) | 0.78 | 0.86 | 0.82 | 0.92 | 0.87 | **0.85** | pass |
| Eagle-2 | 0.84 | 0.89 | 0.81 | 0.84 | 0.86 | **0.85** | pass |
| **Ibis-1** | 0.82 | 0.87 | 0.79 | 0.86 | 0.84 | **0.84** | pass |
| Condor-2 | 0.82 | 0.85 | 0.74 | 0.76 | 0.85 | **0.81** | fail |
| Condor-3 | 0.79 | 0.83 | 0.78 | 0.83 | 0.80 | **0.81** | fail |
| Eagle-1 | 0.86 | 0.88 | 0.75 | 0.62 | 0.86 | **0.79** | pass |
| Falcon-1 | 0.81 | 0.81 | 0.72 | 0.80 | 0.69 | **0.77** | fail |
| Our PID | 0.78 | 0.83 | 0.79 | 0.31 | 0.81 | **0.70** | |
| Stock drone | 0 | 0 | 0 | 0 | 0 | **0** | |

All from the same 4608 flights. A hundredth or two is luck. Pass or fail does not use this score: it compares the errors with our PID's.

**What costs the points** (Condor-1, on an older scale where it had 0.76; one problem taken away at a time): not knowing which drone it flies 0.06, sensor errors
0.05, wind 0.04, damage and hits 0.01, control delay 0.01. All its crashes there were into furniture. So the next step is a network that gets to know its
drone, not another reward.

Weak spots: Condor, Hawk and Ibis go 5-9 cm past the take-off height in the worst 10% of flights (PID 3 cm); Eagle-1 points its nose 1.9 deg off
(PID 0.4).
