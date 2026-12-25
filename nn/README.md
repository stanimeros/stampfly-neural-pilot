# Pilot network

One network that replaces the firmware's whole PID chain (sticks and sensors -> 4 motors). It learns in the simulator
(`sim/`): it starts as a copy of the PID (`pid/`, docs/tuned-pid.md), then PPO improves it on whole simulated flights.
`accept` compares it with the PID on flights it never saw; only a network that passes goes on the drone.

- `rl_pilot.py`: training, acceptance test, export of the weights to `firmware/src/nn_pilot_weights.h`
- `farm.py`: uses every core of the machine it runs on (workers that fly the drones), and the fastest of CPU / CUDA / Mac GPU
- `train.sh`: a whole training run from zero, as Condor and Eagle were made (below)
- `nn_core_check.py`: compiles the drone's own network code (`firmware/src/nn_core.hpp`) and flies it in the simulator,
  before a network is flashed
- `requirements-cuda.txt`: the exact packages of the Linux machine the networks were trained on
- `out/`: one folder per network, with its exams and training log (gitignored)

Run from the repo root (environment: root README):

```
.venv/bin/python -m nn.rl_pilot train --policy nn/out/NAME.zip --steps 2e7   # all cores (PILOT_CORES=N limits it)
.venv/bin/python -m nn.rl_pilot accept --policy nn/out/NAME.zip
.venv/bin/python -m nn.rl_pilot export --policy nn/out/NAME.zip
.venv/bin/python -m nn.nn_core_check nn/out/NAME.zip
```

## Training a network again, from zero

```
nn/train.sh condor 1     # recipe, seed; about an hour or more with a GPU, exams included
```

It copies the PID, trains, flies the six exams and prints the score. Everything lands in `nn/out/condor-1/`: the network (`condor-1.zip`),
the exams (`accept.txt`), the training log (`train.log`) and the exact packages used (`env.txt`). Then `export` and `nn_core_check` as above.

**`condor` is the standard recipe** (chosen 2026-12-25: Condor-1 has the best score and flew well for real); new ones build on it.

| Recipe | Trained on commit | What it does | Scores so far (our PID 0.65) |
|---|---|---|---|
| `condor` | `e8b4aca` | 50M steps: whole flights first, from 25M on also flights that start in the air | seeds 1, 2, 3: 0.77, 0.73, 0.72 |
| `eagle` | `63bc627` | 60M easy steps (whole flights, a battery that hardly drops, simpler scoring), then 20M with everything real | seeds 1, 2: 0.72, 0.77 |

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
| Albatross | p20 | older simulator; Buzzard continued from it |
| Buzzard | p22 | the first to pass `accept`; flew once for real. Weights: commit `e187405`. Cannot be trained again exactly: 60M steps on `e26710b`, then 20M on about `dc8a358` |
| Condor-1, -2, -3 | p26 | recipe `condor`; Condor-1 is on the drone |
| Dove | p27 | was on the drone in firmware 0.11.14 (as `pilot_p27`), never flown |
| Eagle-1, -2 | p28 | recipe `eagle` |

The next recipe is Falcon. Numbers without a bird (p11-p19, p21, p23-p25, in comments) are early experiments that were not kept.

### The score

**0 = the stock drone, 1 = our goal**: how much of the way a pilot has come. Take-off, hold, move, landing and crashes count the same.

- 0: the maker's firmware in the simulator (`rl_pilot original`): it crashes in 5% of the flights and goes 30 cm past its take-off height.
- 1: what our best pilots reach in ideal conditions (no wind, perfect sensors): about 3 cm height error, 3-4 cm from the spot, 0.25 m/s onto
  the floor, no crashes. Both ends are fixed in `rl_pilot.py` (`STOCK`, `GOAL`).

`accept` flies six exams of 768 flights the network never saw. To pass, a network needs clearly smaller errors than our PID's (1.15 times, no stage
under 0.90), no more crashes, and nothing one would notice in flight (`verdict`). `--exams 1` is quicker, but too few for a close verdict.

| | take-off | hold | move | landing | crashes | **total** |
|---|---|---|---|---|---|---|
| Buzzard | 0.81 | 0.83 | 0.73 | 0.66 | 0.87 | **0.78** |
| Condor-1 (on the drone) | 0.74 | 0.82 | 0.73 | 0.66 | 0.92 | **0.77** |
| Eagle-2 | 0.78 | 0.82 | 0.71 | 0.62 | 0.90 | **0.77** |
| Condor-2 | 0.76 | 0.80 | 0.66 | 0.57 | 0.88 | **0.73** |
| Dove | 0.73 | 0.79 | 0.66 | 0.58 | 0.91 | **0.73** |
| Condor-3 (fails) | 0.73 | 0.78 | 0.68 | 0.60 | 0.83 | **0.72** |
| Eagle-1 | 0.80 | 0.82 | 0.67 | 0.45 | 0.87 | **0.72** |
| Our PID | 0.73 | 0.77 | 0.70 | 0.22 | 0.81 | **0.65** |
| Stock drone | 0 | 0 | 0 | 0 | 0 | **0** |

A hundredth or two is luck. The networks' rows are worked out from exams flown before the last changes to the edge check.

Weak spots: Condor and Dove go 5-9 cm past the take-off height in the worst 10% of flights (PID 3 cm), Eagle-1 points its nose 1.9 deg off
(PID 0.4).
