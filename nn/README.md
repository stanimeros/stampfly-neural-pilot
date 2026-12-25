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

| Recipe | Trained on commit | What it does | Scores so far (PID = 1) |
|---|---|---|---|
| `condor` | `e8b4aca` | 50M steps: whole flights first, from 25M on also flights that start in the air | seeds 1, 2, 3: 1.32, 1.19, 1.10 |
| `eagle` | `63bc627` | 60M easy steps (whole flights, a battery that hardly drops, simpler scoring), then 20M with everything real | seeds 1, 2: 1.19, 1.29 |

- **The script trains on the recipe's own commit**, not on the code as it is today, so later changes cannot alter a recipe. The exams do
  run on today's code: one rule for all networks. All settings are in `nn/rl_pilot.py` of that commit.
- **The same commit, seed and machine repeat a run**: Condor seed 2, started twice, gave the same numbers digit for digit at all 10 checks
  of the first, unfinished run (18M of 50M steps). Another machine, GPU or PyTorch version may round differently and end in a different network; not tested.
- **Another seed is another network**, 0.1-0.2 better or worse with the same recipe; which recipe is better cannot be told from 2-3 seeds. To get a good one, train a few seeds, keep the best, and examine that one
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

`accept` flies six exams of 768 flights the network never saw and compares it with the PID. Each number is how many times smaller its
error is; PID = 1, bigger is better, a few hundredths is luck. It passes with a total of 1.15 or more, no stage under 0.90, no more crashes
than the PID and nothing one would notice in flight (`verdict` in `rl_pilot.py`). New networks aim for 1.30. `--exams 1` is quicker, but
too few for a close verdict.

| | take-off | hold | move | landing | crashes | **total** |
|---|---|---|---|---|---|---|
| Condor-1 (on the drone) | 1.03 | 1.18 | 1.04 | 1.61 | 2.55 | **1.32** |
| Buzzard | 1.27 | 1.23 | 1.04 | 1.61 | 1.47 | **1.30** |
| Eagle-2 | 1.15 | 1.18 | 1.02 | 1.52 | 1.93 | **1.29** |
| Dove | 0.99 | 1.07 | 0.95 | 1.45 | 2.07 | **1.20** |
| Eagle-1 | 1.23 | 1.15 | 0.97 | 1.25 | 1.47 | **1.19** |
| Condor-2 | 1.09 | 1.09 | 0.95 | 1.44 | 1.56 | **1.19** |
| Condor-3 (fails) | 1.00 | 1.02 | 0.98 | 1.49 | 1.14 | **1.10** |

Weak spots: Condor and Dove go 5-9 cm past the take-off height in the worst 10% of flights (PID 3 cm), Eagle-1 points its nose 1.9 deg off
(PID 0.4).
