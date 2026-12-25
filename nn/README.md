# Pilot network

One network that replaces the firmware's whole PID chain (sticks and sensors -> 4 motors). It learns in the simulator
(`sim/`): it starts as a copy of the PID (`pid/`, docs/tuned-pid.md), then PPO improves it on whole simulated flights.
`accept` compares it with the PID on flights it never saw; only a network that passes goes on the drone.

- `rl_pilot.py`: training, acceptance test, export of the weights to `firmware/src/nn_pilot_weights.h`
- `farm.py`: uses every core of the machine it runs on (workers that fly the drones), and the fastest of CPU / CUDA / Mac GPU
- `nn_core_check.py`: compiles the drone's own network code (`firmware/src/nn_core.hpp`) and flies it in the simulator,
  before a network is flashed
- `out/`: trained networks and acceptance results (gitignored)

Run from the repo root (environment: root README):

```
.venv/bin/python -m nn.rl_pilot train --policy nn/out/NAME.zip --steps 2e7   # all cores (PILOT_CORES=N limits it)
.venv/bin/python -m nn.rl_pilot accept --policy nn/out/NAME.zip
.venv/bin/python -m nn.rl_pilot export --policy nn/out/NAME.zip
.venv/bin/python -m nn.nn_core_check nn/out/NAME.zip
```

The current recipe (p28), from zero in two phases, about an hour on 20 cores. The PID's copy it starts from is made by the first command:

```
.venv/bin/python -m nn.rl_pilot train --easy --seed 1 --policy nn/out/pilot_p28_1a.zip --steps 6e7
.venv/bin/python -m nn.rl_pilot train --seed 1 --start nn/out/pilot_p28_1a.zip --policy nn/out/pilot_p28_1.zip --steps 2e7
.venv/bin/python -m nn.rl_pilot accept --policy nn/out/pilot_p28_1.zip
```

p26, the best score so far of those from zero (1.32), was one run with the code of commit `e8b4aca`:
`train --progressive --seed 1 --policy nn/out/pilot_p26_1.zip --steps 5e7`.

`accept` ends with the score (PID = 1, bigger is better) per stage, for crashes and in total, and PASS or
the reasons it failed (`verdict` in `rl_pilot.py`). It flies six exams of 768 flights; `--exams 1` is quicker but too few for a close verdict.
Results so far: root README, Status.
