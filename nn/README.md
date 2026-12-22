# StampFly neural networks

Tools trained on the Mac from the black box logs (`tools/pull_blackbox.py` -> `logs/blackbox/vN/`).
Goal: one network that replaces the whole PID chain (sticks -> 4 motors).

Setup once: `uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python numpy pandas torch gymnasium stable-baselines3 matplotlib`

Physics simulator ([gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones), MIT), pinned to the scanned commit:
`CFLAGS="-Dfdopen=fdopen" uv pip install --python .venv/bin/python pybullet transforms3d scipy "gym-pybullet-drones @ git+https://github.com/utiasDSL/gym-pybullet-drones@8d9fb0eeac092b600cd6c646f6301a4d3e31d47d" --no-deps`
(the `CFLAGS` is only needed on Apple Silicon Macs, where pybullet builds from source). Our StampFly changes live in our own files, not in theirs.

## Simulator

- `sim.py`: height, battery, wandering air (fitted: the simulated PID holds height like the real one, ~7 cm), hits,
  sensors, and the firmware's height PID.
- `sim3d.py`: adds roll, pitch, yaw and four motors, runs at the drone's real ~330 Hz loop rate, plus the firmware's
  whole PID chain (sticks -> tilt -> rotation speed -> mixer, heading hold, height). Rotation strength and motor lag
  were fitted on the black box fast tilt burst.
- `sim3d_check.py`: flies the logged sticks through the simulated PID and compares tilt, rotation and stick
  following with the real flights.

## Pilot network

`rl_pilot.py`: copies the PID (docs/tuned-pid.md), then PPO improves it on whole simulated flights. `accept` compares it with the PID
on flights it never saw; only a network that passes goes on the drone.

```
.venv/bin/python rl_pilot.py train --policy out/NAME.zip --steps 2e7   # all cores, fastest of CPU / CUDA / Mac GPU (farm.py; PILOT_CORES=N limits it)
.venv/bin/python rl_pilot.py accept --policy out/NAME.zip
.venv/bin/python rl_pilot.py export --policy out/NAME.zip
```
