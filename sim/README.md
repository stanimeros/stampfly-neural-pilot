# Simulator

The virtual StampFly and room the pilots fly in: the firmware's PID (`pid/`) and the network (`nn/`). Numpy, vectorised
over thousands of drones, at the drone's real loop rate. Run from the repo root (see the root README for the environment).

- `height.py`: height, battery under load, wandering air, hits.
- `drone.py`: adds roll, pitch, yaw and four motors (lag, delay, per-motor strength), the gyro, the floor sensor,
  furniture under the drone, and the pauses of the real loop while it reads the ToF sensors.
- `firmware_alt.py`, `firmware_ahrs.py`: the firmware's own height / climb speed and attitude estimators, ported line by
  line: what the pilots fly on and what the black box logs. With it the parts of the firmware around the pilot that run whoever flies:
  what the app's sticks and turn buttons mean, and position hold.
- `firmware_surface.py`: the firmware's edge check: did the drone climb, or did the furniture below begin or end? The drone runs the same
  in `firmware/src/surface.hpp`.
- `flightlog.py`: reads the black box flights (`logs/blackbox/vN/`, from `tools/pull_blackbox.py`).

Checks against the real drone, always with the firmware's PID flying:

```
.venv/bin/python -m sim.check_flights                     # logged flights (not test flights): tilt, rotation, stick following, height hold
.venv/bin/python -m sim.check_test_flight logs/blackbox/v11/flight-0001.csv   # the test flight's steps, real vs sim
.venv/bin/python -m sim.fit_test_flight logs/blackbox/v11/flight-0001.csv     # thrust vs duty and motor lag from a test flight
.venv/bin/python -m sim.check_app_tests nn/out/condor-1/condor-1.zip  # the app's bed and steps tests, PID and network
.venv/bin/python -m sim.check_surface                     # the drone's edge check on every logged flight
```

Physics engine for later: [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (MIT), installed by
`requirements.txt` at the commit that was scanned. Not used yet; StampFly changes go in our own files, not in theirs.
