# Simulator

The virtual StampFly and room the pilots fly in: the firmware's PID (`pid/`) and the network (`nn/`). Numpy, vectorised
over thousands of drones, at the drone's real loop rate. Run from the repo root (see the root README for the environment).

- `height.py`: height, battery under load, wandering air (fitted: the simulated PID holds height like the real one, ~7 cm),
  hits, the height and climb speed as the firmware estimates them.
- `drone.py`: adds roll, pitch, yaw and four motors (lag, delay, per-motor strength), the gyro and attitude estimate, the
  floor sensor, furniture under the drone. With it the parts of the firmware around the pilot that run whoever flies:
  what the app's sticks and turn buttons mean, and position hold.
- `flightlog.py`: reads the black box flights (`logs/blackbox/vN/`, from `tools/pull_blackbox.py`).

Checks against the real drone, always with the firmware's PID flying:

```
.venv/bin/python -m sim.check_flights                     # all logged flights: tilt, rotation, stick following, height hold
.venv/bin/python -m sim.check_test_flight logs/blackbox/v11/flight-0001.csv   # the Test button's steps, real vs sim
.venv/bin/python -m sim.fit_test_flight logs/blackbox/v11/flight-0001.csv     # thrust vs duty and motor lag from a test flight
```

Physics engine for later: [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (MIT), installed by
`requirements.txt` at the commit that was scanned. Not used yet; StampFly changes go in our own files, not in theirs.
