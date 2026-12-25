# stampfly-neural-pilot

A neural network that flies a [M5Stack StampFly](https://github.com/m5stack/M5StampFly) (a 37 g ESP32-S3 quadcopter) from a
phone app's sticks, in place of the drone's whole PID chain.

## Goal
The network starts as a copy of the PID, then explores in a simulator (reinforcement learning, PPO) how to fly better than it:

- smoother flight, less wobble
- softer take-off and landing
- follows the sticks more closely and stops sooner when they are released
- holds its height when it passes over a step or furniture
- uses less battery

The PID stays on board: it is what the network is measured against, and it takes over and lands if the network gets into trouble.

### Where this is going
1. **Hold its place.** With the sticks centred it stays over its spot, using the floor movement sensor. First in the PID, which
   then becomes the baseline to beat.
2. **A network that feels where it is going.** It gets the drone's speed over the floor next to the height, barometer and motion
   sensors, so it can learn steadier hovering, cleaner take-offs and landings, and more precise moves than the PID.
3. **Follow directions.** Commands like "1 m forward, turn left, stop" in place of sticks: a planner gives the directions, the
   pilot network flies them.
4. **Do a task by itself.** For example map a room: fly a route, turn to measure the walls with the front sensor, avoid
   obstacles, come back and land.

### Status (2026-12-25)
- **Firmware 0.11.17** carries network Condor-1, trained from zero. It has flown three times for real, over a bed too. On the first and the
  last (about 25 s each, take-off to landing) the safety net never stepped in; on the second one false laser reading of 5 m made it land (fixed).
- **New edge check** (`firmware/src/surface.hpp`: did the drone climb, or did the furniture below begin or end?): flying onto the bed the height now
  stays; coming off it the drone still dips ~0.35 m and its height is ~0.14 m wrong afterwards. The PID is on at power-on; the app's PID / Network
  switch changes it while parked. 0.11.13 carried Buzzard, which flew once for real (52 s, take-off to landing, the safety net never
  stepped in): too little to say it beats the PID on the real drone.
- **In the simulator Buzzard flies better than the PID** on most counts (table below). The app's test flight (⋮ menu) flies by
  itself (hop, thrust / tilt / turn steps, roll and pitch swings, landing), which the simulator is fitted on: step responses
  correlate 0.90-0.99 with the real ones on full batteries.
- **Buzzard has not been reproduced yet.** Its weights are in `nn_pilot_weights.h` of commit `e187405`, but it was trained in two runs with older
  code (60M steps with commit `e26710b`, then 20M with about `dc8a358`), never repeated. **Condor and Eagle can be trained again with one
  command**, `nn/train.sh condor 1` ([nn/README.md](nn/README.md)).
- **Three recipes trained from zero on the corrected simulator (Condor, Dove, Eagle) also fly better than the PID there**; of these only Condor-1 has flown for real.
  **No recipe gives 1.30 every time**: the seed (the luck of the run) moves the total by 0.1-0.2. Condor gave 1.32, 1.19 and 1.10, Eagle 1.19 and 1.29.
  They crash less (22 to 49 against 56 in 4608 flights), hold their place better and land softer. Where each is still weaker:
  - Condor and Dove go further past the take-off height (worst 10% of flights 5-9 cm, PID 3 cm); Condor-2 and -3 also point the nose
    1.3 deg off (PID 0.4);
  - Eagle-1 no longer does (3.6 cm), but its nose is 1.9 deg off (PID 0.4) and it slides a little more at take-off (31 against 28 cm);
    Eagle-2 has neither problem, but goes 5 cm past the height.

Networks have bird names in alphabetical order, oldest first; the number is the seed (names and old numbers: [nn/README.md](nn/README.md)).

**Score, PID = 1, bigger is better** (`accept --exams 6`, the same 4608 unseen flights for each):

| | take-off | hold | move | landing | crashes | **total** |
|---|---|---|---|---|---|---|
| PID | 1 | 1 | 1 | 1 | 1 | **1** |
| Condor-1 (on the drone) | 1.03 | 1.18 | 1.04 | 1.61 | 2.55 | **1.32** |
| Buzzard | 1.27 | 1.23 | 1.04 | 1.61 | 1.47 | **1.30** |
| Eagle-2 | 1.15 | 1.18 | 1.02 | 1.52 | 1.93 | **1.29** |
| Dove | 0.99 | 1.07 | 0.95 | 1.45 | 2.07 | **1.20** |
| Eagle-1 | 1.23 | 1.15 | 0.97 | 1.25 | 1.47 | **1.19** |
| Condor-2 | 1.09 | 1.09 | 0.95 | 1.44 | 1.56 | **1.19** |
| Condor-3 (fails) | 1.00 | 1.02 | 0.98 | 1.49 | 1.14 | **1.10** |

Each number is how many times smaller the network's error is than the PID's; the five count the same in the total. A few hundredths
apart is luck. A network passes `accept` with a total of at least 1.15, no stage under 0.90, no more crashes than the PID, and nothing
one would notice in flight (such as 10 cm past the take-off height in the worst 10%, or the nose 3 deg off). All but Condor-3 pass; new
networks aim for 1.30 or more. This rule
is from 2026-12-25, set after seeing the first four; the one before failed a network for a single goal clearly worse than the PID's.

Buzzard in detail:

| Simulated flights, lower is better | PID | Buzzard |
|---|---|---|
| crashes in 4608 flights | 56 | **38** |
| take-off, sinks back after it | 4.6 cm | **0.1 cm** |
| take-off, slides sideways | 28 cm | **26 cm** |
| take-off, past its height | 1.0 cm | 0.9 cm |
| the same, worst 10% of flights | 2.8 cm | 3.2 cm |
| distance from its spot | 9.6 cm | **6.7 cm** |
| rolls on after the stick is released | 53 cm | **35 cm** |
| height error | 10.5 cm | **8.7 cm** |
| moves up/down over a step or furniture | 9.9 cm | **8.0 cm** |
| touchdown speed | 0.62 m/s | **0.27 m/s** |
| wobble | 17.4 deg/s | 17.9 deg/s |
| nose direction error | **0.4 deg** | 0.7 deg |

Mean over the same 4608 flights, on the corrected simulator.

- **Next**: equal real flights, PID against network; the dip when it leaves furniture;
  better networks
  from the Condor recipe.

## What we changed over the original firmware
Original: **https://github.com/m5stack/M5StampFly**. The PID and all its gains are the original ones.

- **Fixes:** the height sensor answered late, turns were read 16% short, a landing could cut the motors in mid-air.
- **Flight:** the up/down buttons set the climb speed directly, the nose holds its direction, height is kept over furniture,
  and take-off no longer overshoots.
- **New:** position hold with the floor movement sensor, phone app over Bluetooth, failsafes and a front obstacle stop, a flight recorder, updates over WiFi, and the pilot network.

Settings and reasons: [docs/tuned-pid.md](docs/tuned-pid.md). Every firmware change: [firmware/README.md](firmware/README.md).

```
phone app ──BLE──▶ drone (ESP32-S3) ──▶ 4 motors
  sticks              PID chain, or the pilot network (chosen in the app)
                        │
                        └─ black box ──WiFi──▶ Mac: logs ──▶ simulator calibration ──▶ PPO training ──▶ weights ─┐
                                                                                                                 │
                        pilot network on the drone  ◀────────────────────────────────────── export (C header) ◀─┘
```

## Layout
| Folder | What |
|---|---|
| [`app/`](app/) | Flutter app: finds the drone over BLE, sticks, Hop / Land / Kill, test flight in the ⋮ menu, live telemetry |
| [`firmware/`](firmware/) | Drone firmware (PlatformIO): flight control, BLE link, failsafes, black box, test flight, the pilot network |
| [`sim/`](sim/) | The simulator: the virtual drone and room the pilots fly in, and its checks against the real flights |
| [`pid/`](pid/) | The firmware's PID in Python: the baseline pilot in the simulator, the one the network has to beat |
| [`nn/`](nn/) | The pilot network: PPO training in the simulator, acceptance test against the PID, export to the firmware |
| [`tools/`](tools/) | `pull_blackbox.py` (recorded flights over WiFi into `logs/blackbox/vN/`), `flash_wifi.py` (firmware update) |
| [`docs/`](docs/) | The RoboLink BLE protocol, and [what we changed over the original PID](docs/tuned-pid.md) |

Flight logs, hardware notes and firmware backups stay local (gitignored).

Python (`sim/`, `pid/`, `nn/`) runs from the repo root, one environment for all three:
`uv venv .venv --python 3.12 && CFLAGS="-Dfdopen=fdopen" uv pip install --python .venv/bin/python -r requirements.txt`,
then for example `.venv/bin/python -m sim.check_flights` or `.venv/bin/python -m nn.rl_pilot accept --policy nn/out/NAME.zip`.

## How it works
1. **Black box.** The drone records every flight at 100 Hz straight to its flash and serves it over WiFi. The app's test
   flight (⋮ menu) flies on its own (thrust, tilt and turn steps) for measuring the drone.
2. **Simulator from the logs.** `sim/drone.py` models the drone (4 motors, roll/pitch/yaw, height, battery, air,
   hits). Its numbers come from the logs: hover thrust vs battery, air turbulence, rotation strength and motor lag, the
   restoring push when moving sideways. The pilots fly on the firmware's own height and attitude estimates, ported line by
   line. `pid/firmware_pid.py` is the firmware's PID chain ported 1:1, the pilot it is checked with:
   `sim/check_flights.py` flies the logged sticks, `sim/check_test_flight.py` the test flights, and both compare with the
   real drone.
3. **PPO.** `nn/rl_pilot.py` trains a small network (64 -> 64, thrust and roll/pitch/yaw push, limited, through the
   firmware mixer) on thousands of randomised drones: it starts as a copy of the PID, then PPO improves it with a curriculum
   of problems seen in the logs (weak motor, battery sag, calibration error, air, hits).
4. **Test.** It must beat the PID on simulated flights it never saw before it goes on the drone.
5. **Fly.** PID / network switch in the app; on any trouble the PID takes over and lands.

## Safety
Props off for first tests, then a short tether. The app's Kill button cuts the motors; the drone lands by itself when
the app's heartbeat stops, the battery is low, or it flies too high, and cuts the motors past 60° of tilt.

## Credits
Firmware based on [m5stack/M5StampFly](https://github.com/m5stack/M5StampFly) (MIT, Kouhei Ito and M5Stack). Floor sensor axes
and method from [hybridgroup/tinyflight](https://github.com/hybridgroup/tinyflight) (Apache 2.0), its register setup from the
[Bitcraze PMW3901 driver](https://github.com/bitcraze/Bitcraze_PMW3901) (MIT).

## License

MIT, see [LICENSE](LICENSE). The firmware builds on M5Stack's StampFly firmware (MIT, see
[`firmware/LICENSE`](firmware/LICENSE)), and `firmware/lib/bmi270` keeps Bosch Sensortec's license.
