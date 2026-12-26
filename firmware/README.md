# StampFly firmware

The drone side of the project: flight control (the PID chain, or the pilot network), the BLE link to
the app, failsafes, and the black box flight recorder that everything in `../nn/` is calibrated on.

**Hardware:** M5Stamp Fly v1.1 (ESP32-S3, IMU, barometer, ToF distance sensors facing down and forward, 300mAh LiPo; a PMW3901 floor sensor according to M5Stack's pin map, used for position hold from 0.10.0). iPhone with the app in `app/`.

## What changed from the stock firmware
Based on [m5stack/M5StampFly](https://github.com/m5stack/M5StampFly) (MIT, original authors Kouhei Ito and M5Stack).

- `src/rc.cpp`: the ESP-NOW joystick link is replaced by BLE using the [RoboLink protocol](../docs/robolink-protocol.md).
- `src/mission.cpp` (new): the hop mission and failsafes; sticks and the obstacle stop also work while landing.
- `src/flow.cpp` (new): the PMW3901 floor sensor: speed over the floor.
- `src/poshold.cpp` (new, 0.10.0): position hold with the sticks centred. Switches itself off for the flight if the drone speeds up instead of stopping.
- `src/blackbox.cpp` (new): flight recorder (25 Hz, plus one 2 s fast tilt burst per flight), packed and written to flash during the flight (`src/bb_codec.hpp`), pulled over the WiFi CLI.
- `src/sensor.cpp`: the attitude filter gets the real time step (it assumed 400 Hz, so every turn read 16% short).
- `src/wifi_cli.cpp` (new, 0.11.3): black box download and firmware updates over one TCP port (23). No web server.
- `src/nn_pilot.cpp` (new): the pilot network. Flies when chosen in the app (PID at power-on), otherwise only recorded.
- Flight behaviour (PID gains are the original ones): see [docs/tuned-pid.md](../docs/tuned-pid.md).
- `platformio.ini`: platform and libraries pinned. The newest ESP32 platform does not build this code.

## Behaviour
| Trigger | Result |
|---|---|
| **Hop** in the app | Calibrates the gyro first on the ground (about 3.5 s, app shows PREPARING: keep it still, up to 5° tilted is fine; the very first time also flat, to learn what level is. After that every flight that holds its place corrects the level a little), then spins up (about 2.5 s), takes off to 0.60 m, hovers 15 s, lands by itself. Touch any control and it stays up under your control until you land. Land or Kill during PREPARING cancels the takeoff |
| **Roll** in the app | Barrel roll, PID only: climbs about 0.8 m, turns once around its nose, catches itself and goes back to its height. Refused under 0.9 m, over 1.4 m, under 3.80 V in flight (needs a fresh battery), with something less than 1 m ahead, or in the first seconds. Called off when the height sensor is silent or disagrees in the climb. Needs at least 3 m of free height: outdoors. The first try (0.12.0) hit the ceiling: its climb speed came from the accelerometer, which reads too low with more thrust; since 0.12.1 from the motors and the height sensor, simulated only (`python -m sim.check_tricks`) |
| **Land** | Auto landing (descends about 0.15 m/s) |
| **Kill** (hold) | Motors off immediately |
| **Drag pad** / **▲ ▼** while flying | Tilts up to 11.5° toward the drag; ▲ ▼ climb or sink at up to 0.4 m/s and hold where released (max 1.2 m). Flying onto a bed or table, the height is kept (steps over 25 cm). Release = stop and hold the spot (floor sensor). The first stick input turns the hop timer off |
| No heartbeat from the app for 0.5 s (app closed, phone locked, out of range) | Auto landing |
| Something within 0.25 m in front (front ToF, about 10 Hz in flight) | From 2 m in it brakes when it closes in too fast, also when only drifting. From 1.2 m in, forward counts less and less; at 0.35 m it is ignored and it tilts back, harder the closer it gets, to keep 0.25 m free (pulling back yourself is never reduced). Front only: sides and back are unprotected, thin things (cables, chair legs) may be missed |
| Tilt over 60° | Motors off |
| Above 1.5 m | Sinks gently back |
| Battery low, height sensor silent, or barometer over 2.5 m | Auto landing |
| Button on the StampS3 | Reboots (motors off) |

Takeoff is refused unless the drone is parked, the app is connected, the battery is at least 3.7 V, and the drone is level.

## Setup
- **Flash over USB:** unplug the battery, connect USB-C, then `pio run -t upload` in this folder. The port shows up as `/dev/cu.usbmodem*`.
- **WiFi CLI (port 23):** put your WiFi name and password in `src/secrets.h` (gitignored, template in `src/secrets.example.h`) and flash once over USB. The app shows "CLI at stampfly.local port 23" when it joins the WiFi. While parked, from the Mac on the same WiFi: `pio run -e ota -t upload` (firmware update, `tools/flash_wifi.py`), `python3 tools/pull_blackbox.py` (flights), or `nc stampfly.local 23` and type `help`. Bench motor test, **props off**: `motors` (all four, 2 s each) or `motors fr` (one motor, 5 pulses): current, battery sag and vibration per motor. The app's test flights (⋮ menu, planned in `app/lib/core/test_flights.dart`) fly on their own. **Bed test**: over a bed 1 m ahead and back, PID or network. **Steps test**: hop, thrust/tilt/turn steps, land, recorded at 100 Hz (`docs/thrust-test.md`). Thrust test, **props on, drone strapped down on a scale** (`docs/thrust-test.md`): `thrust all props` or `thrust fr props [max duty]`. Add `--upload-port <ip>` / `--host <ip>` if `stampfly.local` is not found. No web server.
- **Restore stock firmware:** see `../firmware-backups/README.md` (kept local).
- **App:** `cd app && flutter run` on the iPhone. The scan list also has a **Simulated StampFly** for testing the UI without the drone.
- **Logs for analysis:** the drone records each flight (black box, `src/blackbox.cpp`) whole, and keeps the last ~20 minutes in flash. With it parked and on WiFi, `python3 tools/pull_blackbox.py` on the Mac pulls them into `logs/blackbox/vN/` (one folder per record format) as CSV.

## Safety
- First tests: **props off**. Then props on, on a short cord tied under the body to something heavy.
- First manual test: tiny drags only, and check the direction. If it goes the wrong way, flip `STICK_ROLL_SIGN` or `STICK_PITCH_SIGN` in `src/rc.cpp`.
- Empty room, soft floor, nobody within 2 m.

## Notes
- 2026-12-14, first hardware tests: BLE link, telemetry, Mac logs and calibration work.
  - Hop spins up for about 2.5 s before lift-off. Land pressed during that time stops the motors (it is still on the ground), which looked like a kill.
  - One lift-off to about 0.2 m ended in a motor cut from the stock over-G protection (jolt over 2 g). Now logged.
  - Battery at 3.70 V resting sags to 3.4 V under load: takeoff is refused below 3.7 V. The drone cannot charge its battery over USB-C (no charger on the board); use the Atom JoyStick slot or a JST-PH LiPo charger, checking polarity first.
  - Calibrate only on a flat table, untouched: hand-held runs gave trims that varied by several degrees.
  - Next: charged battery, tethered hop without touching anything, then check whether drift is steady (calibration) or random (needs optical flow).
