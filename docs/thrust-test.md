# Thrust test: real motors -> simulator

## Test flight (firmware 0.11.9+, no scale needed)

Parked, tethered, pilot switch on PID (for fitting the simulator; the network can fly it too): **Steps test** in the app's ⋮ menu. The drone calibrates, hops to its height and, after
5 s, runs its tests by itself (app: `stepsTest` in app/lib/core/test_flights.dart), then lands. About 40 s:

| Part | What it does |
|---|---|
| rest, 3 s | nothing: noise and room air |
| thrust steps, 7.2 s | +10%, 0, -10%, 0 of hover thrust, 0.3 s each, 6 times |
| roll steps, 4.8 s | half stick right, 0, left, 0, 0.3 s each, 4 times (about 6 deg) |
| pitch steps, 4.8 s | the same forward/back |
| turn steps, 6 s | half turn button right, 0, left, 0, 0.5 s each, 3 times |

1 s rests in between, 2 s at the end. Touch the pad, a turn button or up/down at any time and the tests stop: you fly it
from there and land with **Land**. A wall ahead (front sensor) also stops them. Land and Kill always work.

The black box records the whole flight at 100 Hz (really ~80) to storage. After landing:
`python3 tools/pull_blackbox.py`. Each part starts at its `test: ...` line in the flight's `-events.txt`.

## On a scale (optional, the whole duty range)

Measures the thrust the motors give at each duty, so the simulator (gym-pybullet-drones, `nn/README.md`) uses the
StampFly's own numbers instead of the Crazyflie's. Firmware 0.11.8 or later.

### Setup

- Kitchen scale with 0.1 g steps (1 g works, less precise).
- A heavy block (a mug full of water, a brick: 300 g or more). Strap the drone **upside down** on top of it with tape
  or rubber bands, props pointing up, so the props blow air **up** and push the drone **down** onto the scale.
  Keep the props a few cm above the block's edge, nothing in their way.
- Fully charged battery (check the boot voltage), charger switch 1-0.
- Weigh the drone alone first, battery in: that is the mass for the simulator.
- Zero (tare) the scale with the strapped drone on it.
- Safety glasses, hands and cables away from the props.

### Run

From the Mac, on the same WiFi: `nc stampfly.local 23`

1. `thrust all props`: all four motors together, duty 0.1 to 0.8. This gives the main curve.
2. `thrust fr props`, then `fl`, `rr`, `rl`: one motor at a time (shows if one motor is weaker than the others).

Each step spins for 6 s. Read the scale after about 2 s, once it settles, and note the number. Then 3 s off.
Press Enter to stop at once. It also stops by itself if the connection drops or the drone jolts (comes loose).

The drone prints one line per step: duty, battery voltage under load, current. Next to each line, write the scale reading
in grams. Upside down, the thrust pushes the drone onto the scale, so the reading goes up from the tared zero:
that increase is the thrust.

Let the battery rest a few minutes between runs, and recharge if it falls under 3.6 V: thrust depends on voltage.

### What comes out

Paste the printed lines with your grams. From them: thrust vs duty x voltage (the motor curve), the hover
duty check (four motors together must lift about the drone's weight near the firmware's hover duty), and per-motor
strength. Those go into the StampFly drone model for the simulator. Then the simulator replays the logged flights
(as `sim/check_flights.py` does) and must match them before any PPO training.
