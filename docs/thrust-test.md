# Thrust test: real motors -> simulator

Measures the thrust the motors give at each duty, so the simulator (gym-pybullet-drones, `nn/README.md`) uses the
StampFly's own numbers instead of the Crazyflie's. Firmware 0.11.8 or later.

## Setup

- Kitchen scale with 0.1 g steps (1 g works, less precise).
- A heavy block (a mug full of water, a brick: 300 g or more). Strap the drone **upside down** on top of it with tape
  or rubber bands, props pointing up, so the props blow air **up** and push the drone **down** onto the scale.
  Keep the props a few cm above the block's edge, nothing in their way.
- Fully charged battery (check the boot voltage), charger switch 1-0.
- Weigh the drone alone first, battery in: that is the mass for the simulator.
- Zero (tare) the scale with the strapped drone on it.
- Safety glasses, hands and cables away from the props.

## Run

From the Mac, on the same WiFi: `nc stampfly.local 23`

1. `thrust all props`: all four motors together, duty 0.1 to 0.8. This gives the main curve.
2. `thrust fr props`, then `fl`, `rr`, `rl`: one motor at a time (shows if one motor is weaker than the others).

Each step spins for 6 s. Read the scale after about 2 s, once it settles, and note the number. Then 3 s off.
Press Enter to stop at once. It also stops by itself if the connection drops or the drone jolts (comes loose).

The drone prints one line per step: duty, battery voltage under load, current. Next to each line, write the scale reading
in grams. Upside down, the thrust pushes the drone onto the scale, so the reading goes up from the tared zero:
that increase is the thrust.

Let the battery rest a few minutes between runs, and recharge if it falls under 3.6 V: thrust depends on voltage.

## What comes out

Paste the printed lines with your grams. From them: thrust vs duty x voltage (the motor curve), the hover
duty check (four motors together must lift about the drone's weight near the firmware's hover duty), and per-motor
strength. Those go into the StampFly drone model for the simulator. Then the simulator replays the logged flights
(as `sim3d_check.py` does) and must match them before any PPO training.
