# stampfly-neural-pilot

A neural network that flies a [M5Stack StampFly](https://github.com/m5stack/M5StampFly) (a 37 g quadcopter) from a phone app, in
place of its PID controller. It starts as a copy of the PID and learns to fly better in a simulator (reinforcement learning, PPO).
The PID stays on board: it takes over and lands if the network gets into trouble.

```
phone app ──BLE──▶ drone: PID or network ──▶ 4 motors
                     │                 ▲
                     └─ flight logs ──▶ simulator ──▶ PPO training
```

## Status (2026-12-25)
The network on the drone, **Condor-1**, has flown five times for real, over a bed too. Twice the safety net made it land: a false laser
reading, and the edge of a bed read as sinking (both corrected; the second not flown yet).

In the simulator, on 4608 flights it never saw:

| | PID | Condor-1 |
|---|---|---|
| **Score** (PID = 1, bigger is better) | 1 | **1.32** |
| Take-off | 1 | 1.03 |
| Holding its place | 1 | 1.18 |
| Moving | 1 | 1.04 |
| Landing | 1 | 1.61 |
| Crashes | 56 | **22** |

Whether it beats the PID on the real drone is not measured yet.

**Next:** the same real flights with the PID and the network, then better networks.
**Later:** commands like "1 m forward, turn left", then tasks by itself, like mapping a room.

## Use it
Python, from the repo root:

```
uv venv .venv --python 3.12
CFLAGS="-Dfdopen=fdopen" uv pip install --python .venv/bin/python -r requirements.txt

nn/train.sh condor 1                     # train a network from zero and score it
.venv/bin/python tools/pull_blackbox.py  # get the flight logs over WiFi
```

Putting a network on the drone: [nn/README.md](nn/README.md). Building and flashing: [firmware/README.md](firmware/README.md).

| Folder | What |
|---|---|
| [`app/`](app/) | Flutter app: sticks, Hop / Land / Kill, live numbers |
| [`firmware/`](firmware/) | What runs on the drone |
| [`sim/`](sim/) | The simulator, fitted to real flights |
| [`pid/`](pid/) | The drone's PID in Python, the one to beat |
| [`nn/`](nn/) | Training, scores of all networks, export to the drone |
| [`tools/`](tools/) | Flight logs and firmware updates over WiFi |
| [`docs/`](docs/) | App protocol, thrust test, [what we changed in the original PID](docs/tuned-pid.md) |

## Safety
Test with the props off first, then on a short tether. **Kill** in the app cuts the motors. The drone lands by itself when it loses the
app, the battery is low or it flies too high.

## Credits
Firmware based on [M5StampFly](https://github.com/m5stack/M5StampFly) (MIT, Kouhei Ito and M5Stack). Floor sensor from
[TinyFlight](https://github.com/hybridgroup/tinyflight) (Apache 2.0) and the
[Bitcraze PMW3901 driver](https://github.com/bitcraze/Bitcraze_PMW3901) (MIT).

License: MIT, see [LICENSE](LICENSE), [`firmware/LICENSE`](firmware/LICENSE) and Bosch's in `firmware/lib/bmi270`.
