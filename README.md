# stampfly-neural-pilot

A neural network that flies a [M5Stack StampFly](https://github.com/m5stack/M5StampFly) (a 37 g quadcopter) from a phone app, in
place of its PID controller. It starts as a copy of the PID and learns to fly better in a simulator (reinforcement learning, PPO).
The PID stays on board: it takes over and lands if the network gets into trouble.

```
phone app ──BLE──▶ drone: PID or network ──▶ 4 motors
                     │                 ▲
                     └─ flight logs ──▶ simulator ──▶ PPO training
```

## Status
The network on the drone, **Condor-1**, was trained from zero and flies the real drone from take-off to landing.

In the simulator, **0 = the stock drone, 1 = our goal**:

| | Stock drone | Our PID | Condor-1 |
|---|---|---|---|
| **Score** | 0 | 0.65 | **0.77** |
| Take-off | 0 | 0.73 | 0.74 |
| Holding its place | 0 | 0.77 | 0.82 |
| Moving | 0 | 0.70 | 0.73 |
| Landing | 0 | 0.22 | 0.66 |
| Crashes | 0 | 0.81 | 0.92 |

How it is measured, and all networks: [nn/README.md](nn/README.md#the-score).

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
