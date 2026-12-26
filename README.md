# stampfly-neural-pilot

**Teaching a small drone to fly better by itself.**

We took a [StampFly](https://github.com/m5stack/M5StampFly), a 37 g drone, tuned its controller, and then trained a neural network to fly it
better.

![Stock PID, score 0; tuned PID, 0.70; network trained with PPO, 0.85; 1 is the goal](docs/story.svg)

1. **Stock PID.** The controller the drone comes with. It flies, but not well.
2. **Tuned PID.** We tuned it for our drone. Much better, but it is a fixed formula: it never learns.
3. **Network + PPO.** The network starts as a copy of the tuned PID, then practises in a simulator until it flies better.

## Why PPO?
Nobody can tell a network the right motor power for every moment. We can only say how good a flight was. PPO learns from exactly that:
**try, get points, do more of what worked**.

It practises in a simulator made to behave like our drone, where crashes cost nothing.

## How it works
![Copy the PID, practise in the simulator, pass the exam, fly the drone, use its flight logs to improve the simulator](docs/how-it-works.svg)

## Where we are
- The network flies the real drone, from take-off to landing.
- In the simulator it beats our tuned PID, most of all in landing softly.
- **Next:** the same real flights with both, to see if it is better in the real world too.
- **Later:** commands like "1 m forward, turn left", then small tasks by itself.

## Look inside
| Folder | What |
|---|---|
| [`app/`](app/) | The phone app |
| [`firmware/`](firmware/) | What runs on the drone |
| [`sim/`](sim/) | The simulator |
| [`pid/`](pid/) | The tuned PID |
| [`nn/`](nn/) | The network: how to train it, all scores |
| [`tools/`](tools/) | Flight logs and updates over WiFi |
| [`docs/`](docs/) | More details, like [what we tuned](docs/tuned-pid.md) |

**Safety:** test with the props off first, then on a short tether. **Kill** in the app stops the motors.

## Credits
Firmware based on [M5StampFly](https://github.com/m5stack/M5StampFly) (MIT, Kouhei Ito and M5Stack). Floor sensor from
[TinyFlight](https://github.com/hybridgroup/tinyflight) (Apache 2.0) and the
[Bitcraze PMW3901 driver](https://github.com/bitcraze/Bitcraze_PMW3901) (MIT).

License: MIT, see [LICENSE](LICENSE), [`firmware/LICENSE`](firmware/LICENSE) and Bosch's in `firmware/lib/bmi270`.
