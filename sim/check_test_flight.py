"""Does the simulator answer the test flight's steps like the real drone? (the app's Steps test, fw 0.11.9+)

    .venv/bin/python -m sim.check_test_flight logs/blackbox/v11/flight-0001.csv [more flights...]

The simulator flies the same steps (PLAN, as stepsTest in app/lib/core/test_flights.dart) through the simulated firmware PID, from the
same height and battery. For each part: the average response to one step, real and simulated, side by side:
  thrust  height change (cm) and push (-az - 1, g) after a +10% step
  roll    roll angle (deg) after a half-stick step, pitch the same, turn: heading change (deg) after a half turn button step
Closed-loop, like the drone flies: this compares the whole chain (motors, body, PID), not one number at a time.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

from pid import firmware_pid as P
from sim import drone as S
from sim.fit_test_flight import parts
from sim.firmware_alt import FirmwareAlt
from sim.firmware_ahrs import FirmwareAhrs

# Same as stepsTest in app/lib/core/test_flights.dart: (amplitude, phase s, cycles)
PLAN = {"thrust": (0.10, 0.3, 6), "roll": (0.16, 0.3, 4), "pitch": (0.16, 0.3, 4), "turn": (0.5, 0.5, 3),
        "roll_swing": (0.24, 0.6, 2), "pitch_swing": (0.24, 0.6, 2)}  # swings: fw 0.11.12+
WINDOW = 0.6       # s of response after each step
AT_MS = (50, 100, 150, 200, 300, 450)


def wave(t, t0, amp, phase, cycles, swing=False):
    """The test's +amp, 0, -amp, 0 square wave, or a swing's +amp, -amp, -amp, +amp (0 outside the part)."""
    k = np.floor((t - t0) / phase).astype(int)
    on = (k >= 0) & (k < 4 * cycles)
    shape = np.array([1.0, -1.0, -1.0, 1.0] if swing else [1.0, 0.0, -1.0, 0.0])
    return np.where(on, amp * shape[np.clip(k, 0, None) % 4], 0.0)


def step_starts(t0, phase, cycles):
    """Start times of the +steps and the -steps."""
    return [t0 + 4 * phase * c for c in range(cycles)], [t0 + 4 * phase * c + 2 * phase for c in range(cycles)]


def average_step(t, y, starts_up, starts_down):
    """Mean response after a step (down steps flipped), relative to the value at the step, sampled at AT_MS."""
    tt = np.arange(0, WINDOW, 0.005)
    rows = [np.interp(t0 + tt, t, y) - np.interp(t0, t, y) for t0 in starts_up]
    rows += [-(np.interp(t0 + tt, t, y) - np.interp(t0, t, y)) for t0 in starts_down]
    m = np.mean(rows, 0)
    return [m[int(ms / 5)] for ms in AT_MS], np.std(rows, 0)[[int(ms / 5) for ms in AT_MS]] / np.sqrt(len(rows))


def simulate(part, t0, t1, real, n=8, over=None, alt_kw=None, ahrs_kw=None):
    """The simulated drone flying this part, from 1 s before it: times and the measured channels."""
    amp, phase, cycles = PLAN[part]
    start = t0 - 1.0
    seg = real[(real.t >= start) & (real.t <= t1)]
    s = S.Sim3D(n, 1, randomize=False)
    s.fw_alt = s.fw_ahrs = None  # made again below (alt_kw, ahrs_kw: settings to try), started at the real drone's state
    s.hold.on = "hold" in seg and bool(seg.hold.any())  # the test steps run with position hold on (fw 0.11.9+)
    # the PID holds the firmware's attitude estimate, and the black box logs it
    s.roll[:], s.pitch[:] = np.radians(seg.roll.iloc[0]), np.radians(seg.pitch.iloc[0])
    s.yaw[:] = np.radians(seg.yaw.iloc[0])
    s.fw_ahrs = FirmwareAhrs(n, s.rng, **(ahrs_kw or {}))
    s.fw_ahrs.reset(np.ones(n, bool), s.roll, s.pitch, s.yaw)
    s.roll_m[:], s.pitch_m[:], s.yaw_m[:] = s.roll, s.pitch, s.yaw
    for k, v in (over or {}).items():  # sim numbers to try instead (fitting): e.g. ex, delay (extra loops), A_r, rot_tau
        if isinstance(getattr(s, k, None), np.ndarray):
            getattr(s, k)[:] = v
        else:
            setattr(s, k, v)
    s.z[:] = s.z_est[:] = seg.alt.iloc[0]
    s.stick_left[:] = s.xy_left[:] = 1e9
    s.v_oc[:] = seg.vbat.iloc[0] + 0.08
    s.vz[:] = s.vz_est[:] = seg.vz.iloc[0]  # the real drone may still be climbing to its hop height
    # the PID flies on the firmware's height estimate, and the black box logs that estimate
    s.fw_alt = FirmwareAlt(n, s.rng, **(alt_kw or {}))
    s.fw_alt.reset(np.ones(n, bool), seg.alt.iloc[0], seg.vz.iloc[0])
    c = P.FirmwarePID3D(n)
    c.reset(np.ones(n, bool), s)
    c.height.alt_ref[:] = seg.alt_ref.iloc[0]
    loops = int((t1 - start) * S.LOOP_HZ)
    out = []
    for i in range(loops):
        t = start + i / S.LOOP_HZ
        swing = part.endswith("_swing")
        w = wave(np.array([t]), t0, amp, phase, cycles, swing)[0]
        s.stick[:] = 0.0
        s.vz_cmd = np.zeros(n)
        # flight_control.cpp: angle command 0.4 * (Stick + Test_roll), the sticks centred, so position hold stays on and its
        # correction (Stick) adds to the test's tilt. Until 2026-12-23 the replay pushed the stick instead: hold off
        s.hold.test[:, 0] = 0.5 * np.pi * 0.4 * w if part.startswith("roll") else 0.0
        s.hold.test[:, 1] = 0.5 * np.pi * 0.4 * w if part.startswith("pitch") else 0.0
        s.stick_r[:] = w if part == "turn" else 0.0
        s.v_oc[:] = np.interp(t, seg.t, seg.vbat) + 0.08
        td = c.height(s)
        if part == "thrust":  # flight_control.cpp: Thrust_command += Test_step * Thrust0 * V, after the +-15% clamp
            td = td + w * S.hover_duty(s.v_oc - 0.08)
        s.step4(c.attitude(s, td))
        # what the black box logs: the estimates (roll_m.. and z_est), not the true values
        out.append(np.c_[np.full(n, t), np.degrees(s.roll_m), np.degrees(s.pitch_m), np.degrees(s.yaw_m), s.z_est])
    o = np.array(out)  # T x n x 5
    return o[:, 0, 0], o[:, :, 1].mean(1), o[:, :, 2].mean(1), o[:, :, 3].mean(1), o[:, :, 4].mean(1)


def main(paths):
    hdr = "  ".join(f"{ms:>4d}ms" for ms in AT_MS)
    for p in map(pathlib.Path, paths):
        f = pd.read_csv(p)
        print(f"{p.name}: average response to one step, real (+- its spread) vs sim")
        for part, (t0, t1) in parts(p).items():
            amp, phase, cycles = PLAN[part]
            up, down = step_starts(t0, phase, cycles)
            st, roll, pitch, yaw, z = simulate(part, t0, t1, f)
            if part.endswith("_swing"):  # height while moving: error from the height target, real vs sim
                g = f[(f.t >= t0) & (f.t < t1)]
                k = st >= t0
                axis = part.split("_")[0]
                ref = f[f.t >= t0 - 1.0].alt_ref.iloc[0]
                print(f"  {part:11s} height error rms real {100 * np.sqrt(np.mean((g.alt - g.alt_ref) ** 2)):.1f} cm, sim "
                      f"{100 * np.sqrt(np.mean((z[k] - ref) ** 2)):.1f} cm | height range real {100 * np.ptp(g.alt):.1f}, sim "
                      f"{100 * np.ptp(z[k]):.1f} cm | {axis} max real {g[axis].abs().max():.1f}, sim "
                      f"{np.abs(roll if axis == 'roll' else pitch)[k].max():.1f} deg")
                continue
            if part == "thrust":
                chans = [("height cm", 100 * f.alt.values, 100 * z)]
            elif part == "turn":
                chans = [("heading deg", np.unwrap(np.radians(f.yaw.values)) * 180 / np.pi, np.unwrap(np.radians(yaw)) * 180 / np.pi)]
            else:
                chans = [(f"{part} deg", f[part].values, roll if part == "roll" else pitch)]
            for label, real_y, sim_y in chans:
                # The whole part: how much it moves (sd of the detrended trace), and how much later the real one answers
                tt = np.arange(t0, t1, 0.005)
                ry, sy = np.interp(tt, f.t.values, real_y), np.interp(tt, st, sim_y)
                ry, sy = ry - np.polyval(np.polyfit(tt, ry, 1), tt), sy - np.polyval(np.polyfit(tt, sy, 1), tt)
                lags = np.arange(-60, 61)  # x 5 ms
                cc = [np.corrcoef(ry[max(0, k):len(ry) + min(0, k)], sy[max(0, -k):len(sy) - max(0, k)])[0, 1] for k in lags]
                k = lags[int(np.argmax(cc))]
                print(f"  {part:6s} whole part: real moves {ry.std():.2f}, sim {sy.std():.2f} ({label}); real answers "
                      f"{k * 5:+d} ms after the sim (correlation {max(cc):.2f})")
                r, e = average_step(f.t.values, real_y, up, down)
                s_, _ = average_step(st, sim_y, up, down)
                print(f"  {part:6s} {label:12s}          {hdr}")
                print(f"  {'':6s} {'real':12s}          " + "  ".join(f"{v:+6.2f}" for v in r))
                print(f"  {'':6s} {'  +-':12s}          " + "  ".join(f"{v:6.2f}" for v in e))
                print(f"  {'':6s} {'sim':12s}          " + "  ".join(f"{v:+6.2f}" for v in s_))


if __name__ == "__main__":
    main(sys.argv[1:])
