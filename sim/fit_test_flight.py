"""Fits the simulator's motor and rotation numbers on a test flight (the app's Steps test, fw 0.11.9+, black box at 100 Hz).

    .venv/bin/python -m sim.fit_test_flight logs/blackbox/v11/flight-0001.csv [more flights...]

Each part of the test starts at its "test: ..." line in the flight's -events.txt. Per part:
  thrust steps  specific force along the body axis (-az, in units of g) = K * (u / u0) ** ex, u = lag(duty x volts, tau)
                a delay and a first-order lag tau: height.py's ex and tau, which the closed-loop flights could not pin down
  roll / pitch / turn: not fitted one number at a time. In closed loop the PID's motor differences answer the room's
                turbulence, which biases such a fit far low (first try: A 13-100 where the sim has 129-500). Those parts are
                compared whole, real vs simulated, by check_test_flight.py.
Every fit is also run on each half of its part on its own: two halves that agree mean the number is measured, not noise.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

from sim import drone

MOTORS = ["m_fr", "m_fl", "m_rr", "m_rl"]
SIGNS = {"roll": (-1, 1, -1, 1), "pitch": (1, 1, -1, -1), "turn": (1, -1, -1, 1)}  # fr, fl, rr, rl
RATE = {"roll": "p", "pitch": "q", "turn": "r"}
NOW = {"ex": "0.8-1.3 (1.0)", "tau": "20-70 ms (35)", "roll": f"{drone.A_ROLL:.0f}", "pitch": f"{drone.A_PITCH:.0f}",
       "turn": f"{drone.A_YAW:.0f}", "rot_tau": "15-40 ms (25)"}


def parts(csv: pathlib.Path) -> dict:
    """{part name: (t0, t1)} from the events, times as in the CSV."""
    lines = [ln.split(None, 1) for ln in (csv.with_name(csv.stem + "-events.txt")).read_text().splitlines() if ln.strip()]
    # the events file also keeps lines from before this recording (an earlier flight's test): only the ones inside it
    t_first = float(pd.read_csv(csv, usecols=["t"], nrows=1).t.iloc[0])
    lines = [(t, txt) for t, txt in lines if float(t) >= t_first]
    marks = [(float(t), txt.split("test: ", 1)[1]) for t, txt in lines if "I|test: " in txt]
    ends = [float(t) for t, txt in lines if "test flight:" in txt and "hop, tests" not in txt]
    out = {}
    for k, (t0, name) in enumerate(marks):
        t1 = marks[k + 1][0] if k + 1 < len(marks) else (ends[0] if ends else t0 + 2)
        if name != "rest":
            out[name.split()[0] + ("_swing" if "swing" in name else "")] = (t0, t1)  # "roll swings" -> roll_swing
    return out


def lag(x, t, delay, tau):
    """x delayed by `delay` s, then through a first-order lag tau (s), on the real sample times."""
    y = np.interp(t - delay, t, x)
    if tau <= 0:
        return y
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        k = 1 - np.exp(-(t[i] - t[i - 1]) / tau)
        out[i] = out[i - 1] + k * (y[i] - out[i - 1])
    return out


def fit_thrust(f, m):
    t, sf = f.t.values, -f.az.values
    u = f[MOTORS].mean(axis=1).values / 255 * f.vbat.values
    u0 = u[m].mean()
    best = None
    for delay in np.arange(0, 0.051, 0.005):
        for tau in np.arange(0, 0.081, 0.005):
            x = np.log(np.maximum(lag(u, t, delay, tau)[m] / u0, 1e-3))
            for ex in np.arange(0.6, 2.61, 0.05):
                g = np.exp(ex * x)
                K = (g @ sf[m]) / (g @ g)
                e = ((sf[m] - K * g) ** 2).mean()
                if best is None or e < best[0]:
                    best = (e, delay, tau, ex, K)
    e, delay, tau, ex, K = best
    return dict(ex=ex, tau_ms=tau * 1000, delay_ms=delay * 1000, K=K, r2=1 - e / sf[m].var(), hover_dxv=u0)


def fit_rot(f, m, name, H=0.12):
    """Integral form, so no derivative of the noisy rate: w(t+H) - w(t) = A * int(lag(diff)) - D * int(w) + b * H."""
    t = f.t.values
    w = np.radians(f[RATE[name]].values)
    diff = (f[MOTORS].values / 255) @ np.array(SIGNS[name], float)
    idx = np.flatnonzero(m)
    ends = np.searchsorted(t, t[idx] + H)
    ok = ends < len(t)
    i0, i1 = idx[ok], ends[ok]
    keep = m[i1]
    i0, i1 = i0[keep], i1[keep]
    cw = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(t))]
    y = w[i1] - w[i0]
    Iw = cw[i1] - cw[i0]
    dt = t[i1] - t[i0]
    best = None
    for delay in np.arange(0, 0.051, 0.005):
        for tau in np.arange(0, 0.081, 0.005):
            u = lag(diff, t, delay, tau)
            cu = np.r_[0, np.cumsum((u[1:] + u[:-1]) / 2 * np.diff(t))]
            X = np.c_[cu[i1] - cu[i0], -Iw, dt]
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            e = ((y - X @ c) ** 2).mean()
            if best is None or e < best[0]:
                best = (e, delay, tau, c)
    e, delay, tau, (A, D, b) = best
    return dict(A=A, D=D, tau_ms=tau * 1000, delay_ms=delay * 1000, r2=1 - e / y.var())


def halves(t, t0, t1):
    mid = (t0 + t1) / 2
    return [(t >= t0) & (t < t1), (t >= t0) & (t < mid), (t >= mid) & (t < t1)]


def main(paths):
    for p in map(pathlib.Path, paths):
        f = pd.read_csv(p)
        print(f"{p.name}: battery {f.vbat.max():.2f} -> {f.vbat.min():.2f} V, {1 / np.median(np.diff(f.t)):.0f} Hz")
        for name, (t0, t1) in parts(p).items():
            ms = halves(f.t.values, t0, t1)
            if name == "thrust":
                r = [fit_thrust(f, m) for m in ms]
                print(f"  thrust ({t1 - t0:.1f} s): ex {r[0]['ex']:.2f} (halves {r[1]['ex']:.2f} / {r[2]['ex']:.2f}; sim now {NOW['ex']}), "
                      f"lag {r[0]['tau_ms']:.0f} ms + delay {r[0]['delay_ms']:.0f} ms (halves {r[1]['tau_ms']:.0f}+{r[1]['delay_ms']:.0f} / "
                      f"{r[2]['tau_ms']:.0f}+{r[2]['delay_ms']:.0f}; sim now {NOW['tau']}), accel scale K {r[0]['K']:.3f}, "
                      f"hover duty x V {r[0]['hover_dxv']:.2f}, R2 {r[0]['r2']:.2f}")
            elif "--rot" in sys.argv and name in RATE:  # biased low in closed loop, see the top; kept for a look
                r = [fit_rot(f, m, name) for m in ms]
                print(f"  {name:5s} ({t1 - t0:.1f} s): A {r[0]['A']:.0f} (halves {r[1]['A']:.0f} / {r[2]['A']:.0f}; sim now {NOW[name]}), "
                      f"damping {r[0]['D']:.1f}/s, lag {r[0]['tau_ms']:.0f} ms + delay {r[0]['delay_ms']:.0f} ms "
                      f"(halves {r[1]['tau_ms']:.0f}+{r[1]['delay_ms']:.0f} / {r[2]['tau_ms']:.0f}+{r[2]['delay_ms']:.0f}; sim now {NOW['rot_tau']}), "
                      f"R2 {r[0]['r2']:.2f}")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
