"""Does the 3D simulator behave like the real drone? Fly the logged sticks through the simulated firmware PID and compare.

For every flight in logs/blackbox/ but the test flights: how much it tilts and rotates (sd of roll, pitch, p, q, r), and how the tilt
follows the stick (gain and delay of roll/pitch vs the stick's tilt target). Same numbers from the black box.

    .venv/bin/python -m sim.check_flights          # compare
    .venv/bin/python -m sim.check_flights --fit    # search the restoring-push and turbulence strengths that match best
"""
import pathlib
import sys
import warnings

import numpy as np

from pid import firmware_pid as P
from sim import drone as S
from sim import flightlog as fl
from sim.fit_test_flight import parts

warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)  # flights without stick moves: no gain

def load(path):
    seg = max(fl.segments(fl.load(path)), key=len)
    return seg[seg.t > seg.t.iloc[0] + 3].reset_index(drop=True)


def follow(t, angle_deg, stick):
    """Gain and delay with which the tilt follows the stick's tilt target (best lag 0-0.5 s)."""
    ref = np.degrees(S.stick_tilt_ref(stick))
    if np.std(ref) < 0.5:
        return np.nan, np.nan
    dt = np.median(np.diff(t))
    best = (-1, 0, 0)
    for lag in range(0, int(0.5 / dt) + 1):
        a, r = angle_deg[lag:], ref[: len(ref) - lag]
        c = np.corrcoef(a, r)[0, 1]
        if c > best[0]:
            best = (c, lag * dt, np.polyfit(r, a, 1)[0])
    return best[2], best[1]


def stats(t, roll, pitch, p, q, r, sx, sy, alt_err=None, thrust=None, sz=None):
    gx, lx = follow(t, roll, sx)
    gy, ly = follow(t, pitch, -sy)  # STICK_PITCH_SIGN = -1: forward stick = nose down
    d = dict(roll_sd=np.std(roll), pitch_sd=np.std(pitch), p_sd=np.std(p), q_sd=np.std(q), r_sd=np.std(r),
             gain=np.nanmean([gx, gy]), delay=np.nanmean([lx, ly]))
    if alt_err is not None:  # height hold, only while up/down is not pressed
        still = np.abs(sz) < 0.2
        d["alt_cm"] = 100 * np.sqrt(np.mean(np.square(alt_err[still])))
        d["thr_sd"] = np.std(thrust[still])  # thrust push, in the network's units (1 = +15% of hover)
    return d


def thrust_push(duty, vbat):
    return (duty / S.hover_duty(vbat) - 1) / 0.15


def fly(seg, n=8, rot_noise=None, seed=1, k_flap=None):
    t = seg.t.to_numpy() - seg.t.iloc[0]
    loops = int(t[-1] * S.LOOP_HZ)
    idx = np.searchsorted(t, np.arange(loops) / S.LOOP_HZ, side="right") - 1
    s = S.Sim3D(n, seed, randomize=False)
    s.hold.on = "hold" in seg and bool(seg.hold.any())  # firmware before 0.10.0 had none
    if rot_noise is not None:
        s.rot_noise_scale = rot_noise
    if k_flap is not None:
        s.k_flap[:] = k_flap
    s.z[:] = s.z_est[:] = seg.alt.iloc[0]
    s.stick_left[:] = s.xy_left[:] = 1e9
    c = P.FirmwarePID3D(n)
    cols = {k: seg[k].to_numpy()[idx] for k in ("stick_x", "stick_y", "stick_z", "stick_r", "vbat")}
    out, hgt = [], []

    def pilot(i):
        s.stick[:], s.stick_x[:], s.stick_y[:] = cols["stick_z"][i], cols["stick_x"][i], cols["stick_y"][i]
        s.stick_r[:] = np.sign(cols["stick_r"][i]) * (abs(cols["stick_r"][i]) >= 0.2)
        s.vz_cmd = np.where(np.abs(s.stick) >= 0.2, 0.4 * s.stick, 0.0)
        s.v_oc[:] = cols["vbat"][i] + 0.08

    pilot(0)
    s.vz[:] = seg.vz.iloc[0] if "vz" in seg else 0.0  # the estimators start from this state at the first step (hfresh)
    c.reset(np.ones(n, bool), s)
    c.height.alt_ref[:] = seg.alt_ref.iloc[0]  # the real one may still be climbing to its hop height (the slow creep)
    for i in range(loops):
        pilot(i)
        s.step4(c(s))
        if i % 13 == 0:  # ~25 Hz like the black box
            out.append(np.degrees(np.stack([s.roll_m, s.pitch_m, s.p_m, s.q_m, s.r_m], 1)))  # what the black box logs
            hgt.append(np.stack([s.z_est - c.height.alt_ref, thrust_push(c.duty.mean(1), s.v_oc - 0.08)], 1))
    out, hgt = np.array(out), np.array(hgt)  # T x n x 5, T x n x 2
    ts = np.arange(len(out)) * 13 / S.LOOP_HZ
    sx, sy = np.interp(ts, t, seg.stick_x), np.interp(ts, t, seg.stick_y)
    sz = np.interp(ts, t, seg.stick_z)
    res = [stats(ts, *out[:, j].T, sx, sy, hgt[:, j, 0], hgt[:, j, 1], sz) for j in range(n)]
    return {k: np.nanmean([r[k] for r in res]) for k in res[0]}


def main(fit=False):
    # test flights (the app's Steps test) fly steps that are not in the sticks: sim/check_test_flight.py compares those
    flights = [f for f in fl.flight_files() if not parts(pathlib.Path(f))]
    def real_stats(f):
        d = load(f)
        return stats(d.t.to_numpy(), *[d[k].to_numpy() for k in ("roll", "pitch", "p", "q", "r", "stick_x", "stick_y")],
                     (d.alt - d.alt_ref).to_numpy(), thrust_push(d.duty, d.vbat).to_numpy(), d.stick_z.to_numpy())

    real = {f: real_stats(f) for f in flights}
    keys = list(next(iter(real.values())))
    mean = lambda d: {k: np.nanmean([v[k] for v in d.values()]) for k in keys}
    fmt = lambda d: "  ".join(f"{k} {d[k]:6.2f}" for k in keys)
    if not fit:
        sim = {f: fly(load(f)) for f in flights}
        for f in flights:
            print(f"{pathlib.Path(f).parent.name}/{pathlib.Path(f).stem}\n  real :", fmt(real[f]), "\n  sim  :", fmt(sim[f]))
        print("mean\n  real :", fmt(mean(real)), "\n  sim  :", fmt(mean(sim)))
        return
    print("real drone :", fmt(mean(real)))
    for k in (S.K_FLAP,):
        for sc in (1.0, 3.0, 6.0, 10.0, 15.0):
            print(f"sim flap {k:5.0f} turb x{sc}:", fmt(mean({f: fly(load(f), rot_noise=sc) for f in flights})))


if __name__ == "__main__":
    main("--fit" in sys.argv)
