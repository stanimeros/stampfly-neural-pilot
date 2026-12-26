"""Flies the drone's own trick code (firmware/src/trick_core.hpp, compiled here) with the tuned rate PIDs. Run before flashing a change to it.

    .venv/bin/python -m sim.check_tricks

A small 3D simulator of its own: sim/drone.py's physics only hold for small tilts. Same constants and spreads, plus what matters
here: the accelerometer's errors and place, the gyro's scale and its limit, the height sensor's delay, loop pauses. The accelerometer's
error with thrust is from the first real roll (v11 flight 21), which hit the ceiling.
Battery volts are with the motors running, as everywhere in sim/: a fresh battery shows about 3.9-4.0.
"""
import ctypes
import pathlib
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pid.firmware_pid import PID
from sim.height import DT, G, hover_duty

SRC = pathlib.Path(__file__).resolve().parent.parent / "firmware" / "src"
SUB, KINDS, STAGES = 3, ("roll", "koiogran"), ("climb", "turn", "catch", "ready", "lost")
GLUE = """#include "trick_core.hpp"
using trick::Core;
extern "C" {
void *make(int n) { return new Core[n]; }
void start(void *h, int n, int kind, const float *x) { for (int i = 0; i < n; i++, x += 7) ((Core *)h)[i].start((trick::Kind)kind, x[0], x[1], x[2], x[3], x[4], x[5], x[6]); }
// x: rates, sideways g, motors' mean duty, hover duty, height reading (below 0: none)
void step(void *h, int n, float dt, const float *x, float *o) {
    for (int i = 0; i < n; i++, x += 7, o += 12) {
        Core &c = ((Core *)h)[i];
        if (x[6] > 0) c.measure(x[6]);
        c.step(dt, x, x[3], x[4], x[5]);
        const float q[12] = {c.ref[0], c.ref[1], c.ref[2], c.thrust, (float)c.stage, c.z, c.climbing(), c.heading(), (float)(c.weak || c.wrong), (float)c.sees(), (float)c.hit, c.blind_s};
        for (int k = 0; k < 12; k++) o[k] = q[k];
    }
}
}"""


class Core:
    lib = None

    def __init__(self, n):
        if Core.lib is None:
            d = pathlib.Path(tempfile.mkdtemp())
            (d / "glue.cpp").write_text(GLUE)
            subprocess.run(["c++", "-std=c++11", "-O2", "-Wall", "-shared", "-fPIC", f"-I{SRC}", str(d / "glue.cpp"), "-o", str(d / "t.so")], check=True)
            Core.lib = ctypes.CDLL(str(d / "t.so"))
            Core.lib.make.restype = ctypes.c_void_p
        self.n, self.h = n, ctypes.c_void_p(Core.lib.make(n))

    def _p(self, *cols):
        self.x = np.stack([np.broadcast_to(c, self.n) for c in cols], 1).astype(np.float32).copy()
        return self.x.ctypes.data_as(ctypes.c_void_p)

    def start(self, kind, *cols):
        Core.lib.start(self.h, self.n, KINDS.index(kind), self._p(*cols))

    def step(self, dt, *cols):
        o = np.zeros((self.n, 12), np.float32)
        Core.lib.step(self.h, self.n, ctypes.c_float(dt), self._p(*cols), o.ctypes.data_as(ctypes.c_void_p))
        return o.astype(float).T


def rot(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                     -sp, cp * sr, cp * cr], -1).reshape(-1, 3, 3)


def spin(R, w, h):
    a = np.linalg.norm(w, axis=1) * h + 1e-12
    k, K = w * h / a[:, None], np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    return R @ (np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K))


def fly(kind, n=1000, volts=(3.8, 4.0), z0=1.0, speed=0.0, seed=1, spread=True, after=3.0, hover_off=0.0, tof=True, coast=1.0):
    """Hovers 5 s (so the PID learns its thrust), does the trick, holds again. speed: m/s forward before it.
    To break it on purpose: hover_off, error of the learned hover thrust (share); tof False, no height sensor from the start of the trick;
    coast, how many times slower the propellers slow down than speed up (the real roll, v11 flight 29, lost less height than expected)."""
    r = np.random.default_rng(seed)
    U = lambda a, b, m, *k: r.uniform(a, b, (n, *k)) if spread else np.full((n, *k), float(m))
    d_rp = U(0, 8, 3)
    A, D = np.stack([280 * U(.7, 1.3, 1), 280 * U(.7, 1.3, 1), 129 * U(.7, 1.4, 1)], 1), np.stack([d_rp, d_rp, U(.5, 6, 2)], 1)
    flap, bias, k_mot = 50 * U(.5, 2, 1), np.stack([U(-3, 3, 0), U(-3, 3, 0), U(-1, 1, 0)], 1), U(.94, 1.06, 1, 4)
    tau, u_h, ex, r_bat, drag = U(.035, .07, .05), U(.94, 1.06, 1), U(.8, 1.3, 1), U(.1, .35, .2), U(.1, .8, .4)
    # the sensors: accelerometer bias left after the hover average (g), its place off the centre (m), gyro scale
    a_bias, a_place, g_scale = np.stack([U(-.03, .03, 0), U(-.03, .03, 0), U(-.02, .02, 0)], 1), U(-.01, .01, 0, 3), 1 + U(-.005, .005, 0, 3)
    a_blind = U(0, .8, .55)  # share of extra thrust it does not feel: 0.27 g more read as 0.12-0.13 in the first real roll (v11 flight 21)
    v_oc, delay, phase = r.uniform(*volts, n), 2 + (r.integers(0, 2, n) if spread else np.zeros(n, int)), r.integers(0, 51, n)
    rate = [PID(n, .65, .7, .01, .125), PID(n, .95, .7, .025, .125), PID(n, 3., .8, .01, .125)]
    ang, alt, zdot = [PID(n, 5., 4., .04, .125) for _ in range(2)], PID(n, .38, 10, .5, .125), PID(n, .08, .95, .08, .125)
    R, w, wm, x, v, noise = np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    x[:, 2], Re, felt = -z0, R.copy(), np.tile([0., 0., -G], (n, 1))
    volt = v_oc.copy()
    u, duty = (hover_duty(volt) * volt)[:, None] * np.ones((n, 4)), hover_duty(volt)[:, None] * np.ones((n, 4))
    d, buf, own = duty.copy(), np.repeat(duty[None], 6, 0), np.zeros(n)
    core, out, busy, psi, sees = Core(n), None, np.zeros(n, bool), np.zeros(n), np.ones(n, bool)
    past, tof_at, tof_was, hits = np.full((60, n), z0, float), r.integers(0, 14, n), np.full(n, -1.0), np.zeros(n)
    hover_err, late = hover_off + U(-.02, .02, 0), r.integers(24, 40, n)  # left in the learned hover thrust; loops the height sensor is late
    floor, lost, weak, lo, hi, peak, g_most = (np.zeros(n) for _ in range(7))
    miss = np.zeros(n)  # m really higher than believed at the end of the turn
    lo[:], pre, tr, took = 9, int(5 / DT), [], np.full(n, np.nan)
    for k in range(pre + int((2.0 + after) / DT)):
        t, hov, z, vz = (k - pre) * DT, hover_duty(volt), -x[:, 2], -v[:, 2]
        frozen = [(c, c.i.copy(), c.d.copy(), c.e.copy()) for c in (alt, zdot)]
        thr = np.clip(hov + zdot.update(alt.update(z0 - z, DT) - vz, DT), .85 * hov, 1.15 * hov)
        for c, i_, d_, e_ in frozen:
            c.i, c.d, c.e = np.where(busy, i_, c.i), np.where(busy, d_, c.d), np.where(busy, e_, c.e)
        if t < 0:
            own += (thr - hov - own) * DT  # trick.cpp: average over 1 s
        roll, pitch, yaw = np.arctan2(Re[:, 2, 1], Re[:, 2, 2]), -np.arcsin(np.clip(Re[:, 2, 0], -1, 1)), np.arctan2(Re[:, 1, 0], Re[:, 0, 0])
        c, s = np.cos(psi), np.sin(psi)
        fwd, right = v[:, 0] * c + v[:, 1] * s, v[:, 1] * c - v[:, 0] * s
        want = speed if t > -2.5 else 0.0
        ref = np.stack([ang[0].update(np.clip(-.2 * right, -.1, .1) - roll, DT), ang[1].update(-np.clip(.2 * (want - fwd), -.2, .2) - pitch, DT),
                        np.clip(2 * ((psi - yaw + np.pi) % (2 * np.pi) - np.pi), -1.05, 1.05)], 1)
        if k == pre:
            fit = (np.abs(z - z0) < .15) & (np.abs(own) < .13 * hov)  # the others cannot even hover: they would not be up here
            core.start(kind, roll, pitch, yaw, z, vz, fwd, right)
            busy[:] = True
        if t >= 0:
            # height sensor: a reading every ~45 ms when the trick lets it, slanted when tilted; the sensor keeps an old one until it is read
            read = tof & busy & sees & ((k + tof_at) % 15 == 0)
            fresh = past[late, np.arange(n)] + r.normal(0, .01 if spread else 0, n)
            h_tof = np.where(read, np.where(tof_was > 0, tof_was, fresh), -1.0)
            tof_was = np.where(read, -1.0, np.where(busy & ~sees & (tof_was < 0), fresh, tof_was))
            out = core.step(DT, *wm.T, np.hypot(felt[:, 0], felt[:, 1]) / G, np.clip(d, 0, .95).mean(1), (hov + own) * (1 + hover_err), h_tof)
            sees, hits = out[9] > 0, np.maximum(hits, busy & (out[10] > 0))
            ref, thr = np.where(busy[:, None], out[:3].T, ref), np.where(busy, out[3], thr)
            stage = out[4].astype(int)
            lost, weak = np.maximum(lost, busy & (stage == 4)), np.maximum(weak, busy & (out[8] > 0))
            since = np.where(busy & (stage == 2), since + DT, 0) if k > pre else np.zeros(n)
            done = busy & ((stage == 3) | (since > 1.5) | ((stage == 2) & (out[11] > .3)))
            psi, took = np.where(done, out[7], psi), np.where(done, t, took)
            for q in ang:
                q.reset(done)
            busy &= ~done
        cmd = [p.update(ref[:, i] - wm[:, i], DT) * .25 / 3.7 for i, p in enumerate(rate)]
        target = np.stack([thr - cmd[0] + cmd[1] + cmd[2], thr + cmd[0] + cmd[1] - cmd[2], thr - cmd[0] - cmd[1] - cmd[2], thr + cmd[0] - cmd[1] + cmd[2]], 1)
        duty = duty * .003 / (.003 + DT) + target * DT / (.003 + DT)
        j = (k + phase) % 51
        pause = (~busy | sees) & ((j < 2) | ((j >= 17) & (j < 19)) | ((j >= 34) & (j < 37)))  # no height sensor reads in the turn
        d = np.where(pause[:, None], d, np.clip(duty, 0, .95)) * (lost == 0)[:, None]
        buf = np.roll(buf, 1, 0)
        buf[0] = d
        now, volt = buf[delay + 1, np.arange(n)], v_oc - r_bat * np.maximum(d.mean(1) - .6, 0) * 4
        for _ in range(SUB):
            h = DT / SUB
            du = now * volt[:, None] - u
            u += du * h / (tau[:, None] * np.where(du < 0, coast, 1))
            f = k_mot * np.maximum(u / (hover_duty(volt) * volt * u_h)[:, None], 0) ** ex[:, None] / 4
            F, (fr, fl, rr, rl) = f.sum(1), f.T
            noise += (r.normal(0, 1, (n, 3)) * [48, 48, 20] - noise) * h / .05
            flow, vb = np.clip(F, 0, 1.5), (np.swapaxes(R, 1, 2) @ v[:, :, None])[:, :, 0]
            m = np.stack([fl + rl - fr - rr, fr + fl - rr - rl, fr + rl - fl - rr], 1) * 4 * A * (hover_duty(volt) / ex)[:, None] - D * w + (bias + noise) * flow[:, None]
            m[:, 0] += -flap * flow * vb[:, 1] - .8 * w[:, 1] * w[:, 2]
            m[:, 1] += flap * flow * vb[:, 0] + .8 * w[:, 0] * w[:, 2]
            w = w + m * h
            R = spin(R, w, h)
            push = -G * F[:, None] * R[:, :, 2] - np.stack([.5 * v[:, 0], .5 * v[:, 1], drag * v[:, 2]], 1)
            v = v + (push + [0, 0, G]) * h
            x = x + v * h
        gyro = np.clip(w * g_scale, -np.radians(2000), np.radians(2000)) + r.normal(0, .012, (n, 3))
        wm = wm + (gyro - wm) * DT / (.003 + DT)
        Re = spin(Re, wm, DT)
        felt = (np.swapaxes(R, 1, 2) @ push[:, :, None])[:, :, 0] + np.cross(w, np.cross(w, a_place)) + G * (a_bias + np.stack([0 * F, 0 * F, a_blind * np.maximum(F - 1, 0)], 1) + r.normal(0, .1 if spread else 0, (n, 3)))
        past = np.roll(past, 1, 0)
        past[0] = -x[:, 2] / np.maximum(R[:, 2, 2], .3)
        if t >= 0:
            up = floor == 0
            floor = np.maximum(floor, -x[:, 2] < .05)
            lo, hi, peak = np.where(up, np.minimum(lo, -x[:, 2]), lo), np.where(up, np.maximum(hi, -x[:, 2]), hi), np.maximum(peak, np.abs(w).max(1))
            g_most = np.maximum(g_most, np.linalg.norm(felt, axis=1) / G * busy)
        if t >= 0:
            miss = np.where(busy & (stage == 2) & (since < .02), -x[:, 2] - out[5], miss)
        if t >= -.6 and k % 3 == 0:
            tr.append(np.concatenate([x, R.reshape(n, 9), d, floor[:, None], np.full((n, 1), t), -v[:, 2:3]], 1))
    nose = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    off = np.abs((nose - (180 if kind == "koiogran" else 0) + 180) % 360 - 180)
    ok = (floor == 0) & (lost == 0) & (weak == 0) & (hits == 0) & np.isfinite(took) & (R[:, 2, 2] > .94) & (np.abs(v[:, 2]) < .6) & (off < 20)
    return dict(ok=ok, floor=floor > 0, lost=lost > 0, weak=weak > 0, hits=hits > 0, lo=lo, hi=hi, off=off, peak=np.degrees(peak), took=took, miss=miss, g=g_most, fit=fit, tr=np.array(tr))


def report(name, q):
    q = {k: v[q["fit"]] for k, v in q.items() if k != "tr"}
    p = lambda a: "/".join(f"{b:.2f}" for b in np.nanpercentile(a, [5, 50, 95]))
    print(f"{name}: worked {100 * q['ok'].mean():.1f}% | floor {100 * q['floor'].mean():.1f}%, lost {100 * q['lost'].mean():.1f}%, called off {100 * q['weak'].mean():.1f}%, false hits {100 * q['hits'].mean():.1f}% | highest {p(q['hi'])} m (of all {q['hi'].max():.2f}), "
          f"lowest {p(q['lo'])} m | nose off {p(q['off'])} deg | {np.median(q['peak']):.0f} deg/s, felt {p(q['g'])} g | {p(q['took'])} s", flush=True)


def job(a):
    kind, volts, z0, speed = a
    return f"{kind}, {volts[0]}-{volts[1]} V, from {z0} m, {speed} m/s", fly(kind, volts=volts, z0=z0, speed=speed)


if __name__ == "__main__":
    print("5% / typical / 95% of the drones")
    with ProcessPoolExecutor() as pool:
        for name, q in pool.map(job, [(k, v, *s) for k in KINDS for v in ((3.6, 3.8), (3.8, 4.0)) for s in ((1.0, 0.0), (1.0, 0.8), (1.2, 0.0))]):
            report(name, q)
