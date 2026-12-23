"""Flies the drone's own network code (firmware/src/nn_core.hpp, compiled here) in the simulator. Run before flashing a network.

    .venv/bin/python -m nn.nn_core_check nn/out/NAME.zip      # the network that was exported to the firmware

1. Same numbers: at every step it gets what the Python pilot gets, and must ask for the same motor commands.
2. Whole flights as on the drone: 400 Hz loop that stops for the height sensors, motors starting from standstill, leaving
   the floor seen by the height sensor only. Crashes, landings, and whether the safety net would have stopped it.
"""
import ctypes
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

from sim import drone as S
from sim import height

LOOP = float(sys.argv[2]) if len(sys.argv) > 2 else 330.0
SPIN = 0.0  # motors at the start of the take-off, share of hover: the firmware starts them from standstill
if LOOP != 330:  # the drone: 2.5 ms a loop, 16 loops then a stop of 8, 8 or 12.5 ms. Before rl_pilot reads them
    height.DT, S.LOOP_HZ, S.PAUSE_EVERY, S.PAUSE_LOOPS, S.FLOW_EVERY = 1 / LOOP, LOOP, 19, (3, 3, 5), 7
from nn import rl_pilot as R  # noqa: E402

SRC = pathlib.Path(__file__).resolve().parent.parent / "firmware" / "src"
NAMES = "take_alt stick_z stick_r roll_ref pitch_ref roll pitch yaw p q r z vz below volt push vel0 vel1 err0 err1".split()
GLUE = """#include "nn_core.hpp"
extern "C" {
void *make(int n) { return new nn::Core[n]; }
// v: n x 20 floats as NAMES, f: n x 5 flags (landing, view, set, reset, skip), dt: n, out: n x 4, x: n x inputs, st: n x 2
void step(void *h, int n, const float *v, const unsigned char *f, const float *dt, float *out, float *x, unsigned char *st, const float *used) {
    nn::Core *c = (nn::Core *)h;
    for (int i = 0; i < n; i++, v += 20, f += 5) {
        nn::In s = {dt[i], f[0] != 0, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15],
                    {v[16], v[17]}, {v[18], v[19]}, f[1] != 0, f[2] != 0};
        if (f[3]) c[i].reset(s);
        if (!f[4]) c[i].step(s, used ? used + 4 * i : nullptr);
        memcpy(out + 4 * i, c[i].out, 16);
        memcpy(x + NN_P_IN * i, c[i].x, sizeof(c[i].x));
        st[2 * i] = c[i].phase; st[2 * i + 1] = c[i].following;
    }
}
}"""


class Firmware:
    def __init__(self, n):
        d = pathlib.Path(tempfile.mkdtemp())
        (d / "glue.cpp").write_text(GLUE)
        subprocess.run(["c++", "-std=c++11", "-O2", "-Wall", "-shared", "-fPIC", f"-I{SRC}", str(d / "glue.cpp"), "-o", str(d / "nn.so")], check=True)
        self.lib = ctypes.CDLL(str(d / "nn.so"))
        self.lib.make.restype = ctypes.c_void_p
        self.n, self.h = n, ctypes.c_void_p(self.lib.make(n))
        self.out, self.x, self.st = np.zeros((n, 4), np.float32), np.zeros((n, R.N_OBS), np.float32), np.zeros((n, 2), np.uint8)
        self.dt, self.push = np.zeros(n), np.ones(n)

    def step(self, s, start, skip, landing, stick, push, used=None):
        rr, pp = s.hold.refs(s)
        self.dt += R.DT
        v = np.stack([s.take_alt, stick, s.stick_r, rr, pp, s.roll_m, s.pitch_m, s.yaw_m, s.p_m, s.q_m, s.r_m, s.z_est, s.vz_est_n, s.below,
                      s.vmeas, push, *s.hold.vel.T, *s.hold.err.T], 1).astype(np.float32).copy()
        f = np.stack([landing, s.hold.view, s.hold.set, start, skip], 1).astype(np.uint8).copy()
        p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        dt = self.dt.astype(np.float32)
        u = None if used is None else np.ascontiguousarray(used, np.float32)
        self.lib.step(self.h, self.n, p(v), p(f), p(dt), p(self.out), p(self.x), p(self.st), None if u is None else p(u))
        self.dt[~skip] = 0
        return self.out.astype(float).copy()


def fly(w, n=256, seed=901, d=1.0, hits=False, seconds=22.0, who="firmware"):
    s = S.Sim3D(n, seed, randomize=True, hits=hits)
    s.delay_range, s.lag_range, s.surfaces = R.DELAY, R.HEIGHT_LAG, True
    m = np.ones(n, bool)
    s.reset(m)
    R.apply_issues(s, m, d, np.random.default_rng(seed))
    R.e2e_start(s, m, np.random.default_rng(seed + 1))
    s.pilot()
    c, fw = R.Pilot(n), Firmware(n)
    c.reset(m, s)
    if who == "firmware":  # the spin-up before it takes over
        d0 = SPIN * height.hover_duty(s.v_oc)
        s.u4[:], s.duty_prev[:], s.duty_held[:], s.dbuf[:] = (d0 * s.v_oc)[:, None], d0[:, None], d0[:, None], d0[:, None, None]
        c.duty[:] = d0[:, None]
    crashed, diff, diff_x = np.zeros(n, bool), [], []
    pin, fast, centred, refl = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    trip = {k: np.zeros(n, bool) for k in ("output pinned 0.5 s", "height 0.3 m off", "tilt over 25 deg", "over 1.5 m", "0.6 m/s with sticks centred")}
    for k in range(int(seconds * R.S.LOOP_HZ)):
        s.pilot()
        R.e2e_sticks(s)
        x = c.obs(s)
        up = ~crashed & (s.phase != R.LANDED)
        py = np.clip(R.nn_forward(w, x), -1, 1)
        if who == "same numbers":
            fw.push = s.acc_m  # already filtered: undone below by feeding what the 30 ms filter needs
            raw = s.acc_m if k == 0 else refl + (s.acc_m - refl) * (R.DT + 0.03) / R.DT
            refl = s.acc_m.copy()
            a = fw.step(s, np.full(n, k == 0), np.zeros(n, bool), s.phase >= R.LANDING, s.stick, raw, used=c.a_prev)
            look = up & (s.below > 0.1)  # the floor is sensed differently on purpose
            diff.append(np.abs(a - py)[look]), diff_x.append(np.abs(fw.x - x)[look])
            a = py
        elif who == "firmware":
            # while the loop stands still for a height sensor the network does not run: next time it gets the time that passed
            tick = (s.tick + 1) % (S.PAUSE_EVERY * len(S.PAUSE_LOOPS))
            skip = (tick % S.PAUSE_EVERY < np.array(S.PAUSE_LOOPS)[tick // S.PAUSE_EVERY]) & (k > 0)
            stick = np.where(s.phase == R.FLYING, s.stick, 0.0)
            a = fw.step(s, np.full(n, k == 0), skip, s.phase >= R.LANDING, stick, s.acc_m)
        else:
            a = py
        c.a_prev = a
        duty = c.filt(c.to_duty(a, s))
        crashed |= s.step4(np.where((s.phase == R.LANDED)[:, None], 0.0, duty))
        off = ~c.following & (s.phase == R.FLYING)
        pin = np.where(up & (np.abs(a[:, 1:]) >= 0.99).any(1), pin + R.DT, 0)
        centred = np.where(R.pushed(s), 0, centred + R.DT)
        fast = np.where(up & (centred > 1) & s.hold.view & (s.below > 0.12) & (np.hypot(*s.hold.vel.T) > 0.6), fast + R.DT, 0)
        for key, hit in zip(trip, (pin > 0.5, off & (np.abs(c.z_hold - s.z_est) > 0.3),
                                   np.maximum(np.abs(s.roll_m), np.abs(s.pitch_m)) > np.radians(25), s.z_est > 1.5, fast > 0.4)):
            trip[key] |= up & hit
    ok = (s.phase == R.LANDED) & ~crashed
    return dict(crashed=int(crashed.sum()), landed=int(ok.sum()), trips={k: int(v.sum()) for k, v in trip.items() if v.any()},
                diff=np.concatenate(diff) if diff else None, diff_x=np.concatenate(diff_x) if diff_x else None)


if __name__ == "__main__":
    w = R.mlp_weights(sys.argv[1])
    if LOOP == 330:
        r = fly(w, n=64, hits=True, who="same numbers")
        dx = r["diff_x"]
        print(f"same numbers, {len(dx)} steps: outputs differ {r['diff'].mean():.5f} on average, 99.9%: {np.quantile(r['diff'], .999):.4f}")
        print("   inputs that differ most: " + ", ".join(f"#{i} {np.quantile(dx[:, i], .99):.4f}" for i in np.argsort(-np.quantile(dx, .99, 0))[:6]))
    for name, kw in (("no hits", dict(d=0.0)), ("all problems", dict(d=1.0)), ("all problems + hits", dict(d=1.0, hits=True))):
        for who in ("python", "firmware"):
            r = fly(w, who=who, **kw)
            print(f"{LOOP:.0f} Hz, {name}, {who}: {r['crashed']} crashed, {r['landed']}/256 landed | safety net: {r['trips'] or 'never'}", flush=True)
