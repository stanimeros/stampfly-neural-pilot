"""The app's test flights (app/lib/core/test_flights.dart) in the simulator, by the PID and by a network. Before flying a
changed one.

    .venv/bin/python -m sim.check_app_tests nn/out/condor-1/condor-1.zip
"""
import sys

import numpy as np

from nn import rl_pilot as R
from pid import firmware_pid as P
from sim import drone as S

# bedTest in the app: (kind, amount, at most s)
PLAN = [("rest", 0, 8), ("climb", 0.9, 4), ("rest", 0, 3), ("go", 1.6, 8), ("rest", 0, 5), ("home", 0, 10), ("rest", 0, 4)]
# stepsTest in the app: (kind, amount, s in all, phase s)
STEPS = [("rest", 0, 3), ("thrust", .10, 7.2, .3), ("rest", 0, 1), ("roll", .16, 4.8, .3), ("rest", 0, 1), ("pitch", .16, 4.8, .3), ("rest", 0, 1),
         ("turn", .5, 6, .5), ("rest", 0, 1), ("roll_swing", .24, 4.8, .6), ("rest", 0, 1), ("pitch_swing", .24, 4.8, .6), ("rest", 0, 2)]
GO_SPEED, SETTLE = 0.4, 5.0  # mission.cpp; s from the take-off to the first part
BED, EDGE = 0.57, (0.8, 1.2)  # m: its height, where it begins


class Room(S.Sim3D):
    """One bed ahead instead of furniture at random."""

    def _surfaces(self, dt):
        self.x += self.u * dt
        self.y += self.v * dt
        over = self.x > self.edge
        self.surf_t[:] = np.where(over != (self.surf > 0), 0.0, 9.0)
        super()._surfaces(dt)


def fly(who, w=None, n=256, seed=5, plan=PLAN):
    S.SURF_H = (BED, BED + 1e-4)
    s = Room(n, seed, randomize=True)
    s.delay_range, s.lag_range, s.surfaces = R.DELAY, R.HEIGHT_LAG, True
    rng, m = np.random.default_rng(seed), np.ones(n, bool)
    s.x, s.y, s.edge = np.zeros(n), np.zeros(n), rng.uniform(*EDGE, n) if plan is PLAN else np.full(n, 99.0)
    s.reset(m)
    R.e2e_start(s, m, rng)
    s.v_oc[:] = rng.uniform(3.95, 4.15, n)
    s.take_alt[:], s.land_at[:] = 0.6, 1e9
    c = R.Pilot(n)
    c.reset(m, s)
    if who == "PID":
        pid = P.FirmwareFlight(n)
        pid.reset(m, s)
        pid.start(s.take_alt)
    part, t0 = np.full(n, -1), np.full(n, SETTLE)
    home, goal, way = np.zeros(n), np.zeros(n), np.zeros(n)
    crashed, farthest, low = np.zeros(n, bool), np.zeros(n), np.full(n, 9.0)
    log = {k: [] for k in ("z", "part", "x", "y", "up")}
    tilt, off, pin, net = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)  # net: the safety net would have stopped it
    for k in range(int(60 * S.LOOP_HZ)):
        t = k / S.LOOP_HZ
        s.stick_left[:] = s.xy_left[:] = 9.0
        s.stick[:] = s.stick_x[:] = s.stick_y[:] = s.stick_r[:] = 0
        s.pilot()
        spot = s.hold.travel + s.hold.err[:, 0]
        for j, (kind, amount, most, *_) in enumerate(plan):
            on = part == j
            done = on & (t - t0 >= most)
            if kind == "climb":
                done |= on & (s.z_est >= amount)
            if kind in ("go", "home"):
                done |= on & ((goal - spot) * way <= 0)
            t0[done] = t + 0.1  # telemetry, then the next command
            part[done] = -(j + 2)
            s.hold.go[done] = 0
        start = (part < 0) & (t >= t0)
        nxt = -part - 1
        for j, (kind, amount, *_) in enumerate(plan):
            b = start & (nxt == j)
            part[b], t0[b] = j, t
            if kind == "go":
                home[b], goal[b], way[b] = spot[b], spot[b] + amount, 1
            if kind == "home":
                goal[b], way[b] = home[b], np.sign(home - spot)[b]
            if kind in ("go", "home"):
                s.hold.go[b] = (GO_SPEED * way)[b]
        s.land_at[start & (nxt == len(plan))] = 0
        part[start & (nxt == len(plan))] = 99
        up = np.isin(part, [j for j, p in enumerate(plan) if p[0] == "climb"])
        step, s.hold.test[:] = np.zeros(n), 0
        for j, (kind, amount, _, *phase) in enumerate(plan):
            if phase:
                shape = np.array([1, -1, -1, 1] if "swing" in kind else [1, 0, -1, 0])
                v = np.where(part == j, amount * shape[((t - t0) / phase[0]).astype(int) % 4], 0)
                if kind == "thrust":
                    step = step + v
                elif kind == "turn":
                    s.stick_r += v
                else:
                    s.hold.test[:, int("pitch" in kind)] += 0.2 * np.pi * v
        s.stick[:], s.vz_cmd[:] = up, 0.4 * up
        R.e2e_sticks(s, 0.10 if who == "PID" else R.CUT_M)
        x = c.obs(s)
        if who == "PID":
            duty = pid(s, s.phase == R.FLYING, s.phase >= R.LANDING)
            duty = duty + (step * S.hover_duty(s.vmeas))[:, None]  # after its 3 ms filter: no matter here
        else:
            a = np.clip(R.nn_forward(w, x), -1, 1)
            c.a_prev = a
            duty = c.to_duty(a, s) + (step * S.hover_duty(s.vmeas))[:, None]
            duty = c.filt(duty)
            pin = np.where((np.abs(a[:, 1:]) >= 0.99).any(1), pin + R.DT, 0)
        flies = ~crashed & (s.phase == R.FLYING)
        high = ~c.following & (np.abs(c.z_hold - s.z_est) > 0.3)
        tilt = np.where(flies, np.maximum(tilt, np.degrees(np.maximum(np.abs(s.roll_m), np.abs(s.pitch_m)))), tilt)
        net |= flies & (high | (pin > 0.5) | (tilt > 25) | (s.z_est > 1.5)) & (who != "PID")
        crashed |= s.step4(np.where((s.phase == R.LANDED)[:, None], 0.0, duty))
        if k % 10 == 0:
            for key, v in (("z", s.z), ("part", part), ("x", s.x), ("y", s.y), ("up", ~crashed)):
                log[key].append(v.copy())
    z, pt, xx, yy, up = (np.array(log[k]) for k in ("z", "part", "x", "y", "up"))
    ok = ~crashed
    print(f"{who}: {crashed.sum()} of {n} crashed, {(ok & (s.phase == R.LANDED)).sum()} landed; the safety net would have stopped {net.sum()}; most tilt: median {np.median(tilt):.0f}, 95% {np.percentile(tilt, 95):.0f} deg")
    q = lambda v: "median %.2f, 5-95%% %.2f to %.2f m" % tuple(np.nanpercentile(v, [50, 5, 95]))
    if plan is STEPS:
        zz, far = np.where(up & (pt >= 0) & (pt < 99), z, np.nan), np.where(up, np.hypot(xx, yy), np.nan)
        print("   height, lowest: " + q(np.nanmin(zz, 0)) + " | highest: " + q(np.nanmax(zz, 0)) + "\n   away from the start at most: " + q(np.nanmax(far, 0)))
        return
    over = np.where((pt == 4) & up, xx - s.edge, np.nan)
    print("   past the edge while hovering over the bed: " + q(np.nanmedian(over, 0)) + f"; not over it: {(np.nanmedian(over, 0) < 0.1).sum()}")
    print("   lands from home (forward): " + q(np.where(ok, s.x, np.nan)) + "; still over the bed: %d" % (ok & (s.surf > 0)).sum())
    print("   sideways at most: " + q(np.where(ok, np.abs(yy).max(0), np.nan)))
    for j in (0, 2, 3, 4, 5, 6):
        h = np.where((pt == j) & up, z, np.nan)
        print(f"   height, {PLAN[j][0]:5s}: " + q(np.nanmin(h, 0)) + " (lowest) | " + q(np.nanmax(h, 0)) + " (highest)")


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    net = R.mlp_weights(sys.argv[1])
    for name, plan in (("Steps test", STEPS), ("Bed test", PLAN)):
        print(name)
        fly("PID", plan=plan)
        fly("network", net, plan=plan)
