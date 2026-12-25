"""The firmware's height and climb speed estimate (fw 0.11.2+, sensor.cpp + alt_kalman.cpp), vectorised over N drones.

What the PID flies on is not the drone's height but this estimate of it, and its lag is most of the delay between a
thrust change and the PID's answer. Ported line for line, quirks included:
  - bottom ToF: a new reading every ~15 loops (the loop reads it when ready and 14+ loops after the last one, ~20 Hz in
    flight on the black box), taken TOF_LATE loops before (the sensor ranges over 33 ms), held in between, in mm
  - Altitude = Filter(T 0.005) of the held reading, every loop
  - Az = Filter(T 0.1) of Filter(T 0.1) of the accelerometer's push above 1 g, in g (raw_az_d_filter, az_filter)
  - Alt_kalman.update(Altitude, Az, dt) every loop: height, climb speed, accel bias; q1 0.1^2, q2 1, R 0.004^2,
    beta -0.01. It gets Az in g and integrates it as m/s^2 (stock): the accelerometer counts ~10x too little, so the
    climb speed mostly comes from the held, late ToF.
  - a loop that is paused (the ToF read freezes it, drone.py PAUSE_*) does not run: the next one gets the longer dt
Over furniture the ToF reading goes through the firmware's edge check first (`surface`, firmware_surface.py).
Sim3D uses it when its `fw_alt` is set (one of these, sized like the sim).
"""
import numpy as np

TOF_EVERY = 15  # loops between bottom ToF readings (~22 Hz at 330 Hz)
TOF_LATE = 22   # loops (~67 ms): the reading is the height this long ago. Fit 2026-12-23 on v11 flights 2-3: the logged
                # height and climb speed come 120-125 and 240-275 ms after the accelerometer, the sim 115-130 and 235-250
TOF_NOISE = 0.003  # m
RING = 100  # loops of past height kept: room for TOF_LATE plus a per-drone extra (Sim3D lag_range)
Q1, Q2, R, BETA = 0.1 * 0.1, 1.0 * 1.0, 0.004 * 0.004, -0.01


class Lowpass:
    """firmware pid.cpp Filter: state = state * T / (T + h) + u * h / (T + h)."""

    def __init__(self, n, T):
        self.T, self.x = T, np.zeros(n)

    def update(self, u, h, m):
        x = self.x * self.T / (self.T + h) + u * h / (self.T + h)
        self.x = np.where(m, x, self.x)
        return self.x


class FirmwareAlt:
    def __init__(self, n, rng, tof_every=TOF_EVERY, tof_late=TOF_LATE, noise=TOF_NOISE, surface=None):
        self.n, self.rng, self.every, self.late, self.noise = n, rng, tof_every, tof_late, noise
        self.ring = np.zeros((RING, n))
        self.late = np.full(n, tof_late)  # per drone; Sim3D adds its lag_range on top
        self.pos = 0
        self.count = rng.integers(0, tof_every, n)
        self.tof, self.raw, self.surface = np.zeros(n), np.zeros(n), surface  # raw: the last reading (firmware Range)
        self.dt_acc = np.zeros(n)
        self.alt_f, self.azd_f, self.az_f = Lowpass(n, 0.005), Lowpass(n, 0.1), Lowpass(n, 0.1)
        self.alt, self.vel, self.bias = np.zeros(n), np.zeros(n), np.zeros(n)
        self.P = np.zeros((n, 3, 3))  # [velocity, altitude, bias] in the firmware's p11..p33 order

    def reset(self, m, z, vz=0.0, settle_loops=660, dt=1 / 330):
        """Start drones m at height z (climbing at vz), as if they had been hovering there for a while."""
        z = np.broadcast_to(z, (self.n,))[m]  # z, vz: one value or one per drone (all n)
        vz = np.broadcast_to(vz, (self.n,))[m]
        self.ring[:, m] = z
        self.tof[m] = self.raw[m] = z
        if self.surface is not None:
            self.surface.reset(m, self.raw, np.where(m, np.bincount(np.flatnonzero(m), vz, self.n), 0.0), air=np.where(z > 0.2, 99, 0))
        self.alt_f.x[m], self.azd_f.x[m], self.az_f.x[m] = z, 0, 0
        self.dt_acc[m] = 0
        self.P[m] = self._settled_P(settle_loops, dt)  # Alt_kalman::reset (P = 100 I), then the first seconds of a flight
        self.alt[m], self.vel[m], self.bias[m] = z, vz, 0

    _P_cache = {}

    @classmethod
    def _settled_P(cls, loops, dt):
        """P after `loops` updates from Alt_kalman::reset: the same for every drone, so worked out once."""
        if (loops, dt) not in cls._P_cache:
            one = cls(1, np.random.default_rng(0))
            one.P[:] = np.eye(3) * 100.0
            on = np.ones(1, bool)
            for _ in range(loops):
                one._kalman(one.tof, np.zeros(1), np.full(1, dt), on)
            cls._P_cache[(loops, dt)] = one.P[0].copy()
        return cls._P_cache[(loops, dt)]

    def step(self, z_true, acc_g, dt, active=None, lost=None):
        """One loop: the true distance to what is below (m) and the accelerometer's push (g, 1 hovering). active: drones whose
        loop runs; lost: nothing in range (firmware: a 0 reading, the last one stays)."""
        active = np.ones(self.n, bool) if active is None else active
        self.pos = (self.pos + 1) % len(self.ring)
        self.ring[self.pos] = z_true
        self.dt_acc += dt
        h = self.dt_acc
        run = active
        self.count -= run
        if self.surface is not None:
            self.surface.push((acc_g - 1.0) * 9.81, dt)
        fresh = run & (self.count <= 0)
        if fresh.any():
            seen = self.ring[(self.pos - self.late) % len(self.ring), np.arange(self.n)]
            read = np.round((seen + self.rng.normal(0, self.noise, self.n)) * 1000) / 1000  # mm
            got = fresh & ~lost if lost is not None else fresh
            if self.surface is not None:
                self.surface.read(got, read)
                got = got & ~self.surface.bad
            self.raw = np.where(got, read, self.raw)
            if self.surface is not None:
                read = read + self.surface.off
            self.tof = np.where(got, read, self.tof)
            self.count = np.where(fresh, self.every, self.count)
        altitude = self.alt_f.update(self.tof, h, run)
        az = self.az_f.update(self.azd_f.update(acc_g - 1.0, h, run), h, run)
        self._kalman(altitude, az, h, run)
        self.dt_acc = np.where(run, 0.0, self.dt_acc)
        return self.alt.copy(), self.vel.copy()

    def _kalman(self, z_sens, accel, step, m):
        """alt_kalman.cpp Alt_kalman::update, for drones m."""
        P = self.P
        p11, p12, p13 = P[:, 0, 0], P[:, 0, 1], P[:, 0, 2]
        p21, p22, p23 = P[:, 1, 0], P[:, 1, 1], P[:, 1, 2]
        p31, p32, p33 = P[:, 2, 0], P[:, 2, 1], P[:, 2, 2]
        velocity_ = self.vel + (accel - self.bias) * step
        altitude_ = self.alt + self.vel * step
        bias_ = self.bias * (1 + step * BETA)
        f = 1 + BETA * step
        p11_ = p11 - step * (p31 + p13) + step * step * p33 + step * step * Q1
        p12_ = step * (p11 - p32) - step * step * p31 + p12
        p13_ = f * (p13 - step * p33)
        p21_ = step * (p11 - p23) - step * step * p13 + p21
        p22_ = step * step * p11 + step * (p21 + p12) + p22
        p23_ = f * (p23 + step * p13)
        p31_ = f * (p31 - step * p33)
        p32_ = f * (p32 + step * p31)
        p33_ = f * f * p33 + step * step * Q2
        s = p22_ + R
        k1, k2, k3 = p12_ / s, p22_ / s, p32_ / s
        e = z_sens - altitude_
        vel, alt, bias = velocity_ + k1 * e, altitude_ + k2 * e, bias_ + k3 * e
        newP = np.stack([np.stack([p11_ - k1 * p21_, p12_ - k1 * p22_, p13_ - k1 * p23_], -1),
                         np.stack([p21_ * (1 - k2), p22_ * (1 - k2), p23_ * (1 - k2)], -1),
                         np.stack([-k3 * p21_ + p31_, -k3 * p22_ + p32_, -k3 * p23_ + p33_], -1)], 1)
        self.vel, self.alt, self.bias = np.where(m, vel, self.vel), np.where(m, alt, self.alt), np.where(m, bias, self.bias)
        self.P = np.where(m[:, None, None], newP, P)
