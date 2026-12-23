"""Full StampFly simulator (roll, pitch, yaw, height), vectorised over N drones: the virtual world the pilots fly in
(pid/: the firmware's PID, nn/: the network). With it, the parts of the firmware around the pilot that run whoever flies:
the app's stick and turn button meaning (stick_tilt_ref, YAW_*), and position hold (PosHold).

Physics, per control loop (~330 Hz, the drone's real rate), split into substeps:
  motors     duty_i -> effective voltage, first-order lag tau + one loop of delay; per-motor strength k_i
  thrust     f_i = k_i * (u_i / u_hover(V)) ** ex / 4   (hover: sum f_i = 1, in units of the weight)
  height     a_z = g * (sum f_i * cos(roll) cos(pitch) - 1) - drag * vz + air + hits    (as height.py)
  rotation   p' = A_roll * d/ex * (f_FL + f_RL - f_FR - f_RR) - D * p + bias + noise + hits
             q' = A_pitch * d/ex * (f_FR + f_FL - f_RR - f_RL) - D * q + bias + ...
             r' = A_yaw * d/ex * (f_FR + f_RL - f_FL - f_RR) - D_r * r + ...       (d = hover duty)
             A in rad/s^2 per unit of mixer duty difference: fitted on the black box fast tilt bursts
             (v4 flights 5 and 6: roll 415/576, pitch 350/352, yaw 129, motor lag ~30 ms).
  attitude   Euler ZYX kinematics from the body rates.
Sensors: gyro (noise, 3 ms filter like the firmware), attitude estimate (true + small noise), height/climb speed
(as height.py), battery under load.
"""
import numpy as np

from sim import height
from sim.firmware_alt import TOF_LATE
from sim.height import G, hover_duty

LOOP_HZ = 1 / height.DT
SUB = 3                         # physics substeps per loop
# rad/s^2 per unit mixer duty difference. Bursts v4/5, v4/6 gave roll 415/576, pitch 350/352 (was 500 / 350); the v11
# test flights' steps, replayed with the firmware's own estimators (check_test_flight.py), fit 0.8 x: 400 / 280. Pitch 350
# fits the thrust steps better, but only because pitch then wobbles in hover (sd 1.7 deg, real 0.4-0.7): not real
A_ROLL, A_PITCH = 400.0, 280.0
A_YAW = 129.0                   # burst v4/6 (turn 70 deg/s, R2 0.74)
# restoring tilt push per m/s of sideways speed (rad/s^2 per m/s), body drag (1/s). K_FLAP was 140 (fitted on v4/6 with
# the true tilt as the PID's input); with the firmware's attitude filter in the loop the v11 test steps fit 35-50
K_FLAP, H_DRAG = 50.0, 0.5
GYRO_NOISE = np.radians(0.7)  # rad/s, small: the real gyro is smooth (sample-to-sample corr 0.97 at 168 Hz in the bursts);
                               # the real 8-11 deg/s jitter is real wobble -> ROT_NOISE
# rad/s^2 turbulence on p, q, r. Was 120 / 120 / 30, fitted on v4/6-7 (real p/q/r jitter 12/20/12 deg/s); fw 0.11.11 flies
# much steadier (v11 thrust steps: roll / pitch sd 0.3-0.5 deg), which 0.4 x that fits
ROT_NOISE = np.array([48.0, 48.0, 12.0])
STICK_TILT_SCALE, STICK_EXPO = 0.32, 0.5
STICK_PITCH_SIGN = -1.0  # rc.hpp
YAW_TURN_RATE, YAW_HOLD_KP, YAW_HOLD_MAX = np.radians(90), 2.0, np.radians(60)
MAX_TILT_REF = np.radians(30)
TILT_CRASH = np.radians(60)     # mission.cpp kills the motors past this
# Delay between a command and the motors, in loops, beyond the one loop above: DELAY_LOOPS 2 (6 ms; ESC and motor
# driver), fitted on the v11 test flights' thrust steps (1 or 3 loops: 6x / 4x the error of 2). delay_range adds more
# per drone, for the pilot network: on the real drone (fw 0.7.1, flights 8-9) h4 rocked at ~5 Hz,
# +-10 deg within 0.7 s, which this sim reproduces with 12-18 ms extra (its output is applied a loop late, plus ESC,
# IMU and attitude filter delays the PID never showed). Training draws each drone's delay and motor lag at random.
DELAY_LOOPS = 2
MAX_DELAY_LOOPS = 12
# The real loop stops while it reads the height sensor: 8 ms every 50 ms, 12.6 ms every third time (front sensor too;
# black box loop_max_us, v6 flight 6). Meanwhile the motors hold and nothing new is measured, for the PID as well. With
# these pauses h4 wobbles 53 / 220 deg/s at 1 / 2 loops of extra delay (real: 153-188); without them it took 3-4 loops.
PAUSE_EVERY, PAUSE_LOOPS = 17, (2, 2, 3)
HELD = ("p_m", "q_m", "r_m", "roll_m", "pitch_m", "yaw_m", "vmeas", "z_est", "vz_est_n", "acc_m")
# Floor (end-to-end training: take off and land; off unless self.floor is set). The drone rests on its legs with the
# bottom ToF reading Z_REST (black box at rest: 12-25 mm). Ground effect as gym-pybullet-drones / Cheeseman-Bennett:
# thrust / (1 - (R / 4z)^2), small for StampFly's ~4 cm props. Touching down faster than HARD_LANDING or tilted more
# than TIP_TILT is a crash (it bounces or falls over).
Z_REST, R_PROP = 0.025, 0.02
HARD_LANDING, TIP_TILT = 2.0, np.radians(30)  # the real landing cuts the motors at 0.1 m and drops at ~1.2 m/s, fine
# Near the floor the real ToF lags: on takeoff it sat at 30-43 mm while the drone was already climbing (v4-v5 PID
# takeoffs: the sim with the logged thrust leaves the floor 0.14-0.23 s before the ToF shows it). Each drone gets a
# blind height (BLIND) below which its height reading stays at the resting value.
BLIND = (0.03, 0.07)
# Late height: on the real drone the height reading follows the accelerometer by ~0.3-0.4 s (v5 flights 14-15, where h5
# swung 0.6 -> 1.17 m at full/zero thrust; this sim does the same with 0.2 s). lag_range = (lo, hi) seconds, drawn per
# drone, set by whoever runs the sim (default none). The climb speed comes later than the height, by VZ_LATE more: v10
# flights 4-5 (p13 after the up/down button) had it ~0.06 s later than this sim's height speed, i.e. 0.15-0.25 s late in
# all (the firmware's Kalman filter builds it from the late ToF). With 0.04 s, as until p13, the sim's p13 went 11 cm past
# the release and settled; with 0.15-0.20 s it goes 15-17 cm past and swings 16-28 cm, as the real one (21, 25-33).
MAX_LAG_S = 0.5
VZ_LATE = (0.08, 0.15)  # s, on top of the height's lag, whenever lag_range is set
# Steps and furniture (self.surfaces = True): the bottom ToF measures to whatever is below, so over a step the height
# reading jumps although the drone has not moved, until the firmware notices and takes it out (up to SURF_LEFT of it wrong).
# As firmware 0.11.2: a sharp edge over SURF_SMALL at the next reading (SURF_FAST), a sloping one (couch cushion: the rest
# of them) by the slower check (SURF_SLOW), a smaller one never: the drone follows it.
# The furniture can be hit (until p16 the drone fell through it): also for a moment after leaving it, half the time, still
# being next to its edge. v10 flights 6 and 7 fell back onto the couch they had just left.
SURF_H, SURF_LEFT, SURF_EVERY, SURF_SMALL = (0.08, 0.6), 0.1, 4.0, 0.15
SURF_SHARP, SURF_FAST, SURF_SLOW = 0.7, (0.02, 0.08), (0.1, 0.5)
SURF_BESIDE = (0.2, 0.8)  # s beside the edge
SURF_SLIDE = 0.5  # m/s: over a sloping edge (the slow check's case) the reading slides, under the 150 mm-per-reading jump
                  # the edge check catches at once (sensor.cpp EDGE_MM); what the firmware's own height filter is fed
# Floor sensor (PMW3901, firmware flow.cpp): a speed over the floor every FLOW_EVERY loops, FLOW_LATE loops old, scale and
# noise per drone; blind now and then (v9 flight 2: 10% of the time), below 8 cm and above 2 m.
FLOW_EVERY, FLOW_LATE, FLOW_SCALE, FLOW_NOISE = 6, (2, 12), (0.85, 1.15), 0.05
FLOW_SEES, FLOW_BLIND = 9.0, (0.3, 2.0)  # s: mean time between blind spots, how long one lasts
AIR_XY, AIR_XY_TAU = 0.08, 1.5           # m/s^2, s: wandering sideways push, fitted on v10 flight 2 (hold: 0.17 x 0.11 m in 18 s, sim 0.16 x 0.12)
ACC_NOISE = 0.3  # g per physics step, ~0.05 g after the 30 ms filter (propeller vibration)


def stick_tilt_ref(x):
    """App stick (-1..1) -> tilt target (rad), as rc.cpp + flight_control.cpp (angle mode)."""
    s = STICK_TILT_SCALE * ((1 - STICK_EXPO) * x + STICK_EXPO * x ** 3)
    return np.clip(0.5 * np.pi * 0.4 * s, -MAX_TILT_REF, MAX_TILT_REF)


class PosHold:
    """firmware/src/poshold.cpp: with the sticks centred, the tilt that stops the drone and keeps it over its spot.
    Arrays are n x 2: forward, right. roll_ref / pitch_ref: the tilt target, from the sticks or from this."""
    P, SPEED, V, I, I_MAX, TILT, REACH, SET, BLIND_S, MIN_M = 1.0, 0.3, 1.8, 0.5, 0.35, 0.105, 0.5, 0.1, 0.3, 0.12

    def __init__(self, n):
        self.on = True
        self.err, self.vel, self.int, self.true_err, self.acc = (np.zeros((n, 2)) for _ in range(5))
        self.set, self.view, self.blind_t = np.zeros(n, bool), np.zeros(n, bool), np.full(n, 9.0)

    def reset(self, m):
        for a in (self.err, self.vel, self.int, self.true_err, self.acc):
            a[m] = 0
        self.set[m] = self.view[m] = False
        self.blind_t[m] = 9.0

    def update(self, s, dt):
        turn = s.r_m * dt
        for a in (self.err, self.vel, self.int, self.true_err):
            f = a[:, 0].copy()
            a[:, 0] += turn * a[:, 1]
            a[:, 1] -= turn * f
        self.vel += 0.8 * G * dt * np.stack([-np.sin(s.pitch_m), np.sin(s.roll_m)], 1)
        got = s.flow_new & s.flow_good
        self.vel += np.where(got[:, None], 0.2 * (s.flow - self.vel), 0.0)
        self.blind_t = np.where(got, 0.0, self.blind_t + dt)
        self.view = self.blind_t < self.BLIND_S
        self.vel -= np.where(self.view[:, None], 0.0, self.vel * 2 * dt)
        low = s.below < self.MIN_M
        pushed = (s.stick_x != 0) | (s.stick_y != 0)
        self.set &= ~(pushed | ~self.view | low)
        self.set |= self.view & ~pushed & ~low & (np.hypot(*self.vel.T) < self.SET)
        real = np.stack([s.u, s.v], 1)
        k = self.set[:, None]
        self.err = np.where(k, np.clip(self.err - self.vel * dt, -self.REACH, self.REACH), 0.0)
        self.true_err = np.where(k, self.true_err - real * dt, 0.0)  # for the reward and the critic, not on the drone
        e = np.clip(self.P * self.err, -self.SPEED, self.SPEED) - self.vel
        works = (self.view & ~pushed & ~low)[:, None]
        self.int = np.where(works, np.clip(self.int + self.I * e * dt, -self.I_MAX, self.I_MAX), self.int)
        self.acc = np.where(low[:, None] | (not self.on), 0.0, np.where(works, self.V * e + self.int, self.int))

    def refs(self, s):
        """Tilt targets (roll, pitch), rad."""
        pushed = (s.stick_x != 0) | (s.stick_y != 0)
        t = np.clip(self.acc / G, -self.TILT, self.TILT)
        return (np.where(pushed, stick_tilt_ref(s.stick_x), t[:, 1]),
                np.where(pushed, stick_tilt_ref(STICK_PITCH_SIGN * s.stick_y), -t[:, 0]))


class Sim3D(height.Sim):
    """Adds roll/pitch/yaw and four motors to height.Sim (whose height, battery, air, hits and sensors it reuses)."""

    def __init__(self, n, seed=0, randomize=True, hits=None, firmware=True):
        """firmware: the PID / pilot sees the firmware's own height and attitude estimates (firmware_alt.py,
        firmware_ahrs.py; fitted on the v11 test flights) instead of the older delay-and-noise sensor models."""
        self.fw_alt = self.fw_ahrs = None
        super().__init__(n, seed, randomize, hits)
        if firmware:
            from sim.firmware_ahrs import FirmwareAhrs
            from sim.firmware_alt import FirmwareAlt
            self.fw_alt, self.fw_ahrs = FirmwareAlt(n, self.rng), FirmwareAhrs(n, self.rng)
            self.fw_alt.late[:] = np.minimum(TOF_LATE + self.lag, 99).astype(int)  # the first reset ran before it existed
            self.lag[:] = self.lag_v[:] = 0
            self.hfresh[:] = True  # both start from the drones' state at the first step

    def reset(self, m):
        if not hasattr(self, "roll"):
            n = self.n
            for k in ("roll pitch yaw p q r p_m q_m r_m roll_m pitch_m yaw_m A_r A_p A_y D_rp D_y "
                      "bias_p bias_q bias_r stick_x stick_y stick_r xy_left rot_tau u v k_flap off_r off_p").split():
                setattr(self, k, np.zeros(n))
            self.k_mot = np.ones((n, 4))
            self.u4 = np.zeros((n, 4))
            self.duty_prev = np.zeros((n, 4))
            self.rot_noise = np.zeros((n, 3))
            self.delay = np.zeros(n, int)
            self.on_ground = np.zeros(n, bool)
            self.blind = np.zeros(n)
            self.dbuf = np.zeros((n, MAX_DELAY_LOOPS + 1, 4))
            self.lag, self.lag_v = np.zeros(n, int), np.zeros(n, int)
            self.hbuf = np.zeros((int(MAX_LAG_S * LOOP_HZ) + 2, n, 2))  # ring of (height, climb speed) estimates
            self.hpos, self.hfresh = 0, np.ones(n, bool)
            self.acc, self.acc_bias = np.ones(n), np.zeros(n)
            self.acc_m = np.ones(n)  # the accelerometer as the loop last read it
            self.tick, self.duty_held = np.zeros(n, int), np.zeros((n, 4))
            # surface height below, time to the next edge, error of the height reading: wanted, now, slow copy
            self.surf, self.surf_t, self.surf_fix = np.zeros(n), np.zeros(n), np.zeros(n)
            self.surf_goal, self.surf_rest, self.surf_err, self.surf_slow = (np.zeros(n) for _ in range(4))
            self.surf_edge, self.surf_small, self.surf_sharp = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
            self.surf_seen = np.zeros(n)
            self.surf_hit, self.beside_t = np.zeros(n), np.zeros(n)  # height of what it can hit, time left beside it
            self.hold = PosHold(n)
            self.slope = np.zeros((n, 2))  # roll, pitch of what it stands on (rad)
            self.flow, self.air_xy = np.zeros((n, 2)), np.zeros((n, 2))
            self.flow_new, self.flow_good = np.zeros(n, bool), np.zeros(n, bool)
            self.flow_late, self.flow_k, self.sees_t = np.zeros(n, int), np.ones(n), np.zeros(n)
            self.uvbuf, self.loops = np.zeros((FLOW_LATE[1] + 1, n, 2)), 0
        super().reset(m)
        k = m.sum()
        for a in ("roll pitch yaw p q r p_m q_m r_m roll_m pitch_m yaw_m stick_x stick_y stick_r u v off_r off_p".split()):
            getattr(self, a)[m] = 0
        self.yaw[m] = self.yaw_m[m] = self.rng.uniform(-np.pi, np.pi, k)
        self.A_r[m] = A_ROLL * self._u(0.7, 1.3, m, 1)
        self.A_p[m] = A_PITCH * self._u(0.7, 1.3, m, 1)
        self.A_y[m] = A_YAW * self._u(0.7, 1.4, m, 1)
        self.D_rp[m] = self._u(0.0, 8.0, m, 3.0)
        # 0.6-3 x: the v11 swings (fw 0.11.12, flight 7) fit ~2x on roll while steps and manual flights fit 1x; no single
        # value matches all, so the pilot trains on the whole range
        self.k_flap[m] = K_FLAP * self._u(0.6, 3.0, m, 1)
        self.D_y[m] = self._u(0.5, 6.0, m, 2.0)
        # off-centre weight / bent arms: small constant tilt push; motor-to-motor strength (FR+RL vs FL+RR seen)
        self.bias_p[m] = self._u(-3, 3, m, 0)
        self.bias_q[m] = self._u(-3, 3, m, 0)
        self.bias_r[m] = self._u(-1, 1, m, 0)
        self.k_mot[m] = self.rng.uniform(0.94, 1.06, (k, 4)) if self.randomize else 1.0
        # motor spin-up lag (all motors). Was 25 ms (fitted ~20 ms + delay on old bursts); the v11 thrust steps fit 50 ms
        # with 2 loops of delay (25 ms: 11x the error)
        self.rot_tau[m] = self._u(0.035, 0.07, m, 0.05)
        # the fitted DELAY_LOOPS, plus delay_range = (lo, hi) loops more per drone, set by whoever runs the sim (default none)
        self.blind[m] = self.rng.uniform(*BLIND, k) if self.randomize else np.mean(BLIND)
        lo, hi = getattr(self, "delay_range", (0, 0))
        self.delay[m] = DELAY_LOOPS + self.rng.integers(lo, hi + 1, k)
        lo, hi = getattr(self, "lag_range", (0.0, 0.0))
        lag = self.rng.uniform(lo, hi, k) * LOOP_HZ if hi > 0 else np.zeros(k)
        self.lag[m] = np.round(lag)
        self.lag_v[m] = np.round(lag + (self.rng.uniform(*VZ_LATE, k) * LOOP_HZ if hi > 0 else 0))
        if getattr(self, "fw_alt", None) is not None:  # the firmware's estimate: lag_range is ToF delay on top of the fitted
            self.fw_alt.late[m] = np.minimum(TOF_LATE + self.lag[m], 99).astype(int)
            self.lag[m] = self.lag_v[m] = 0  # (the older lag model's output is replaced anyway)
        self.hfresh[m] = True
        for a in (self.surf, self.surf_fix, self.surf_goal, self.surf_rest, self.surf_err, self.surf_slow, self.surf_hit, self.beside_t,
                  self.surf_seen):
            a[m] = 0
        self.surf_edge[m] = self.surf_sharp[m] = False
        self.surf_t[m] = self.rng.exponential(SURF_EVERY, k)
        self.acc[m] = self.acc_m[m] = 1.0
        self.tick[m] = self.rng.integers(0, PAUSE_EVERY * len(PAUSE_LOOPS), k)
        self.acc_bias[m] = self._u(-0.05, 0.05, m, 0.0)
        d0 = hover_duty(self.v_oc[m])
        self.dbuf[m] = d0[:, None, None]
        self.u4[m] = (d0 * self.v_oc[m])[:, None]
        self.duty_prev[m] = d0[:, None]
        self.duty_held[m] = d0[:, None]
        self.rot_noise[m] = 0
        self.hold.reset(m)
        self.flow[m] = self.uvbuf[:, m] = 0
        self.flow_new[m] = self.flow_good[m] = False
        self.flow_late[m] = self.rng.integers(*FLOW_LATE, k) if self.randomize else 6
        self.flow_k[m] = self._u(*FLOW_SCALE, m, 1.0)
        self.sees_t[m] = self.rng.exponential(FLOW_SEES, k) if self.randomize else 1e9
        self.air_xy[m] = self.rng.normal(0, AIR_XY, (k, 2))
        self.xy_left[m] = self.rng.uniform(0.5, 2.0, k)
        # measured values before the first step
        if not hasattr(self, "vz_est_n"):
            self.vz_est_n, self.vmeas = np.zeros(self.n), np.zeros(self.n)
        self.vz_est_n[m] = self.vz_est[m]
        self.vmeas[m] = self.v_oc[m]
        self.p_m[m] = self.q_m[m] = self.r_m[m] = 0
        self.roll_m[m] = self.pitch_m[m] = 0
        self.yaw_m[m] = self.yaw[m]

    def pilot(self):
        """Up/down as height.Sim, plus roll/pitch sticks and the turn button: held for a while, then released."""
        super().pilot()
        self.xy_left -= 1 / LOOP_HZ
        new = self.xy_left <= 0
        if new.any():
            k = new.sum()
            r = self.rng.random(k)
            mag = lambda: self.rng.choice([-1, 1], k) * self.rng.uniform(0.2, 1.0, k)
            self.stick_x[new] = np.where(r < 0.3, mag(), 0.0)
            self.stick_y[new] = np.where((r > 0.2) & (r < 0.55), mag(), 0.0)
            self.stick_r[new] = np.where(r > 0.85, self.rng.choice([-1.0, 1.0], k), 0.0)
            still = (self.stick_x[new] == 0) & (self.stick_y[new] == 0)  # let it hold its place for a while
            self.xy_left[new] = np.where(still, self.rng.uniform(0.5, 5.0, k), self.rng.uniform(0.3, 2.0, k))

    def step4(self, duty4):
        """One control loop with the four commanded motor duties (n x 4, order FR, FL, RR, RL)."""
        h = 1 / LOOP_HZ / SUB
        self.tick = (self.tick + 1) % (PAUSE_EVERY * len(PAUSE_LOOPS))
        paused = getattr(self, "pauses", True) & (self.tick % PAUSE_EVERY < np.array(PAUSE_LOOPS)[self.tick // PAUSE_EVERY])
        duty4 = np.where(paused[:, None], self.duty_held, duty4)
        self.duty_held = duty4.copy()
        before = {a: getattr(self, a).copy() for a in HELD} if paused.any() else {}
        if self.hfresh.any():  # new episode: the past is the start (after e2e_start moved it to the floor)
            g = self.hfresh
            self.hbuf[:, g, 0], self.hbuf[:, g, 1] = self.z_est[g], self.vz_est[g]
            if getattr(self, "fw_alt", None) is not None:
                self.fw_alt.reset(g, self.z, self.vz)
            if getattr(self, "fw_ahrs", None) is not None:
                self.fw_ahrs.reset(g, self.roll, self.pitch, self.yaw)
            self.hfresh[:] = False
        self.z_est = self.hbuf[self.hpos, :, 0].copy()  # the undelayed estimate, which the sensor model holds between readings
        v = self.vbat(duty4.mean(1))
        # one loop of delay, plus self.delay extra loops per drone
        self.dbuf = np.roll(self.dbuf, 1, axis=1)
        self.dbuf[:, 0] = self.duty_prev
        tgt = self.dbuf[np.arange(self.n), self.delay] * v[:, None]
        self.duty_prev = duty4.copy()
        crashed = np.zeros(self.n, bool)
        for _ in range(SUB):
            self.u4 += (tgt - self.u4) * h / self.rot_tau[:, None]
            u_h = (hover_duty(v) * v * self.u_h)[:, None]
            f = self.k_mot * np.maximum(self.u4 / u_h, 0) ** self.ex[:, None] / 4
            fr, fl, rr, rl = f.T
            d = hover_duty(v)
            scale = d / self.ex
            self.rot_noise += (self.rng.normal(0, 1, (self.n, 3)) * ROT_NOISE * getattr(self, 'rot_noise_scale', 1.0)
                               - self.rot_noise) * h / 0.05
            # turbulence and the off-centre push come from the props' airflow: gone with the motors off (landing cut)
            flow = np.clip(f.sum(1), 0, 1.5) if getattr(self, "floor", False) else np.ones(self.n)
            rn = self.rot_noise * flow[:, None]
            bp, bq, br = self.bias_p * flow, self.bias_q * flow, self.bias_r * flow
            pd = self.A_r * scale * (fl + rl - fr - rr) * 4 - self.D_rp * self.p + bp + rn[:, 0]
            qd = self.A_p * scale * (fr + fl - rr - rl) * 4 - self.D_rp * self.q + bq + rn[:, 1]
            rd = self.A_y * scale * (fr + rl - fl - rr) * 4 - self.D_y * self.r + br + rn[:, 2]
            # moving sideways: the props' airflow pushes the drone back toward level (rotor drag / blade flapping)
            self.air_xy += (-self.air_xy * h + AIR_XY * np.sqrt(2 * AIR_XY_TAU * h) * self.rng.normal(0, 1, (self.n, 2))) / AIR_XY_TAU
            u, v_ = self.u, self.v  # forward (nose down), rightward (right side down); turning swaps one into the other
            self.u = u + (-G * np.sin(self.pitch) - H_DRAG * u + self.r * v_ + self.air_xy[:, 0]) * h
            self.v = v_ + (G * np.sin(self.roll) - H_DRAG * v_ - self.r * u + self.air_xy[:, 1]) * h
            pd = pd - self.k_flap * flow * self.v
            qd = qd + self.k_flap * flow * self.u
            if self.hits:
                kick = (self.hit_left > 0)[:, None] * self.hit_acc[:, None] * np.array([6.0, 6.0, 1.0])
                pd, qd, rd = pd + kick[:, 0], qd + kick[:, 1], rd + kick[:, 2]
            self.p += pd * h
            self.q += qd * h
            self.r += rd * h
            if getattr(self, "floor", False) and self.on_ground.any():
                g = self.on_ground  # on its legs: no rotation, as tilted as what it stands on, not sliding
                self.p[g] = self.q[g] = self.r[g] = 0
                self.roll[g] += 0.1 * (self.slope[g, 0] - self.roll[g])
                self.pitch[g] += 0.1 * (self.slope[g, 1] - self.pitch[g])
                self.u[g] = self.v[g] = 0
            # Euler ZYX kinematics
            cr, sr, cp, tp = np.cos(self.roll), np.sin(self.roll), np.cos(self.pitch), np.tan(self.pitch)
            self.roll += (self.p + (self.q * sr + self.r * cr) * tp) * h
            self.pitch += (self.q * cr - self.r * sr) * h
            self.yaw += (self.q * sr + self.r * cr) / np.maximum(cp, 0.2) * h
            # height: reuse height.Sim's physics with the summed thrust (its own motor lag set to follow instantly)
            thrust = f.sum(1)
            self.ue = thrust ** (1 / self.ex) * hover_duty(v) * v * self.u_h  # so height.Sim sees this thrust
            crashed |= self._z_step(h, v)
            # vertical accelerometer (g): the push the drone feels, 30 ms filter; on the floor it reads 1
            feel = np.where(self.on_ground, 1.0, thrust) + self.acc_bias
            self.acc += (feel + self.rng.normal(0, ACC_NOISE, self.n) * self.noise_k - self.acc) * h / 0.03
        # sensors
        k = self.noise_k
        a = 1 / LOOP_HZ / 0.003
        self.p_m += (self.p + self.rng.normal(0, GYRO_NOISE, self.n) * k - self.p_m) * min(a, 1)
        self.q_m += (self.q + self.rng.normal(0, GYRO_NOISE, self.n) * k - self.q_m) * min(a, 1)
        self.r_m += (self.r + self.rng.normal(0, GYRO_NOISE, self.n) * k - self.r_m) * min(a, 1)
        # off_r/off_p: level calibration error (set by the training curriculum; 0 by default)
        self.roll_m = self.roll + self.off_r + self.rng.normal(0, np.radians(0.2), self.n) * k
        self.pitch_m = self.pitch + self.off_p + self.rng.normal(0, np.radians(0.2), self.n) * k
        self.yaw_m = self.yaw
        if getattr(self, "fw_ahrs", None) is not None:  # the firmware's own attitude estimate (firmware_ahrs.py)
            # specific force the accelerometer feels (g): in the air drag and air pushes sideways, the motors along the
            # body; on the floor gravity
            gnd = getattr(self, "floor", False) & self.on_ground
            f_fwd = np.where(gnd, np.sin(self.pitch), (-H_DRAG * self.u + self.air_xy[:, 0]) / G)
            f_right = np.where(gnd, -np.sin(self.roll), (-H_DRAG * self.v + self.air_xy[:, 1]) / G)
            f_up = np.where(gnd, np.cos(self.roll) * np.cos(self.pitch), thrust)
            r_est, p_est, y_est = self.fw_ahrs.step(self.p_m, self.q_m, self.r_m, f_fwd, f_right, f_up, 1 / LOOP_HZ, ~paused)
            self.roll_m, self.pitch_m, self.yaw_m = r_est + self.off_r, p_est + self.off_p, y_est
        self.vmeas = v + self.rng.normal(0, 0.01, self.n)
        self.hpos = (self.hpos + 1) % len(self.hbuf)
        self.hbuf[self.hpos, :, 0], self.hbuf[self.hpos, :, 1] = self.z_est, self.vz_est_n
        i = np.arange(self.n)
        self.z_est = self.hbuf[(self.hpos - self.lag) % len(self.hbuf), i, 0]
        self.vz_est_n = self.hbuf[(self.hpos - self.lag_v) % len(self.hbuf), i, 1]
        if getattr(self, "surfaces", False):
            self._surfaces(1 / LOOP_HZ)
        if getattr(self, "fw_alt", None) is not None:  # the firmware's own estimate (firmware_alt.py) instead of the lags
            # over furniture: the reading the firmware's edge check passes on (sensor.cpp: Range + Surface_offset_mm,
            # _surfaces' surf_seen). Not surf_err: that models the older estimate's error, not the sensor's.
            seen = self.z + (self.surf_seen if getattr(self, "surfaces", False) else 0.0)
            self.z_est, self.vz_est_n = self.fw_alt.step(seen, self.acc, 1 / LOOP_HZ, ~paused)
        self.acc_m = self.acc.copy()
        for a, x in before.items():
            getattr(self, a)[paused] = x[paused]
        self._flow_sensor(1 / LOOP_HZ)
        self.hold.update(self, 1 / LOOP_HZ)
        crashed |= np.arccos(np.clip(np.cos(self.roll) * np.cos(self.pitch), -1, 1)) > TILT_CRASH
        return crashed

    def _flow_sensor(self, dt):
        self.uvbuf[self.loops % len(self.uvbuf)] = np.stack([self.u, self.v], 1)
        self.flow_new[:] = self.loops % FLOW_EVERY == 0
        if self.flow_new[0]:
            old = self.uvbuf[(self.loops - self.flow_late) % len(self.uvbuf), np.arange(self.n)]
            self.flow = old * self.flow_k[:, None] + self.rng.normal(0, FLOW_NOISE, (self.n, 2))
            h = self.z - self.surf
            self.flow_good = (h > 0.08) & (h < 2.0) & (self.sees_t > 0)
        self.sees_t -= dt
        over = self.sees_t < -2.0
        if self.randomize:  # blind from 0 down to -how long; drawn by starting that far in
            start = (self.sees_t <= 0) & (self.sees_t > -dt)
            self.sees_t = np.where(start, -2.0 + self.rng.uniform(*FLOW_BLIND, self.n) - dt, self.sees_t)
            self.sees_t = np.where(over, self.rng.exponential(FLOW_SEES, self.n), self.sees_t)
        self.loops += 1

    @property
    def below(self):
        """The bottom ToF's own distance (firmware: Clearance), without what is left of wrong steps in the height."""
        return self.z_est - self.surf_err

    def _surfaces(self, dt):
        """Fly over edges: onto something, then off it again. Only in free flight (phase 1 of the end-to-end episodes)."""
        free = getattr(self, "phase", np.ones(self.n, int)) == 1
        self.surf_t -= dt
        self.surf_fix -= dt
        on = free & (self.surf_t <= 0) & (self.surf == 0) & (self.z > 0.4)
        off = (self.surf > 0) & ((self.surf_t <= 0) | ~free)
        edge = self.surf_edge = on | off
        if edge.any():
            k = self.n
            h = np.where(on, np.minimum(self.rng.uniform(*SURF_H, k), self.z - 0.25), self.surf)
            self.surf_goal = np.where(edge, self.surf_rest + np.where(on, -h, h), self.surf_goal)  # the reading jumps
            left = self.rng.uniform(-SURF_LEFT, SURF_LEFT, k) * h
            self.surf_small = np.where(on, h < SURF_SMALL, self.surf_small)
            left = np.where(self.surf_small, -h, left)
            self.surf_rest = np.where(on, left, np.where(off, 0.0, self.surf_rest))                # what stays wrong after
            sharp = self.rng.random(k) < SURF_SHARP
            self.surf_sharp = np.where(edge, sharp, self.surf_sharp)
            self.surf_fix = np.where(edge, np.where(sharp, self.rng.uniform(*SURF_FAST, k), self.rng.uniform(*SURF_SLOW, k)), self.surf_fix)
            self.beside_t = np.where(off & (self.rng.random(k) < 0.5), self.rng.uniform(*SURF_BESIDE, k), np.where(on, 0.0, self.beside_t))
            # only flying onto it: once the pilot took it down there, leaving must not put it back (p18: half of its crashes)
            self.surf_hit = np.where(on, h, self.surf_hit)
            self.surf = np.where(on, h, np.where(off, 0.0, self.surf))
            self.surf_t = np.where(on, self.rng.uniform(0.5, 3.0, k), np.where(off, self.rng.exponential(SURF_EVERY, k), self.surf_t))
        self.beside_t -= dt
        # going down onto it with the button, or landing, is the pilot's doing: no crash
        self.surf_hit = np.where(free & (self.stick >= 0) & ((self.surf > 0) | (self.beside_t > 0)), self.surf_hit, 0.0)
        self.surf_goal = np.where(self.surf_fix <= 0, self.surf_rest, self.surf_goal)
        self.surf_err += (self.surf_goal - self.surf_err) * dt / 0.05
        self.surf_slow += (self.surf_err - self.surf_slow) * dt / 0.1
        # the reading the firmware's height filter gets (fw_alt): a sharp edge is caught on the reading it appears in, so
        # only what stays wrong; a sloping one slides toward the jump until the slow check catches it
        slide = self.surf_seen + np.clip(self.surf_goal - self.surf_seen, -SURF_SLIDE * dt, SURF_SLIDE * dt)
        self.surf_seen = np.where(self.surf_sharp | (self.surf_fix <= 0), self.surf_rest, slide)
        self.z_est = self.z_est + self.surf_err
        self.vz_est_n = self.vz_est_n + np.clip((self.surf_err - self.surf_slow) / 0.1, -1.5, 1.5)

    def _z_step(self, h, v):
        """the height physics for one substep of length h, with the thrust already in self.ue."""
        u_h = hover_duty(v) * v * self.u_h
        floor = getattr(self, "floor", False)
        ge = 1 / (1 - (R_PROP / (4 * np.maximum(self.z, Z_REST))) ** 2) if floor else 1.0
        a = G * (np.maximum(self.ue / u_h, 0) ** self.ex * ge * np.cos(self.roll) * np.cos(self.pitch) - 1) - self.drag * self.vz
        self.air += (-self.air * h + self.air_sd * np.sqrt(2 * self.air_tau * h) * self.rng.normal(0, 1, self.n)) / self.air_tau
        a += self.air + self.rng.normal(0, 0.5, self.n)
        if self.hits:
            self.hit_next -= h
            new = self.hit_next <= 0
            if new.any():
                k = new.sum()
                kick = self.rng.random(k) < 0.6
                self.hit_acc[new] = np.where(kick, self.rng.choice([-1, 1], k) * self.rng.uniform(3, 12, k),
                                             -self.rng.uniform(2, 5, k))
                self.hit_left[new] = np.where(kick, 0.05, 0.15)
                self.hit_next[new] = self.rng.exponential(height.HIT_EVERY, k)
            a += np.where(self.hit_left > 0, self.hit_acc, 0.0) * getattr(self, "hit_k", 1.0)  # hit_k: how hard, 1 = full
            self.hit_left -= h
        self.vz += a * h
        self.z += self.vz * h
        self.t += h
        landed_hard = np.zeros(self.n, bool)
        if floor:
            touch = self.z <= Z_REST
            arriving = touch & ~self.on_ground
            tilt = np.arccos(np.clip(np.cos(self.roll) * np.cos(self.pitch), -1, 1))
            landed_hard = arriving & ((self.vz < -HARD_LANDING) | (tilt > TIP_TILT))
            self.z = np.maximum(self.z, Z_REST)
            self.vz = np.where(touch, np.maximum(self.vz, 0), self.vz)
            self.on_ground = touch & (a <= 0)  # pushed into the floor: resting; thrust above weight lifts off
        kk = self.noise_k
        self.zn += (self.rng.normal(0, 0.01, self.n) * kk - self.zn) * h / 0.05
        self.steps = getattr(self, "steps", 0) + 1
        fresh = self.steps % np.maximum((self.tof_per * LOOP_HZ * SUB / 400).astype(int), 1) == 0
        z_read = np.where(floor & (self.z < self.blind), Z_REST + self.zn * 0.5, self.z + self.zn) if floor else self.z + self.zn
        self.z_est = np.where(fresh, z_read, self.z_est)
        self.vz_est += (self.vz - self.vz_est) * h / self.vz_tau
        self.vz_est_n = self.vz_est + self.rng.normal(0, 0.03, self.n) * kk
        self.v_oc -= 0.0006 * h
        if floor:
            return landed_hard | (self.z > 2.5) | ((self.surf_hit > 0) & (self.z < self.surf_hit + Z_REST))
        return (self.z < 0.03) | (self.z > 2.5)
