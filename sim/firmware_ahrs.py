"""The firmware's attitude estimate (lib/MdgwickAHRS updateIMU, called from sensor.cpp), vectorised over N drones.

The PID holds this estimate, not the true attitude, at the stick's angle. In flight the accelerometer sees no gravity tilt
(black box, v11 flights 2-3: while tilted 6-7 deg the sideways reading follows sin(tilt) with slope ~0), only the
motors' push along the body and vibration (+-0.24 g fore-aft, +-0.06 g sideways, +-0.2 g vertical, white). So every
update pulls the estimate toward "level" by a fixed step (Madgwick normalises it): with beta 0.1 about 0.2 rad/s.
The true tilt then runs ahead of the estimate the PID holds.

As the firmware, line for line:
  updateIMU(gx = Pitch_rate, gy = Roll_rate, gz = -Yaw_rate (deg/s), ax = Accel_y, ay = Accel_x, az = -Accel_z)
  with the real loop step (begin(1 / Interval_time)), beta 0.1 in flight (mission.cpp AHRS_NORMAL_GAIN)
  Roll_angle = getPitch(), Pitch_angle = getRoll(), Yaw_angle = -getYaw() (+180 deg inside getYaw)
Accel_x/Accel_y/Accel_z from the sim's specific force: see BODY_SIGNS (checked by firmware_ahrs_check.py-style test in
check() below: a drone resting tilted must settle on its true roll and pitch).
"""
import numpy as np

BETA = 0.1
VIB = np.array([0.24, 0.06, 0.20])  # g: accelerometer vibration in hover (fore-aft, sideways, vertical), white
# Firmware Accel_x, Accel_y = BODY_SIGNS * (sim forward, sim rightward specific force); Accel_z = -upward (logged az ~ -1)
BODY_SIGNS = None  # set below by _signs()


class Madgwick:
    def __init__(self, n, beta=BETA):
        self.q = np.zeros((n, 4)); self.q[:, 0] = 1.0
        self.beta = beta

    def set_angles(self, m, roll, pitch, yaw):
        """Start drones m at the firmware angles (Roll_angle, Pitch_angle, Yaw_angle, rad)."""
        # Roll_angle = Madgwick pitch, Pitch_angle = Madgwick roll, Yaw_angle = -(Madgwick yaw + pi)
        mr, mp, my = np.broadcast_to(pitch, m.shape)[m], np.broadcast_to(roll, m.shape)[m], -np.broadcast_to(yaw, m.shape)[m] - np.pi
        cr, sr, cp, sp, cy, sy = np.cos(mr / 2), np.sin(mr / 2), np.cos(mp / 2), np.sin(mp / 2), np.cos(my / 2), np.sin(my / 2)
        self.q[m] = np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                              cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], -1)

    def update_imu(self, gx, gy, gz, ax, ay, az, dt, m):
        """MadgwickAHRS.cpp updateIMU (gyro in deg/s), step dt, for drones m."""
        q0, q1, q2, q3 = self.q.T
        gx, gy, gz = gx * 0.0174533, gy * 0.0174533, gz * 0.0174533
        qd1 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz)
        qd2 = 0.5 * (q0 * gx + q2 * gz - q3 * gy)
        qd3 = 0.5 * (q0 * gy - q1 * gz + q3 * gx)
        qd4 = 0.5 * (q0 * gz + q1 * gy - q2 * gx)
        valid = ~((ax == 0) & (ay == 0) & (az == 0))
        rn = 1 / np.sqrt(np.where(valid, ax * ax + ay * ay + az * az, 1.0))
        ax, ay, az = ax * rn, ay * rn, az * rn
        _2q0, _2q1, _2q2, _2q3 = 2 * q0, 2 * q1, 2 * q2, 2 * q3
        _4q0, _4q1, _4q2, _8q1, _8q2 = 4 * q0, 4 * q1, 4 * q2, 8 * q1, 8 * q2
        q0q0, q1q1, q2q2, q3q3 = q0 * q0, q1 * q1, q2 * q2, q3 * q3
        s0 = _4q0 * q2q2 + _2q2 * ax + _4q0 * q1q1 - _2q1 * ay
        s1 = _4q1 * q3q3 - _2q3 * ax + 4 * q0q0 * q1 - _2q0 * ay - _4q1 + _8q1 * q1q1 + _8q1 * q2q2 + _4q1 * az
        s2 = 4 * q0q0 * q2 + _2q0 * ax + _4q2 * q3q3 - _2q3 * ay - _4q2 + _8q2 * q1q1 + _8q2 * q2q2 + _4q2 * az
        s3 = 4 * q1q1 * q3 - _2q1 * ax + 4 * q2q2 * q3 - _2q2 * ay
        sn = np.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
        sn = np.where(sn > 0, 1 / np.where(sn > 0, sn, 1), 0.0)
        b = np.where(valid, self.beta, 0.0)
        qd1, qd2, qd3, qd4 = qd1 - b * s0 * sn, qd2 - b * s1 * sn, qd3 - b * s2 * sn, qd4 - b * s3 * sn
        q = np.stack([q0 + qd1 * dt, q1 + qd2 * dt, q2 + qd3 * dt, q3 + qd4 * dt], -1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        self.q = np.where(m[:, None], q, self.q)

    def angles(self):
        """Madgwick computeAngles: roll, pitch, yaw (rad; yaw without the +180 of getYaw)."""
        q0, q1, q2, q3 = self.q.T
        return (np.arctan2(q0 * q1 + q2 * q3, 0.5 - q1 * q1 - q2 * q2), np.arcsin(np.clip(-2 * (q1 * q3 - q0 * q2), -1, 1)),
                np.arctan2(q1 * q2 + q0 * q3, 0.5 - q2 * q2 - q3 * q3))


class FirmwareAhrs:
    """sensor.cpp's use of Madgwick, in the sim's terms: sim rates (p, q, r: rad/s, as the PID port reads them) and the
    sim's specific force (forward, rightward, upward: g) in, the firmware's Roll_angle, Pitch_angle, Yaw_angle out."""

    def __init__(self, n, rng, beta=BETA, vib=VIB):
        self.n, self.rng, self.vib = n, rng, np.asarray(vib)
        self.mw = Madgwick(n, beta)
        self.dt_acc = np.zeros(n)
        self.ax_f, self.ay_f, self.az_f = (np.zeros(n) for _ in range(3))

    def reset(self, m, roll, pitch, yaw):
        self.mw.set_angles(m, roll, pitch, yaw)
        self.dt_acc[m] = 0
        self.ax_f[m] = self.ay_f[m] = 0
        self.az_f[m] = -1.0

    def step(self, p, q, r, f_fwd, f_right, f_up, dt, active=None, noise=True):
        active = np.ones(self.n, bool) if active is None else active
        self.dt_acc += dt
        h = np.clip(self.dt_acc, 0.001, 0.01)  # sensor.cpp: begin(1 / constrain(Interval_time, 0.001, 0.01))
        vib = self.rng.normal(0, 1, (self.n, 3)) * self.vib if noise else np.zeros((self.n, 3))
        sx, sy = BODY_SIGNS
        acc_x, acc_y, acc_z = sx * f_fwd + vib[:, 0], sy * f_right + vib[:, 1], -f_up + vib[:, 2]
        # raw_ax/ay/az_filter: Filter(T 0.003) at the loop step
        k = h / (0.003 + h)
        self.ax_f = np.where(active, self.ax_f + (acc_x - self.ax_f) * k, self.ax_f)
        self.ay_f = np.where(active, self.ay_f + (acc_y - self.ay_f) * k, self.ay_f)
        self.az_f = np.where(active, self.az_f + (acc_z - self.az_f) * k, self.az_f)
        d = 57.29578
        self.mw.update_imu(q * d, p * d, -r * d, self.ay_f, self.ax_f, -self.az_f, h, active)
        self.dt_acc = np.where(active, 0.0, self.dt_acc)
        mr, mp, my = self.mw.angles()
        return mp, mr, -(my + np.pi)  # Roll_angle, Pitch_angle, Yaw_angle


def _settle(signs, roll, pitch, loops=4000, dt=1 / 330):
    """A drone resting tilted (roll right side down, pitch nose up: sim convention): where does the estimate settle?"""
    global BODY_SIGNS
    BODY_SIGNS = signs
    a = FirmwareAhrs(1, np.random.default_rng(0), beta=1.0)
    a.reset(np.ones(1, bool), 0.0, 0.0, 0.0)
    for _ in range(loops):
        out = a.step(np.zeros(1), np.zeros(1), np.zeros(1), np.array([np.sin(pitch)]), np.array([-np.sin(roll)]),
                     np.array([np.cos(roll) * np.cos(pitch)]), dt, noise=False)
    return out[0][0], out[1][0]


def _signs():
    """The one sign pair for which resting tilted settles on the true roll and pitch."""
    errs = []
    for s in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        r, p = _settle(s, 0.2, -0.1)
        errs.append((abs(r - 0.2) + abs(p + 0.1), s))
    errs.sort()
    # beta 1: Madgwick's normalised step leaves ~beta * dt of chatter; the wrong pairs are off by the tilt itself
    assert errs[0][0] < 0.02 and errs[1][0] > 0.1, f"accelerometer signs not identified: {errs}"
    return errs[0][1]


BODY_SIGNS = _signs()
