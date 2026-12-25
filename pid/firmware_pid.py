"""The firmware's PID, ported to Python and vectorised: the baseline pilot that flies in the simulator (sim/), the one
the network (nn/) learns from and has to beat. Keep in step with firmware/src/flight_control.cpp and pid.cpp.

  PID            src/pid.cpp
  FirmwarePID    height: hold, pilot's up/down, braking, floor clearance (flight_control.cpp, fw 0.9.6)
  FirmwarePID3D  the whole chain: tilt target -> angle PID -> rate PID, heading hold, mixer, duty filter, 0..0.95
  FirmwareFlight FirmwarePID3D with the firmware's own take-off and landing
  OriginalFlight the maker's firmware before our changes, for the comparison only
"""
import numpy as np

from sim import drone  # read at use: nn_core_check.py changes drone.LOOP_HZ after import
from sim.height import hover_duty

BATTERY_VOLTAGE = 3.7  # firmware constant: the mixer and the rate PIDs work in these volts


class PID:
    """Port of src/pid.cpp, vectorised."""

    def __init__(self, n, kp, ti, td, eta):
        self.kp, self.ti, self.td, self.eta = kp, ti, td, eta
        self.i = np.zeros(n)
        self.d = np.zeros(n)
        self.e = np.zeros(n)

    def reset(self, mask):
        self.i[mask] = self.d[mask] = self.e[mask] = 0

    def update(self, err, h):
        self.i = np.clip(self.i + h * (err + self.e) / 2 / self.ti, -3e4, 3e4)
        k = 2 * self.eta * self.td
        self.d = (k - h) * self.d / (k + h) + 2 * self.td * (err - self.e) / (k + h)
        self.e = err.copy()
        return self.kp * (err + self.i + self.d)


class FirmwarePID:
    """The firmware's height control (flight_control.cpp, fw 0.9.6), vectorised over the sim's drones."""

    def __init__(self, n, dt):
        self.n, self.dt = n, dt
        self.alt = PID(n, 0.38, 10.0, 0.5, 0.125)  # the maker's gains
        self.zdot = PID(n, 0.08, 0.95, 0.08, 0.125)
        self.thrust_f = np.zeros(n)  # Thrust_filtered, as duty
        self.state = np.zeros(n, int)  # 0 hold, 1 pilot, 2 braking
        self.brake = np.zeros(n)
        self.alt_ref = np.zeros(n)

    def reset(self, m, sim):
        self.alt.reset(m)
        self.zdot.reset(m)
        self.state[m] = 0
        self.alt_ref[m] = sim.z_est[m]
        self.thrust_f[m] = hover_duty(sim.v_oc[m])

    def __call__(self, sim, stick=None, vz_cmd=None, t0=None, landing=False):
        """Thrust duty. The arguments replace the sim's stick and wanted climb speed, the hover duty (spin-up, landing),
        and say who is in auto_landing() (a fixed 0.15 m/s down, no limits)."""
        dt, z, vz = self.dt, sim.z_est, sim.vz_est_n
        stick = sim.stick if stick is None else stick
        vz_cmd = sim.vz_cmd if vz_cmd is None else vz_cmd
        t0 = hover_duty(sim.vmeas) if t0 is None else t0
        zref = self.alt.update(self.alt_ref - z, dt)
        press = np.abs(stick) >= 0.2
        self.state = np.where(press, 1, np.where(self.state == 1, 2, self.state))
        self.brake = np.where(self.state == 2, self.brake + 1, 0)
        zref = np.where(self.state == 1, vz_cmd, np.where(self.state == 2, 0.0, zref))
        self.state = np.where((self.state == 2) & ((np.abs(vz) < 0.05) | (self.brake > 400)), 0, self.state)
        moving = self.state != 0
        self.alt_ref = np.where(moving, z, self.alt_ref)
        self.alt.reset(moving)
        # Limits: closer than CLEARANCE_MIN_M to what is below and not held down -> climb back; over CEILING_M or further than
        # CLEARANCE_MAX_M from what is below -> sink gently
        high = ((z > 1.5) | (sim.below > 1.1)) & ~np.asarray(landing)
        low = (sim.below < 0.25) & (stick > -0.2) & ~np.asarray(landing) & ~high
        zref = np.where(high, np.minimum(zref, -0.15), zref)
        self.alt_ref = np.where(high, np.minimum(self.alt_ref, z), self.alt_ref)
        zref = np.where(landing, -0.15, np.where(low, np.maximum(zref, 0.15), zref))
        self.alt_ref = np.where(low, np.maximum(self.alt_ref, z), self.alt_ref)
        cmd = t0 + self.zdot.update(zref - vz, dt)
        self.thrust_f = self.thrust_f * 0.01 / (0.01 + dt) + cmd * dt / (0.01 + dt)
        return np.clip(self.thrust_f, t0 * 0.85, t0 * 1.15)


def mix(thrust_duty, roll, pitch, yaw):
    """flight_control.cpp's mixer: duty for FR, FL, RR, RL from thrust duty and the three rate commands."""
    k = 0.25 / BATTERY_VOLTAGE
    return np.stack([thrust_duty + k * (-roll + pitch + yaw),
                     thrust_duty + k * (roll + pitch - yaw),
                     thrust_duty + k * (-roll - pitch - yaw),
                     thrust_duty + k * (roll - pitch + yaw)], 1)


class FirmwarePID3D:
    """The firmware's full control chain (fw 0.10.0), vectorised: position hold (the world's PosHold), height (FirmwarePID), angle -> rate PIDs, heading
    hold, mixer, duty filter, 0..0.95."""

    def __init__(self, n):
        self.n, self.dt = n, 1 / drone.LOOP_HZ
        self.height = FirmwarePID(n, self.dt)
        self.phi = PID(n, 5.0, 4.0, 0.04, 0.125)
        self.theta = PID(n, 5.0, 4.0, 0.04, 0.125)
        self.pp = PID(n, 0.65, 0.7, 0.01, 0.125)
        self.qp = PID(n, 0.95, 0.7, 0.025, 0.125)
        self.rp = PID(n, 3.0, 0.8, 0.01, 0.125)
        self.yaw_hold = np.zeros(n)
        self.duty = np.zeros((n, 4))

    def reset(self, m, s):
        for c in (self.phi, self.theta, self.pp, self.qp, self.rp):
            c.reset(m)
        self.height.reset(m, s)
        self.yaw_hold[m] = s.yaw_m[m]
        self.duty[m] = hover_duty(s.v_oc[m])[:, None]

    def __call__(self, s):
        return self.attitude(s, self.height(s))

    def attitude(self, s, thrust_duty):
        dt = self.dt
        roll_ref, pitch_ref = s.hold.refs(s)
        p_ref = self.phi.update(roll_ref - s.roll_m, dt)
        q_ref = self.theta.update(pitch_ref - s.pitch_m, dt)
        turning = s.stick_r != 0
        self.yaw_hold = np.where(turning, s.yaw_m, self.yaw_hold)
        yerr = (self.yaw_hold - s.yaw_m + np.pi) % (2 * np.pi) - np.pi
        r_ref = np.where(turning, drone.YAW_TURN_RATE * s.stick_r, np.clip(drone.YAW_HOLD_KP * yerr, -drone.YAW_HOLD_MAX, drone.YAW_HOLD_MAX))
        R = self.pp.update(p_ref - s.p_m, dt)
        P = self.qp.update(q_ref - s.q_m, dt)
        Y = self.rp.update(r_ref - s.r_m, dt)
        target = mix(thrust_duty, R, P, Y)
        self.duty = self.duty * 0.003 / (0.003 + dt) + target * dt / (0.003 + dt)
        return np.clip(self.duty, 0.0, 0.95)


class FirmwareFlight(FirmwarePID3D):
    """The same PID with the firmware's own take-off and landing: the opponent in the comparison. (The warm start copies
    FirmwarePID3D flying the network's gentler take-off and landing speeds instead.) start(): back on the floor."""

    def start(self, take_alt):
        self.count, self.t0 = np.zeros(self.n), np.zeros(self.n)
        self.height.alt_ref = take_alt.copy()
        self.height.thrust_f[:] = self.duty[:] = 0
        self.prev, self.was_landing = np.zeros(self.n), np.zeros(self.n, bool)

    def __call__(self, s, flying, landing):
        hover, z, below = hover_duty(s.vmeas), s.z_est, s.below
        ramp = np.where(self.count < 1000, np.minimum(self.count / 1000, np.where(self.count < 500, hover_duty(3.8), hover)), hover)
        floor = (self.count < 1000) & (below < 0.10)  # height loops held empty
        self.height.alt.reset(floor)
        self.height.zdot.reset(floor)
        self.count += 1
        # auto_landing(): hover thrust that fades while it sinks, faster near the floor
        fade = np.where(landing & ~self.was_landing, hover, self.t0)
        fade = np.where(self.prev >= z, fade * 0.9999, fade)
        fade = np.where(below < 0.15, fade * 0.999, fade)
        self.t0 = np.where(landing, fade, ramp)
        self.prev, self.was_landing = z.copy(), landing
        off = self.t0 < 0.1  # Motor_on_duty_threshold, spin-up: nothing controls yet
        for c in (self.phi, self.theta, self.pp, self.qp, self.rp, self.height.alt, self.height.zdot):
            c.reset(off)
        stick = np.where(flying, s.stick, 0.0)
        return self.attitude(s, self.height(s, stick, s.vz_cmd, self.t0, landing))


class OriginalFlight(FirmwareFlight):
    """The maker's firmware (M5StampFly), as it was before our changes (docs/tuned-pid.md): the same gains, but up/down moves a
    height target that the slow height loop follows, nothing holds the nose or the place, furniture counts as a change of
    height, the height loops wind up on the floor, 3% more hover thrust, no thrust limits while landing. The height sensor's extra
    lag and the missing holds: sensors(). Left out, in its favour: turns read 16% short."""
    LATE, HOVER = 79, 1 / 0.97  # loops (0.24 s) the ToF was later, share of our hover thrust

    @staticmethod
    def sensors(s):
        """Before the first step of sim s."""
        s.hold.on = False
        s.fw_alt.surface = None
        s.tof_late[:] = s.fw_alt.late[:] = np.minimum(s.tof_late + OriginalFlight.LATE, 99)  # the sim keeps 100 loops

    def __call__(self, s, flying, landing):
        dt, z, hover = self.dt, s.z_est, hover_duty(s.vmeas) * self.HOVER
        ramp = np.where(self.count < 1000, np.minimum(self.count / 1000, np.where(self.count < 500, hover_duty(3.8) * self.HOVER, hover)), hover)
        self.count += 1
        fade = np.where(landing & ~self.was_landing, hover, self.t0)
        fade = np.where(self.prev >= z, fade * 0.9999, fade)
        fade = np.where(z < 0.15, fade * 0.999, fade)
        self.t0 = np.where(landing, fade, ramp)
        self.prev, self.was_landing = z.copy(), landing
        h, off = self.height, self.t0 < 0.1
        for c in (self.phi, self.theta, self.pp, self.qp, self.rp, h.alt, h.zdot):
            c.reset(off)
        stick = np.where(flying & (np.abs(s.stick) >= 0.2), s.stick, 0.0)
        h.alt_ref = np.clip(h.alt_ref + 0.4 * stick * dt, 0.05, 1.8)  # 0.001 a loop at 400 Hz
        climb = np.where(landing, -0.15, h.alt.update(h.alt_ref - z, dt))
        h.thrust_f = h.thrust_f * 0.01 / (0.01 + dt) + (self.t0 + h.zdot.update(climb - s.vz_est_n, dt)) * dt / (0.01 + dt)
        h.thrust_f = np.where(landing, h.thrust_f, np.clip(h.thrust_f, self.t0 * 0.85, self.t0 * 1.15))
        self.yaw_hold = np.where(s.stick_r == 0, s.yaw_m, self.yaw_hold)  # only damps the turning
        return self.attitude(s, h.thrust_f)
