"""Height half of the StampFly simulator (the drone's quirks, battery, up/down pilot; drone.py adds the rest and steps it),
vectorised over N drones. The pilots that fly it are elsewhere: pid/ (the firmware's PID) and nn/ (the network).

Physics:
    effective motor voltage  u = duty * Vbat, through a first-order motor lag tau
    vertical accel           a = g * ((u / u_hover(V)) ** ex * cos(tilt) - 1) - drag * vz + air
    air: slowly wandering vertical push (random walk pulled back to 0, strength air_sd, time scale air_tau):
    room currents, prop wash off the floor and furniture. Strength fitted so the PID wobbles like the real drone
    on the same logged flights (fit 2026-12-15: real PID hold 7.1 cm, sim 7 cm).
Measured from the black box: the drone hovers at the firmware's hover_duty(V) (duty x V = 2.40 at 3.9 V up to
2.51 at 3.4 V, within 1% on every v3 flight), so u_hover(V) = hover_duty(V) * V, randomised +-6%.
Not identifiable from the hover logs (closed-loop data): ex, tau, drag -- randomised over plausible ranges. ex since
fitted on the v11 test flights' thrust steps (sim/check_test_flight.py): 1.0. (drone.py runs its own motors: tau unused there.)

Pilot model: the up/down button (stick_z in -1..1) for 0.3-3 s at a time, and a battery between 3.5 and 4.15 V that sags
under load.

A pilot sees what the firmware has: z_est / vz_est_n, the firmware's own height and climb speed estimate (drone.py feeds
them from sim/firmware_alt.py), battery voltage, and the pilot's stick.
"""
import numpy as np

G = 9.81
DT = 1 / 330  # one control loop: the drone's real rate (black box: 329-339 Hz)
PILOT_VZ = 0.4            # m/s at full button (PILOT_VZ_MPS)
HIT_EVERY = 6.0          # s, mean time between hits (kicks / brief thrust loss), randomised drones only
# m/s^2, s: wandering vertical air. Was 0.25, fitted to the real PID hold of the old firmware (7.1 cm) with ex 1.8; with
# ex 1.0, 2 loops of motor delay and the firmware's estimators, the 0.11.11 hover (alt sd 1.5-2.3 cm over 4.4 s) fits 0.07
AIR_SD, AIR_TAU = 0.07, 1.0
# V/s the battery drops in flight: the 9 real flights over 30 s (v10, v11) 1.6-3.4 mV/s, 1.4 at the end of the tired ones.
# Until 2026-12-24 0.6 mV/s: a 2-minute flight hardly tired it
DRAIN = (0.0014, 0.0034)
Z_MIN, Z_MAX = 0.35, 1.2  # the pilot does not press down below / up above (firmware: ALT_REF_CAP)


def hover_duty(v):  # firmware: get_trim_duty(V) * HOVER_SCALE
    return (-0.2448 * v + 1.5892) * 0.97


class Sim:
    def __init__(self, n, seed=0, randomize=True, hits=None):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self.hits = randomize if hits is None else hits
        self.reset(np.ones(n, bool))

    def _u(self, lo, hi, m, nominal):
        return self.rng.uniform(lo, hi, m.sum()) if self.randomize else np.full(m.sum(), nominal)

    def reset(self, m):
        if not hasattr(self, "z"):
            for k in ("z vz ue air air_sd air_tau stick stick_left v_oc u_h ex tau drag "
                      "r_bat drain t z_est vz_est noise_k hit_next hit_acc hit_left").split():
                setattr(self, k, np.zeros(self.n))
        k = m.sum()
        self.z[m] = self.rng.uniform(0.4, 1.0, k)
        self.vz[m] = 0
        self.t[m] = 0
        self.u_h[m] = self._u(0.94, 1.06, m, 1)  # scale on hover_duty(V) * V
        self.ex[m] = self._u(0.8, 1.3, m, 1.0)  # v11 test flights: thrust steps fit 1.0 (with 2 loops of motor delay)
        self.tau[m] = self._u(0.02, 0.07, m, 0.035)
        self.drag[m] = self._u(0.1, 0.8, m, 0.4)
        self.r_bat[m] = self._u(0.1, 0.35, m, 0.2)  # V of sag per unit duty above hover
        self.v_oc[m] = self.rng.uniform(3.5, 4.15, k)
        self.drain[m] = self._u(*DRAIN, m, 0.0025)
        self.ue[m] = hover_duty(self.v_oc[m]) * self.v_oc[m] * self.u_h[m]
        self.air_sd[m] = self._u(AIR_SD * 0.5, AIR_SD * 1.5, m, AIR_SD)
        self.air_tau[m] = self._u(AIR_TAU * 0.5, AIR_TAU * 2, m, AIR_TAU)
        self.air[m] = self.rng.normal(0, 1, k) * self.air_sd[m]
        self.stick[m] = 0
        self.stick_left[m] = self.rng.uniform(0.5, 2.0, k)
        self.z_est[m] = self.z[m]
        self.vz_est[m] = 0
        self.hit_next[m] = self.rng.exponential(HIT_EVERY, k)
        self.hit_left[m] = 0
        # sensors: randomised in training so the network does not lean on a clean signal
        self.noise_k[m] = self.rng.uniform(1, 3, k) if self.randomize else 1  # gyro and accelerometer noise

    def vbat(self, duty):
        return self.v_oc - self.r_bat * np.maximum(duty - 0.6, 0) * 4

    def pilot(self):
        """Advance the pilot: new button press / release."""
        self.stick_left -= DT
        new = self.stick_left <= 0
        if new.any():
            k = new.sum()
            r = self.rng.random(k)
            # 50% hold still, 50% press up/down (full or partial, like the app's buttons)
            s = np.where(r < 0.5, 0.0, self.rng.choice([-1, 1], k) * self.rng.choice([0.5, 1.0], k))
            self.stick[new] = s
            self.stick_left[new] = np.where(s == 0, self.rng.uniform(1, 3, k), self.rng.uniform(0.3, 1.5, k))
        # climbing past the limits stops (firmware: ALT_REF_CAP / CLEARANCE_MIN)
        vz_cmd = PILOT_VZ * self.stick
        vz_cmd = np.where((self.z_est >= Z_MAX) & (vz_cmd > 0), 0, vz_cmd)
        vz_cmd = np.where((self.z_est <= Z_MIN) & (vz_cmd < 0), 0, vz_cmd)
        self.stick = np.where(vz_cmd == 0, 0.0, self.stick)
        self.vz_cmd = vz_cmd
