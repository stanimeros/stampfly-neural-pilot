"""Tells "the surface below changed" (furniture's edge) from "the drone climbed or sank", vectorised over N drones.

The bottom ToF measures to whatever is below. The accelerometer knows only the drone's own movement. So over any short time:
what the ToF moved and the accelerometer did not is the surface, and goes into `off` (height above the take-off floor = ToF + off).

Until fw 0.11.13 the check used the accelerometer behind two 0.1 s low-pass filters (~0.2 s late, the ToF ~0.07 s), and the
barometer, which prop wash moves by 0.3 m: a brisk climb counted as a floor falling away (v11 flight 10 at 31.6 s: -0.28 m,
full thrust, 0.3 m up by itself), and all movement in the 0.5 s after an edge was put on the surface, own climb included.
Here: the unfiltered accelerometer, held back as long as the ToF's reading is old, its constant error learned in flight.
"""
import numpy as np

G = 9.81
LATE_S = 0.09               # s: age of a ToF reading against the accelerometer's (best fit on v11 flights 1-7: 70-120 ms)
# m unexplained between two readings: an edge. Over plain floor (v11 flights 1-4, 7) the most was 0.05. A check over a longer
# window, for sloping edges, cannot work: over 0.25 s the same flights are up to 0.19 off, over 0.4 s 0.3, and it ran away on
# flight 8. So a slope under ~2 m/s of reading is followed like the floor's.
EDGE = 0.10
PART = 0.04                 # the same way in the readings just before an edge: its beginning, not a climb
EDGE3 = 0.16               # the same over three readings (~0.15 s): an edge the reading slides over (cushion)
FOLLOW = 3                  # readings after a catch flown on the accelerometer alone: the rest of the edge
NEAR = 0.15                 # m: closer than this ground effect and touchdown, no checks
SETTLE = 12                 # readings above NEAR before the checks start
GAP = 0.45                  # s without a reading the accelerometer can bridge
KH, KV, KB = 0.6, 5.0, 1.0  # how much of a reading's surprise corrects height, speed (1/s), accelerometer error (1/s^2)
BIAS_MAX = 1.5              # m/s^2
RING = 40
# A reading this much farther than the take-off floor can be is false (one of 5.08 m over a bed, v11 flight 12: the height went to 5 m
# and the safety net landed it). If it stays for more than FAR_N readings there is a lower floor (it took off from furniture): the
# height goes on from where it was, never jumps
# A jump of TOO_FAR is an edge near the ground too. Over MOST is no reading at all: it flies up to 1.5 m.
TOO_FAR, FAR_N, MOST = 0.25, 3, 2.5


class Surface:
    def __init__(self, n, floor_lowest=True):
        self.n, self.lowest = n, floor_lowest  # nothing is lower than the floor it took off from
        z = lambda *s: np.zeros((*s, n))
        self.off, self.h, self.v, self.b, self.last, self.dv, self.dh, self.T = (z() for _ in range(8))
        self.air, self.follow = np.zeros(n, int), np.zeros(n, int)
        self.past, self.pushed = z(3), z(3)  # the last readings' surprises; what the correction since put on the speed
        self.ring, self.late, self.pos = z(RING), np.full(n, round((LATE_S - 0.03) * 330)), 0  # the sim's accelerometer is 30 ms late already
        self.caught, self.far, self.bad = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, bool)
        self.floor = np.zeros(n)  # the lowest `off` can be: 0 = the floor it took off from

    def reset(self, m, h=0.0, v=0.0, air=0):
        for a in (self.off, self.floor, self.b, self.dv, self.dh, self.T):
            a[m] = 0
        self.h[m], self.v[m], self.last[m] = (np.broadcast_to(x, self.n)[m] for x in (h, v, h))
        self.follow[m] = self.far[m] = 0
        self.air[m] = air
        self.ring[:, m] = 0
        self.past[:, m] = self.pushed[:, m] = 0

    def push(self, acc, dt):
        """Every loop: the drone's vertical acceleration as the accelerometer has it (m/s^2, up, 0 hovering)."""
        self.pos = (self.pos + 1) % RING
        self.ring[self.pos] = acc
        a = self.ring[(self.pos - self.late) % RING, np.arange(self.n)] - self.b
        self.dh += self.dv * dt + 0.5 * a * dt * dt
        self.dv += a * dt
        self.T += dt

    def read(self, m, raw):
        """A new ToF reading (m; 0 = nothing in range) for drones m. Returns the height above the take-off floor
        (not for those in `bad`: a false reading)."""
        good = m & (raw > 0.02) & (raw <= MOST)
        none = m & (raw > MOST)
        moved = self.v * self.T + self.dh  # since the last good reading, by the accelerometer
        jump = raw - self.last - moved
        deep = good & self.lowest & (raw + self.floor - (self.h + moved) > TOO_FAR)
        self.bad = deep & (self.far < FAR_N)
        wild = self.bad | none
        self.far = np.where(self.bad, self.far + 1, np.where(good, 0, self.far))
        good, deep = good & ~self.bad, deep & ~self.bad
        self.floor = np.where(deep, self.h + moved - raw, self.floor)
        long = good & (self.T > GAP)       # nothing seen for long: the height goes on from the prediction
        near = good & (raw < NEAR)
        self.air = np.where(near & (self.follow == 0), 0, np.where(good, self.air + 1, self.air))
        ready = good & (self.air > SETTLE) & ~near
        v1 = self.v + self.dv
        # three readings on the accelerometer alone: undo what the first ones changed in height and speed
        s3 = jump + self.past[0] + self.past[1] + self.pushed[0] * self.T + self.pushed[1] * (2 * self.T)
        slid = ready & ~deep & (self.follow == 0) & (np.abs(jump) <= EDGE) & (np.abs(s3) > EDGE3) & (np.sign(jump) == np.sign(s3)) & (self.air > SETTLE + 3)
        sharp = ready & (self.follow == 0) & ((np.abs(jump) > EDGE) | long)
        on = good & (self.follow > 0)
        sharp = sharp | slid | deep | (good & (np.abs(jump) > TOO_FAR))
        # the edge began a reading or two before the catch (0.10 m, just not an edge, then 0.18: v11 flight 13): that part went
        # into height and speed as a climb, so it is taken back
        step = sharp & ~slid & ~deep & ~long & ~on
        part = step & (np.abs(self.past[0]) > PART) & (np.sign(self.past[0]) == np.sign(jump))
        more = part & (np.abs(self.past[1]) > PART) & (np.sign(self.past[1]) == np.sign(jump))
        back = np.where(slid, self.pushed[0] + self.pushed[1], part * self.pushed[0] + more * self.pushed[1])
        whole = jump + part * (self.past[0] + self.pushed[0] * self.T) + more * (self.past[1] + self.pushed[1] * 2 * self.T)
        self.off = self.off - np.where(slid, s3, np.where(sharp | on, whole, 0))
        if self.lowest:
            self.off = np.where(deep, self.floor, np.maximum(self.off, self.floor))
        self.follow = np.where(sharp, FOLLOW, np.where(on, self.follow - 1, self.follow))
        # own height and speed: predicted, then corrected by the reading, except at an edge
        pred, seen = self.h + moved, raw + self.off
        e = np.where(sharp | on, 0.0, np.clip(seen - pred, -0.2, 0.2))
        self.h = np.where(good, np.where(sharp | on, seen, pred + KH * e), self.h)
        self.v = np.where(good, v1 - back + KV * e * (self.air > 0), self.v)
        self.b = np.where(good, np.clip(self.b - KB * e * (self.air > 0), -BIAS_MAX, BIAS_MAX), self.b)
        quiet = ~(sharp | on)
        for H, x in ((self.past, jump), (self.pushed, KV * e)):
            H[1:] = np.where(good, H[:-1], H[1:])
            H[0] = np.where(good, x * quiet, H[0])
            H[:, good & sharp] = 0
        self.last = np.where(good, raw, self.last)
        for a in (self.dv, self.dh, self.T):
            a[good] = 0
        self.caught, self.bad = sharp, wild
        return seen
