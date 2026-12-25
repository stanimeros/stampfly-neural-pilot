"""PPO training of the full StampFly pilot network: sticks + sensors -> thrust and roll/pitch/yaw push -> mixer -> motors.

It replaces the whole PID chain (tilt, rotation speed, heading hold, height). Only the firmware's mixer (fixed
geometry) and the motor duty filter stay. Outputs are limited: thrust within +-15% of hover, each push within the
LIM_* duty differences below, every motor within 0..0.95.

Goals (what `accept` measures against the PID): soft take-off and landing, stopping soon after the up/down button is
released, staying over its spot with the sticks centred (floor sensor) and stopping there soon after they are let go,
tilt that follows the stick, no wobble, calm motors, less power.

Training, in the simulator (sim/drone.py, calibrated on the black box), whole flights from the floor and back:
  1. warm start: the network copies the simulated firmware PID (behaviour cloning)
  2. the critic alone learns to judge that copy (it sees the simulator's truth; the pilot only its sensors)
  3. PPO in small steps, with a curriculum that ramps in the problems seen in the logs: weak motor, battery sag,
     level calibration error, stronger air, hits

    .venv/bin/python -m nn.rl_pilot train --policy nn/out/NAME.zip [--steps 2e7]   # ends with the best network seen, not the last
    .venv/bin/python -m nn.rl_pilot accept --policy nn/out/NAME.zip    # pass / fail against the PID on flights it never saw
    .venv/bin/python -m nn.rl_pilot export --policy nn/out/NAME.zip    # -> firmware/src/nn_pilot_weights.h
"""
import argparse
import pathlib
import time
import types
import warnings

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from stable_baselines3.common.vec_env import VecEnv

from nn import farm
from pid import firmware_pid as P
from sim import drone as S
from sim import height

OUT = pathlib.Path(__file__).resolve().parent / "out"
# The network runs every control loop, like the PID. At every 2nd loop, 1-2 loops late (until p6), even the PID wobbles at
# 56 deg/s instead of 16, and its copy at 88: training then only made up for that.
DT = 1 / S.LOOP_HZ
LIM_T = 0.15           # thrust: +-15% of hover duty (the firmware's height clamp)
LIM_RP = 0.30          # roll / pitch push: duty difference per motor (the real PID went over 0.20 in 0.5% of samples)
LIM_Y = 0.25           # yaw push (over 0.15 in 2.9%)
HIST = 4  # how many of its own past outputs the network sees
THRUST_BINS, BIN_S = 4, 0.1  # its thrust over the last 0.4 s, in 0.1 s averages: the part a late height does not show yet
Z_AGO = (0.1, 0.3)     # s: how much the height reading changed since then (a jump with no push felt = a step below, not a climb)
N_FLOOR = 6  # floor sensor: speed forward / right, distance from the spot to hold forward / right, sees the floor, has a spot
N_OBS, N_ACT = 22 + THRUST_BINS + 4 * HIST + len(Z_AGO) + N_FLOOR, 4
# Error memory as the PID's: plain integrals of the speed errors (they hold a steady correction), clipped here
I_RP_MAX, I_YAW_MAX, I_VZ_MAX = 3.0, 0.25, 1.0
# Nose error and its memory, scaled to what the PID lives with (0.3 deg, 0.05). Until p12 they were /0.2 and /0.3: too small for
# the copy to notice, so its nose drifted, the memory sat at its limit 5-9% of the time and pushed the thrust up: it climbed
# to the ceiling instead of landing.
NOSE_SCALE, I_YAW_SCALE = 0.05, 0.05
ANGLE_KP, ALT_KP = 5.0, 0.38   # tilt error -> wanted rotation, height error -> wanted climb speed (flight_control.cpp)
# Extra command-to-motor delay drawn per drone, in loops. 0 = its output drives the motors in the same loop, as the PID's:
# the firmware must run it before the motors are written, every loop (until 0.9.6 it ran after them, every 2nd loop).
DELAY = (0, 1)
# s, height reading later than the real drone's, per drone. Since 2026-12-23 on top of the firmware's own estimate
# (sim/firmware_alt.py: ToF 67 ms late, fitted on the v11 test flights); before, the whole lag of an older model: real
# take-offs (v10 flights 1-2: first peak 40-42 cm, lowest after it 32-39) matched 0-0.04 there. Until then: 0-0.12
HEIGHT_LAG = (0.0, 0.04)
DRONES, ROUND = 512, 256  # flown at once (farm.SHARD each), steps between updates: the same on every machine
EVAL_EVERY, EVAL_SEEDS = 2_000_000, 3  # 128 flights a seed. 1M and one seed until p21: its best (3M) was picked by luck
CRASH = 800.0             # more than it can lose by staying up (~670 steps of look-ahead), so a crash is never the way out
ANCHOR = (0.5, 0.05)      # cost of moving away from the PID copy it started from: start -> halfway through training
GAMMA = 0.9985            # ~2 s of look-ahead
GAE = 0.995               # credit reaches ~0.5 s back; at 0.1 s a thrust change was judged before the height moved
REW_SCALE = 1 - GAMMA     # rewards reach PPO so that a whole future is worth ~1. Unscaled (~300) the critic explained 10% of
                          # the returns after 4M steps while already steering the pilot (p2a, p2b, p3: all got worse)
CRITIC_STEPS = 1_000_000  # critic alone, pilot frozen
TARGET_KL = 0.01          # an update stops once the pilot has changed this much: small steps
# Exploration: size of the random change tried on each output (thrust, roll, pitch, yaw), fresh at every step. Held for
# 0.2 s instead (p4), tilt never learned to damp its wobble: 135 -> 116 deg/s, against 91 -> 25 with fresh noise (p2a).
EXPLORE = (0.2, 0.08, 0.08, 0.08)
LANDED_R = 2.0            # per step on the floor after landing: as much as perfect flight, so staying up never pays
ANCHOR_W = 0.2            # points per unit of distance from the PID copy, times ANCHOR

# End to end: every episode starts on the floor. Take-off and landing are inputs the network
# already knows, the wanted climb speed, eased near the ends: up at 0.4 m/s slowing towards a random height, down at
# 0.3 m/s slowing towards the floor. Below CUT_M the motors are cut, and the drone resting there scores LANDED_R per step.
# The firmware must ask for the same speeds and cut at the same height (it cuts at 0.10 today: a drop).
EPISODE_S = 18.0
# Most training flights are snapshots (the user's idea, 2026-12-24): a few seconds from somewhere in the air, moving, tilted, often
# far from the height to hold and with the error memory wound up, then: get there, follow the sticks or land. Whole flights
# land at 5-10 s, so Albatross met such moments too rarely: on 2-minute flights some stayed 1-2 m above their height with thrust barely cut.
SNAP, SNAP_S, SNAP_LAND, SNAP_OFF = 2 / 3, (4.0, 10.0), 0.25, 1.2  # share, s, share told to land, m from the height to hold
DOWN_S = 1.0  # in training a flight ends this long after landing
TAKE_ALT = (0.5, 0.8)
LAND_AT = (5.0, 10.0)
SLOPE = np.radians(7)  # it may start this tilted (a third of the flights up to this, the rest up to 2 deg); the firmware allows 5
LAND_STICK = -0.75    # only says "down is held"; the speed is LAND_V
CUT_M = 0.05
TAKE_V, LAND_V = (0.10, 0.3), (0.12, 0.3)  # m/s: slowest (at the end), fastest
# take-off: wanted climb speed per m still to go; done this close below its height. Until 2026-12-23 1.5, 0.4 m/s, 0.03:
# the PID flying it went 9.8 cm past (the late height), its copy started 1.7-2x worse than the firmware's take-off; with
# 0.7, 0.3, 0.05 the PID goes 3.6 cm past, at 90% in 3.1 s (firmware: 0.9 cm, 6.5 s). firmware/src/nn_core.hpp the same
TAKE_K, TAKE_NEAR = 0.7, 0.05
TAKEOFF, FLYING, LANDING, LANDED = 0, 1, 2, 3
# Battery, as the firmware (mission.cpp, sensor.cpp): no take-off under 3.7 V at rest, which is ~3.53 V with the motors running
# (real flights: 0.16-0.2 V less); lands by itself under POWER_LIMIT for LOW_LOOPS loops. Until 2026-12-24 the sim flew on.
TAKE_V_MIN, POWER_LIMIT, LOW_LOOPS = 3.5, 3.34, 100


def e2e_start(s, m, rng):
    """Drones m: on the floor, motors about to start, phase TAKEOFF."""
    if not hasattr(s, "phase"):
        s.phase, s.take_alt, s.land_at = np.zeros(s.n, int), np.zeros(s.n), np.zeros(s.n)
        s.v_slow, s.low_v = np.zeros(s.n), np.zeros(s.n, int)
    s.v_slow[m], s.low_v[m] = s.v_oc[m], 0
    s.floor = True
    k = m.sum()
    s.z[m], s.vz[m], s.z_est[m], s.vz_est[m] = S.Z_REST, 0, S.Z_REST, 0
    s.fw_alt.raw[m] = S.Z_REST  # s.below: not the last flight's
    s.on_ground[m] = True
    for a in ("roll", "pitch", "p", "q", "r", "roll_m", "pitch_m", "p_m", "q_m", "r_m", "u", "v"):
        getattr(s, a)[m] = 0
    lean, way = np.where(rng.random(k) < 1 / 3, SLOPE, np.radians(2)) * rng.random(k), rng.uniform(-np.pi, np.pi, k)
    s.slope[m] = np.stack([lean * np.cos(way), lean * np.sin(way)], 1)
    s.roll[m], s.pitch[m] = s.roll_m[m], s.pitch_m[m] = s.slope[m].T
    # motors from standstill, as the firmware starts them (until p13 at hover: an easier take-off than the real one)
    s.u4[m], s.dbuf[m], s.duty_prev[m], s.duty_held[m] = 0, 0, 0, 0
    s.phase[m] = TAKEOFF
    s.take_alt[m] = rng.uniform(*TAKE_ALT, k)
    s.land_at[m] = rng.uniform(*LAND_AT, k)


def snap_start(s, m, rng):
    """Drones m (after e2e_start): in the air instead, as if in the middle of a flight. Pilot.reset comes after."""
    k = m.sum()
    s.phase[m], s.on_ground[m] = FLYING, False
    s.z[m] = s.z_est[m] = s.fw_alt.raw[m] = rng.uniform(0.3, 1.5, k)
    s.vz[m] = s.vz_est[m] = s.vz_est_n[m] = rng.normal(0, 0.25, k)
    for a, sd in (("roll", 0.07), ("pitch", 0.07), ("p", 0.3), ("q", 0.3), ("u", 0.3), ("v", 0.3)):
        getattr(s, a)[m] = rng.normal(0, sd, k)
        if hasattr(s, a + "_m"):
            getattr(s, a + "_m")[m] = getattr(s, a)[m]
    v = rng.uniform(POWER_LIMIT + 0.02, 4.1, k)  # with the motors running: down to where it lands by itself
    s.v_oc[m] = v + s.r_bat[m] * 4 * np.maximum(height.hover_duty(v) - 0.6, 0)
    s.vmeas[m] = s.v_slow[m] = v
    d0 = height.hover_duty(v)
    s.u4[m] = (d0 * s.v_oc[m])[:, None]
    s.dbuf[m], s.duty_prev[m], s.duty_held[m] = d0[:, None, None], d0[:, None], d0[:, None]
    s.stick[m] = 0
    s.stick_left[m] = rng.uniform(0.5, 6.0, k)
    s.land_at[m] = np.where(rng.random(k) < SNAP_LAND, rng.uniform(0, 2, k), 1e9)


def snap_memory(s, c, m, rng):
    """After Pilot.reset: the height to hold and the error memories of drones m, half of them far off."""
    k = m.sum()
    far = rng.random(k) < 0.5
    off = np.where(far, rng.uniform(-SNAP_OFF, SNAP_OFF, k), rng.normal(0, 0.08, k))
    c.z_hold[m] = np.clip(s.z_est[m] + off, 0.3, 1.1)  # the firmware holds no higher
    c.integ[m] = np.where(far, rng.uniform(-I_VZ_MAX, I_VZ_MAX, k), rng.normal(0, 0.3, k))
    c.iy[m] = rng.uniform(-I_YAW_MAX, I_YAW_MAX, k) * far


def e2e_sticks(s, cut=CUT_M):
    """After s.pilot(): advance the phases and override the sticks the way the firmware will."""
    ph = s.phase
    up = (ph == TAKEOFF) & (s.z_est >= s.take_alt - TAKE_NEAR)
    ph[up] = FLYING  # it hovers first: the "up" of the take-off must not stay pressed
    s.stick[up] = s.vz_cmd[up] = 0
    s.stick_left[up] = s.rng.uniform(0.5, 3.0, up.sum())
    s.v_slow += (s.vmeas - s.v_slow) * DT / (DT + 0.005)
    s.low_v = np.where((s.v_slow < POWER_LIMIT) & (s.drain > EASY_DRAIN), s.low_v + 1, 0)
    ph[(ph == FLYING) & ((s.t >= s.land_at) | (s.low_v >= LOW_LOOPS))] = LANDING
    ph[(ph == LANDING) & (s.below < cut)] = LANDED
    take, down = ph == TAKEOFF, (ph == LANDING) | (ph == LANDED)
    s.stick = np.where(take, 1.0, np.where(down, LAND_STICK, s.stick))
    for a in (s.stick_x, s.stick_y):
        a[take | (ph == LANDED)] = 0
    s.stick_r[take | down] = 0
    s.vz_cmd = np.where(take, np.clip(TAKE_K * (s.take_alt - s.z_est), *TAKE_V), s.vz_cmd)
    s.vz_cmd = np.where(down, -np.clip(0.8 * s.below, *LAND_V), s.vz_cmd)


N_PRIV = 42


def truth(s, c, cap=None):
    """What only the critic sees: the real state and this drone's quirks. Not available on the drone, not exported.
    cap: where the take-off charge stops growing."""
    ph, cap = s.phase, cap or OVER_CAP
    return np.clip(np.concatenate([np.stack([
        s.z, s.vz / 0.5, (c.z_hold - s.z) / 0.3, s.roll / 0.2, s.pitch / 0.2, s.p / 3, s.q / 3, s.r / 3, s.u, s.v,
        s.air, (s.u_h - 1) * 10, (s.ex - 1.0) * 4, (s.tof_late - S.TOF_LATE) / 15, s.k_flap / S.K_FLAP - 1, s.delay / 5, s.bias_p / 3, s.bias_q / 3,
        s.rot_tau * 20, s.t / EPISODE_S, (s.hit_left > 0) * 1.0, s.on_ground * 1.0,
        s.surf_err / 0.3, *s.hold.true_err.T / 0.3, *s.air_xy.T / 0.2, s.flow_k * 5 - 5, s.hold.set * 1.0,
        # how far its take-off height still is (0.5-0.8 m per flight): without it the critic could not see the overshoot
        # charge coming (during take-off the height error is 0 and the wanted speed sits at 0.4 until 27 cm), p14 +4 cm
        np.where(ph == TAKEOFF, s.take_alt - s.z, 0.0) / 0.3,
        # the take-off charge (OVER_W) as it stands: still to come, and how far past its height so far. Without these the
        # charge hung on things it could not see (p14 and p15 critics: 63-129 points too hopeful at the peak)
        getattr(s, "over_open", np.zeros(s.n)) * 1.0,
        np.where(getattr(s, "over_open", np.zeros(s.n, bool)), np.clip(getattr(s, "top", s.z) - s.take_alt, 0, cap), 0.0) / cap,
        # furniture it would crash into: there or not, and how far above it
        (s.surf_hit > 0) * 1.0, np.where(s.surf_hit > 0, s.z - s.surf_hit, 1.0)], 1),
        (s.k_mot - 1) * 5, np.eye(4)[ph]], 1), -5, 5).astype(np.float32)


# ---- What "good" means: one formula per stage of the flight. The reward is made of it, and so is the comparison with the PID.
#   J = sum of  weight x error / PID's typical error      1 = flies like the PID, 0 = perfect, lower is better
TERMS = ("climb", "height", "place", "slip", "tilt", "nose", "wobble", "motors", "power")
STAGES = ("take-off", "hold", "move", "landing")
# climb  m/s    vertical speed away from the wanted one      tilt    rad    tilt away from what the stick asks
# height m      distance from the height to hold             nose    -      heading off / 0.1 rad, or turn rate off / 1 rad/s
# place  m      distance from the spot to hold               wobble  rad/s  roll + pitch rotation
# power  -      above plain hovering's (motor duties cubed); 0.03 is about what the PID spends more, not measured per stage
# slip   m/s    sideways speed nobody asked for              motors  duty   change of each motor from loop to loop
PID_ERR = np.array([  # the PID's average error per stage (pid_errors()), nose: at least 1.1 deg, less is not worth chasing
    [0.1779, 1, 1, 0.2241, 1, 0.2, 0.3318, 0.0183, 0.03],   # (2026-12-24, real battery, 25 cm from furniture, the firmware's edge check and an accelerometer that feels all pushes; before, 2026-12-23 night: take-off profile 0.7 / 0.3 m/s, test replay with
    [0.1268, 0.0636, 0.0848, 0.1513, 1, 0.2, 0.2810, 0.0187, 0.03],   # position hold on, roll 280, yaw air 20, ToF blind zone; nose
    [0.1805, 0.0518, 1, 0.1770, 0.0201, 0.2, 0.3456, 0.0218, 0.03],   # was 2 deg: p14-p16 pointed 0.6-1.3 deg off, PID 0.35)
    [0.2340, 1, 1, 0.1354, 1, 0.2, 0.3118, 0.0195, 0.03]], float)
WEIGHTS = np.array([  # climb height place slip tilt nose wobble motors power
    [0.40, 0.00, 0.00, 0.25, 0.00, 0.10, 0.15, 0.07, 0.03],   # take-off: rise at the wanted speed, straight up, calmly
    [0.10, 0.30, 0.25, 0.10, 0.00, 0.10, 0.10, 0.02, 0.03],   # hold: stay at the height and on the spot
    [0.13, 0.05, 0.00, 0.37, 0.25, 0.10, 0.05, 0.02, 0.03],   # move: do what the buttons ask, then stop soon (Albatross: tilt 0.3 deg worse)
    [0.30, 0.00, 0.00, 0.15, 0.00, 0.10, 0.10, 0.07, 0.03]])  # landing: sink at the wanted speed, straight down; plus the touchdown:
# speed onto the floor / the PID's, squared (0.3 m/s costs little, a fall a lot), charged once for the whole landing. Linear, a
# fall paid: it reached the floor and its points sooner
TOUCH_W, TOUCH_PID, LAND_STEPS = 0.25, 0.58, 2700  # TOUCH_PID 0.93 until 2026-12-23
# Take-off: how far past its height before the first stick, charged once at the first peak (true height), as the touchdown.
# Without it p13 went 6.8 cm past (PID 1.3) and its take-off formula still read "better": a second of height error is a
# small part of a flight. Per OVER_REF past, OVER_W x a take-off's steps (~2 s); straight from 0, capped at OVER_CAP so it
# stays below a crash (5 cm: 396 points, the cap 792; until p16 0.4: 3.7 cm past, PID 1.3).
# Buzzard: 0.9 and capped at 6.5 cm (0.6 and 10 until p21: worst 10% 5.4 cm, PID 3.8); the cap keeps it below a crash (772 points)
OVER_W, OVER_REF, OVER_CAP, TAKE_STEPS = 0.9, 0.05, 0.065, 660
TAKE_MAX_S = 7.0  # s from the motors starting: a take-off takes 3-6 (0.8 m, slowing down near it, spin-up included)


# Milestones (the user's idea, 2026-12-25): small points at every step show the way, these say what the goals are. Each is paid once, for:
# arriving at the take-off height (all of it at 0 cm past, none at OVER_CAP), standing still after each push of the stick, touching
# down softly (all of it at 0 m/s, none at the PID's TOUCH_PID). A good step pays ~1.3, all are well below a crash (CRASH)
ARRIVE_R, STOP_R, SOFT_R = 400.0, 150.0, 400.0


# Progressive training (the user's idea, 2026-12-24): whole flights first, the snapshots come in over PROGRESS (shares of the run).
# 20M with snapshots after whole flights made all four stages better (p24a -> p24); from step 0 they cost the take-off (p23).
# Simpler scoring at first did not help (p25).
PROGRESS = 0.5, 0.6
# Two phases (the user's idea, 2026-12-24), the way Albatross -> Buzzard went, still the best: first --easy (whole flights, a battery that hardly
# tires and never makes it land, simpler scoring: less weight on tilt and on going past the take-off height, none on power),
# then --start from it with the snapshots, the real battery and the full scoring. Networks are always compared on the real one.
EASY = np.array([  # climb height place slip tilt nose wobble motors power
    [0.40, 0.00, 0.00, 0.25, 0.00, 0.10, 0.15, 0.10, 0.00],
    [0.10, 0.30, 0.25, 0.10, 0.00, 0.10, 0.10, 0.05, 0.00],
    [0.15, 0.05, 0.00, 0.45, 0.15, 0.10, 0.05, 0.05, 0.00],
    [0.30, 0.00, 0.00, 0.15, 0.00, 0.10, 0.10, 0.10, 0.00]])
# The take-off charge grows up to 10 cm here, as Albatross's did. With 6.5 cm from the start (p23-Dove) nothing was gained by going 9 cm past
# rather than 15: 10-11% of Condor's and Dove's take-offs ended there, 2% of Buzzard's (the PID's copy starts with 16%).
EASY_OVER_W, EASY_OVER_CAP, EASY_DRAIN = 0.6, 0.10, 0.0006  # -, m, V/s


def stage_of(s, c):
    move = (pushed(s) | (s.stick_r != 0) | c.following | (holding(s) & ~s.hold.set)) & (s.phase == FLYING)
    return np.where(s.phase == TAKEOFF, 0, np.where(s.phase >= LANDING, 3, np.where(move, 2, 1)))


def errors(s, c, dduty, duty):
    """n x 9, in the order of TERMS, from the simulator's true state. duty: of each motor, dduty: how much it changed (n x 4)."""
    vz_cmd, eh = c._e[4], c._e[2]
    dz = np.where(c.following | (s.phase != FLYING), 0.0, c.z_hold - s.z)
    want = np.where(c.following | (s.phase != FLYING), vz_cmd, np.clip(dz, -0.4, 0.4))
    roll_ref, pitch_ref = c.targets(s)
    back, push = np.clip(s.hold.true_err, -0.3, 0.3), pushed(s)
    # Landing: counted against the wanted speed, so that not sinking costs as much just above the floor (0.12 m/s wanted) as
    # higher up (0.3). Until p12 hovering at 6 cm earned more than landing: 251 -> 200 of 256 landed once it flew well.
    slow = np.where(s.phase == LANDING, LAND_V[1] / np.maximum(np.abs(vz_cmd), LAND_V[0]), 1.0)
    return np.stack([
        np.abs(s.vz - want) * slow, np.abs(dz), np.hypot(*s.hold.true_err.T),
        np.where(push, 0.0, np.hypot(s.u - back[:, 0], s.v - back[:, 1])),
        np.where(push, np.hypot(roll_ref - s.roll, pitch_ref - s.pitch), 0.0),
        np.where(s.stick_r != 0, np.abs(s.r - S.YAW_TURN_RATE * s.stick_r) / 1.0, np.abs(eh) / 0.1),
        np.abs(s.p) + np.abs(s.q), np.abs(dduty).mean(1),
        # not below -0.1: sitting with the motors off must not pay
        np.clip(((duty / height.hover_duty(s.vmeas)[:, None]) ** 3).mean(1) - 1, -0.1, 0.5)], 1)


def formula(stage, x, easy=False):
    return ((EASY if easy else WEIGHTS)[stage] * x / PID_ERR[stage]).sum(1)


def points(J):
    """Reward per step: 2 = perfect, 1 = like the PID. Slower below -1, never flat down to -5: where it was flat the network
    gave up (height in p5b: climbed to 2.5 m; heading in p8: a few drones 100 deg off)."""
    return np.maximum(np.where(J > 3, -1 - 0.3 * (J - 3), 2 - J), -5)


# What a stage's formula counts for in the reward, so that a better formula pays the same as it adds to the score (STOCK, GOAL). The
# reward is per step and the stages last differently: until 2026-12-25 (Condor, Eagle) the same gain in score paid 4 times more in the
# take-off than in the landing. SHARE: part of the training steps in each stage, whole flights and with SNAP snapshots (Condor-1).
SHARE = np.array([[0.302, 0.150, 0.225, 0.233], [0.136, 0.187, 0.439, 0.179]])


def stage_pay(snap):
    share = SHARE[0] + (SHARE[1] - SHARE[0]) * min(snap / SNAP, 1)
    k = 1 / (STOCK - GOAL) / share
    return k * share.sum() / (k * share).sum()  # 1 on average: as much reward as before


def weighted(J, k):
    """Formula J counted k times. Perfect flight never pays more than LANDED_R (or landing slowly would pay), and a stage that
    counts less pays less than the others for good flying (at 1, the PID's, all pay the same), or dawdling in the take-off would pay."""
    return k * J + np.maximum(1 - k, 0)


def pushed(s):
    return (s.stick_x != 0) | (s.stick_y != 0)


def holding(s):
    """Sticks centred, floor in sight, high enough: stopping or staying on the spot."""
    return s.hold.view & ~pushed(s) & (s.below >= s.hold.MIN_M)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def mixer(T, R, P, Y):
    """Duty of FR, FL, RR, RL from thrust duty and pushes, with the firmware mixer's signs."""
    return np.stack([T - R + P + Y, T + R + P - Y, T - R - P - Y, T + R - P + Y], 1)


class Pilot:
    """Everything the network sees, and how its outputs become motor duties. Mirrors the firmware code to come."""

    def __init__(self, n):
        self.n, dt = n, DT
        self.z_hold = np.zeros(n)
        self.integ = np.zeros(n)
        self.ir = np.zeros(n)
        self.ip = np.zeros(n)
        self.iy = np.zeros(n)
        self.yaw_hold = np.zeros(n)
        self.was_press = np.zeros(n, bool)
        self.phase = np.zeros(n, int)
        self.braking = np.zeros(n, bool)
        self.brake_t = np.zeros(n)
        self.a_hist = np.zeros((n, HIST, N_ACT))  # [:, 0] = last output
        self.duty = np.zeros((n, 4))
        self.rate_prev, self.rate_d = np.zeros((n, 3)), np.zeros((n, 3))
        self.bin_len = round(BIN_S / dt)
        self.t_hist = np.zeros((THRUST_BINS * self.bin_len, n))  # ring of thrust outputs
        self.t_pos = 0
        self.z_past = np.zeros((n, round(max(Z_AGO) / dt) + 1))  # height readings, newest first

    def reset(self, m, s):
        self.rate_prev[m] = self.rate_d[m] = 0
        self.t_hist[:, m] = 0
        self.z_hold[m] = s.z_est[m]
        self.z_past[m] = s.z_est[m][:, None]
        self.yaw_hold[m] = s.yaw_m[m]
        for a in (self.integ, self.ir, self.ip, self.iy, self.brake_t):
            a[m] = 0
        self.was_press[m] = self.braking[m] = False
        self.phase[m] = s.phase[m]
        self.a_hist[m] = 0
        self.duty[m] = height.hover_duty(s.v_oc[m])[:, None]
        if hasattr(s, "phase"):  # on the floor: motors from standstill (e2e_start)
            self.duty[m & (s.phase == TAKEOFF)] = 0

    def targets(self, s):
        """Tilt targets: the sticks', or with them centred what the firmware's position hold would ask for. Then it is only
        a hint: the reward looks at where the drone is, not at this tilt."""
        return s.hold.refs(s)

    def obs(self, s):
        dt = DT
        roll_ref, pitch_ref = self.targets(s)
        er, ep = roll_ref - s.roll_m, pitch_ref - s.pitch_m
        turning = s.stick_r != 0
        self.yaw_hold = np.where(turning, s.yaw_m, self.yaw_hold)
        eh = wrap(self.yaw_hold - s.yaw_m)
        # height, like the firmware: the target follows the drone while the button is held and while braking after it
        pressing = np.abs(s.stick) >= 0.2
        arrived = (self.phase == TAKEOFF) & (s.phase == FLYING)  # take-off done: hold its height, not where it stops
        self.phase = s.phase.copy()
        released = self.was_press & ~pressing & ~arrived
        self.brake_t = np.where(released, 0.0, self.brake_t + dt)
        self.braking = ~pressing & (self.braking | released) & ~((np.abs(s.vz_est_n) < 0.05) | (self.brake_t > 400 * DT))
        self.was_press = pressing
        # the firmware's limits (flight_control.cpp): 25 cm from what is below, 1.5 m high, 1.1 m from what is below
        high = (s.phase == FLYING) & ((s.z_est > 1.5) | (s.below > 1.1))
        low = (s.below < 0.25) & (s.stick > -0.2) & ~high
        following = self.following = pressing | self.braking | low | high
        self.z_hold = np.where(following, s.z_est, np.where(arrived, s.take_alt, self.z_hold))
        vz_cmd = np.where(low, np.maximum(s.vz_cmd, 0.15), np.where(high, np.minimum(s.vz_cmd, -0.15), s.vz_cmd))
        e = self.z_hold - s.z_est
        # error memory: what the PID's integrals hold, from the first step, as firmware/src/nn_core.hpp keeps them (the drone
        # cannot tell it is on the floor; until 2026-12-23 training emptied them there from the sim's truth)
        r_ref = np.where(turning, S.YAW_TURN_RATE * s.stick_r, np.clip(S.YAW_HOLD_KP * eh, -S.YAW_HOLD_MAX, S.YAW_HOLD_MAX))
        vz_ref = np.where(following, vz_cmd, ALT_KP * e)
        self.ir = np.clip(self.ir + (ANGLE_KP * er - s.p_m) * dt, -I_RP_MAX, I_RP_MAX)
        self.ip = np.clip(self.ip + (ANGLE_KP * ep - s.q_m) * dt, -I_RP_MAX, I_RP_MAX)
        self.iy = np.clip(self.iy + (r_ref - s.r_m) * dt, -I_YAW_MAX, I_YAW_MAX)
        self.integ = np.clip(self.integ + (vz_ref - s.vz_est_n) * dt, -I_VZ_MAX, I_VZ_MAX)
        rate = np.stack([s.p_m, s.q_m, s.r_m], 1)
        self.rate_d += ((rate - self.rate_prev) / dt - self.rate_d) * dt / (dt + 0.005)  # rotation acceleration (the PID's D)
        self.rate_prev = rate
        bins = np.roll(self.t_hist, -self.t_pos, 0).reshape(THRUST_BINS, self.bin_len, -1).mean(1).T  # oldest first
        self.z_past = np.concatenate([s.z_est[:, None], self.z_past[:, :-1]], 1)
        dz = np.stack([s.z_est - self.z_past[:, round(t / dt)] for t in Z_AGO], 1)
        self._e = (er, ep, eh, e, vz_cmd)
        return np.concatenate([np.stack([
            roll_ref / 0.2, pitch_ref / 0.2, np.clip(er / 0.2, -3, 3), np.clip(ep / 0.2, -3, 3),
            np.clip(s.p_m / 3, -3, 3), np.clip(s.q_m / 3, -3, 3), np.clip(s.r_m / 3, -3, 3),
            s.stick_r, np.clip(eh / NOSE_SCALE, -5, 5),
            np.clip(e / 0.3, -3, 3), np.clip(s.vz_est_n / 0.5, -3, 3), vz_cmd / height.PILOT_VZ,
            following.astype(float), self.integ / 0.3, (s.vmeas - 3.8) / 0.3,
            self.ir, self.ip, self.iy / I_YAW_SCALE, np.clip((s.acc_m - 1) / 0.2, -3, 3)], 1),
            np.clip(self.rate_d / 50, -3, 3), bins, self.a_hist.reshape(self.n, -1),
            np.clip(dz / 0.2, -3, 3), np.clip(s.hold.vel / 0.3, -3, 3), np.clip(s.hold.err / 0.2, -3, 3),
            s.hold.view[:, None], s.hold.set[:, None]], 1).astype(np.float32)

    @property
    def a_prev(self):
        return self.a_hist[:, 0]

    @a_prev.setter
    def a_prev(self, a):
        """Record a new output: the history shifts by one (the motors still carry the last few, ~30 ms of lag)."""
        self.a_hist = np.concatenate([np.asarray(a, dtype=float)[:, None], self.a_hist[:, :-1]], 1)
        self.t_hist[self.t_pos] = np.asarray(a)[:, 0]
        self.t_pos = (self.t_pos + 1) % len(self.t_hist)

    def to_duty(self, a, s):
        a = np.clip(a, -1, 1)
        T = height.hover_duty(s.vmeas) * (1 + LIM_T * a[:, 0])
        return mixer(T, LIM_RP * a[:, 1], LIM_RP * a[:, 2], LIM_Y * a[:, 3])

    def filt(self, target):
        self.duty = self.duty * 0.003 / (0.003 + DT) + target * DT / (0.003 + DT)
        return np.clip(self.duty, 0.0, 0.95)

    @staticmethod
    def from_duty(duty4, s):
        """Inverse of to_duty: the action that the firmware PID's motor duties correspond to (for the warm start)."""
        fr, fl, rr, rl = duty4.T
        T = duty4.mean(1)
        return np.clip(np.stack([(T / height.hover_duty(s.vmeas) - 1) / LIM_T,
                                 (fl + rl - fr - rr) / 4 / LIM_RP,
                                 (fr + fl - rr - rl) / 4 / LIM_RP,
                                 (fr + rl - fl - rr) / 4 / LIM_Y], 1), -1, 1)


MILD = 0.3  # difficulty of the "normal" stage: the problems are there, but small


def apply_issues(s, m, d, rng):
    """The problems from the logs. Tired batteries are normal flying: always in full. The rest at difficulty d (0 = clean drone,
    1 = full), fewer and smaller when mild: see the table in the README."""
    k = m.sum()
    if k == 0:
        return
    s.r_bat[m] *= rng.uniform(1, 1.5, k)                                        # battery sags harder (real: <= 1.5x)
    s.v_oc[m] = np.where(rng.random(k) < 0.3, rng.uniform(3.5, 3.65, k), s.v_oc[m])  # tired battery (real flights to 3.43 V loaded)
    s.v_oc[m] = np.maximum(s.v_oc[m], TAKE_V_MIN + s.r_bat[m] * 4 * (height.hover_duty(TAKE_V_MIN) - 0.6))  # or it would not take off
    s.hit_k = d                                                                 # kicks
    if d <= 0:
        return
    weak = rng.random(k) < 0.25 * d  # one weak motor (damaged prop, hair): 75-90% when full
    km = s.k_mot[m]
    idx = rng.integers(0, 4, k)
    km[np.arange(k)[weak], idx[weak]] *= 1 - d * rng.uniform(0.1, 0.25, weak.sum())
    s.k_mot[m] = km
    s.off_r[m] = np.radians(rng.uniform(-2, 2, k) * d)                          # level calibration error
    s.off_p[m] = np.radians(rng.uniform(-2, 2, k) * d)
    s.air_sd[m] *= rng.uniform(0.5, 1 + d, k)                                   # air
    s.bias_p[m] *= 1 + d
    s.bias_q[m] *= 1 + d


class PilotEnv(VecEnv):
    def __init__(self, n=64, seed=0):
        self.s = S.Sim3D(n, seed, randomize=True, hits=False)
        self.s.delay_range = DELAY
        self.s.lag_range = HEIGHT_LAG
        self.s.surfaces = True
        self.c = Pilot(n)
        self.rng = np.random.default_rng(seed + 1)
        self.difficulty = 0.0
        self.snap = SNAP  # share of snapshots; 0 for the warm start, which copies the PID on whole flights
        self.easy = False
        self.anchor_w, self.anchor = 0.0, None  # frozen weights of the PID copy (train())
        super().__init__(n, spaces.Box(-5, 5, (N_OBS + N_PRIV,), np.float32), spaces.Box(-1, 1, (N_ACT,), np.float32))
        self.ep_ret = np.zeros(n)
        self.ep_len = np.zeros(n, int)
        # The first flight of each drone ends at a random time. Until p11 all started and ended together, so every batch (3 s)
        # was all take-offs, or all hovering, or all landings, and each undid part of the last.
        self.limit = self.rng.uniform(1.0, EPISODE_S, n)
        self.last_duty = np.zeros((n, 4))
        self.down_t = np.zeros(n)  # s since it landed: the flight ends soon after, sitting there teaches nothing
        self.s.top, self.s.over_open = np.zeros(n), np.ones(n, bool)  # take-off: highest so far, until charged (OVER_W)
        self.stop_due, self.soft_due = np.zeros(n, bool), np.ones(n, bool)  # milestones still to be earned

    def _reset(self, m):
        self.s.reset(m)
        apply_issues(self.s, m, self.difficulty, self.rng)
        self.s.hits = self.difficulty > 0  # as hard as the difficulty (hit_k)
        if self.easy:
            self.s.drain[m] = EASY_DRAIN
        e2e_start(self.s, m, self.rng)
        snap = m & (self.rng.random(self.num_envs) < self.snap)
        if snap.any():
            snap_start(self.s, snap, self.rng)
        self.s.pilot()
        e2e_sticks(self.s)
        self.c.reset(m, self.s)
        if snap.any():
            snap_memory(self.s, self.c, snap, self.rng)
        self.s.top[m], self.s.over_open[m] = 0, ~snap[m]  # the take-off charge: only for those that take off
        self.stop_due[m], self.soft_due[m] = False, True
        self.length = np.where(m, np.where(snap, self.rng.uniform(*SNAP_S, self.num_envs), EPISODE_S), getattr(self, "length", EPISODE_S))

    def reset(self):
        self._reset(np.ones(self.num_envs, bool))
        self._obs = self.c.obs(self.s)
        return np.concatenate([self._obs, truth(self.s, self.c, EASY_OVER_CAP if self.easy else None)], 1)

    def step_async(self, actions):
        self._a = actions

    def step_wait(self):
        s, c = self.s, self.c
        a = np.clip(self._a, -1, 1)
        s.pilot()
        duty = c.filt(c.to_duty(a, s))
        e2e_sticks(s)
        duty = np.where((s.phase == LANDED)[:, None], 0.0, duty)  # the firmware cut the motors
        was_up, vz = ~s.on_ground, s.vz.copy()
        crashed = s.step4(duty)
        touch = np.where(was_up & s.on_ground & (s.t > 1), np.maximum(-vz, 0), 0.0)
        c.a_prev = a  # before the observation: like on the drone, it sees the output it just sent
        obs = c.obs(s)
        stage = stage_of(s, c)
        x = errors(s, c, duty - self.last_duty, duty)
        self.last_duty = duty
        self.J = formula(stage, x, self.easy)
        # rising slower than wanted near the take-off height costs as much as lower down, as in the landing (errors()): stopping
        # 10 cm under it paid as much as arriving. Only here, not in errors(): the score is made of those
        vz_cmd = c._e[4]
        lag = np.where(s.phase == TAKEOFF, (TAKE_V[1] / np.maximum(vz_cmd, TAKE_V[0]) - 1) * np.maximum(vz_cmd - s.vz, 0), 0.0)
        rew = points(weighted(self.J, stage_pay(self.snap)[stage]) + WEIGHTS[0, 0] * lag / PID_ERR[0, 0])
        if self.anchor is not None:
            rew = rew - ANCHOR_W * self.anchor_w * ((a - np.clip(nn_forward(self.anchor, self._obs), -1, 1)) ** 2).sum(1)
        # no points for being level and calm on the floor: some of p9's drones never took off. Nor for lingering under its
        # height: the take-off formula has no place / height terms, so hovering 5 cm under (never arriving) beat arriving
        rew = np.where((s.phase == TAKEOFF) & ((s.on_ground & (s.t > 0.5)) | (s.t > TAKE_MAX_S)), np.minimum(rew, 0.0), rew)
        rew = np.where(s.phase == LANDED, LANDED_R, rew) - CRASH * crashed - TOUCH_W * LAND_STEPS * (touch / TOUCH_PID) ** 2
        # take-off past its height: charged at the first peak, or when a stick / step ends the take-off first (as run())
        first = (s.phase == TAKEOFF) | ((s.phase == FLYING) & (s.stick == 0) & (s.surf == 0))
        s.top = np.where(s.over_open, np.maximum(s.top, s.z), s.top)
        end = s.over_open & (~first | ((s.phase == FLYING) & (s.vz < 0)) | crashed)
        over = np.where(end & ~crashed, np.clip(s.top - s.take_alt, 0, EASY_OVER_CAP if self.easy else OVER_CAP), 0.0)
        rew = rew - (EASY_OVER_W if self.easy else OVER_W) * TAKE_STEPS * over / OVER_REF
        s.over_open &= ~end
        cap = EASY_OVER_CAP if self.easy else OVER_CAP
        rew = rew + ARRIVE_R * (end & ~crashed & (s.phase == FLYING)) * (1 - over / cap)
        self.stop_due = (self.stop_due | pushed(s)) & (s.phase == FLYING)
        stopped = self.stop_due & s.hold.set & ~crashed
        self.stop_due &= ~stopped
        down = self.soft_due & (s.phase == LANDED) & s.on_ground & ~crashed
        self.soft_due &= ~down
        rew = rew + STOP_R * stopped + SOFT_R * down * np.clip(1 - touch / TOUCH_PID, 0, 1)
        self.ep_ret += rew
        self.ep_len += 1
        self.down_t = np.where(s.phase == LANDED, self.down_t + DT, 0.0)
        done = crashed | (s.t >= self.limit) | (self.down_t > DOWN_S)
        infos = [{} for _ in range(self.num_envs)]
        full = np.concatenate([obs, truth(s, c, EASY_OVER_CAP if self.easy else None)], 1)
        if done.any():
            for i in np.flatnonzero(done):
                infos[i] = {"terminal_observation": full[i].copy(), "TimeLimit.truncated": not crashed[i],
                            "episode": {"r": self.ep_ret[i], "l": self.ep_len[i]}}
            self.ep_ret[done] = 0
            self.ep_len[done] = 0
            s.t[done] = 0
            self.down_t[done] = 0
            self._reset(done)
            self.limit[done] = self.length[done]
            self.last_duty[done] = c.duty[done]
            # obs() also advances the error memory: undo that for the drones still flying
            keep = {k: v.copy() for k, v in vars(c).items() if isinstance(v, np.ndarray) and v.shape[0] == self.num_envs}
            obs[done] = c.obs(s)[done]
            for k, v in keep.items():
                getattr(c, k)[~done] = v[~done]
            full[done] = np.concatenate([obs, truth(s, c, EASY_OVER_CAP if self.easy else None)], 1)[done]
        self._obs = obs
        return full, (rew * REW_SCALE).astype(np.float32), done, infos

    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [getattr(self, name)] * self.num_envs

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, *a, **k):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [seed] * self.num_envs


class DelayRamp(BaseCallback):
    """Extra delay ramps in from DELAY[0] to DELAY[1] over the first half, the late height reading too."""

    def __init__(self, total):
        super().__init__()
        self.total = total

    def _on_step(self):
        hi = DELAY[0] + (DELAY[1] - DELAY[0]) * min(1.0, self.num_timesteps / (0.5 * self.total))
        # more and more drones get it. Rounded (until 2026-12-25) it came for all at once at a quarter of the run: -20% reward
        self.training_env.s.delay_range = (DELAY[0], hi if hi % 1 else int(hi))
        lo, top = HEIGHT_LAG
        self.training_env.s.lag_range = (lo, lo + (top - lo) * min(1.0, self.num_timesteps / (0.5 * self.total)))
        return True


class Progressive(BaseCallback):
    """Whole flights at first; the snapshots come in over PROGRESS."""

    def __init__(self, total, snap):
        super().__init__()
        self.total, self.snap = total, snap

    def _on_training_start(self):
        self._on_step()

    def _on_step(self):
        a, b = PROGRESS
        k = float(np.clip((self.num_timesteps / self.total - a) / (b - a), 0, 1))
        self.training_env.snap = k * self.snap
        self.logger.record("train/snap", k * self.snap)
        return True


class Curriculum(BaseCallback):
    """Problems ramp in over the first 60% of training: up to MILD in the normal stage, from there to full in the extreme one."""

    def __init__(self, total, stage):
        super().__init__()
        self.total, (self.lo, self.hi) = total, STAGE_D[stage]

    def _on_step(self):
        self.training_env.difficulty = self.lo + (self.hi - self.lo) * min(1.0, self.num_timesteps / (0.6 * self.total))
        return True


# Two trainings (the user's plan, 2026-12-17): first normal flying (furniture, tired batteries, late sensors, the rest mild), then
# the extreme one continues from that network (train --stage extreme --start NORMAL.zip). Until p17 all came at once.
STAGE_D = {"normal": (0.0, MILD), "extreme": (MILD, 1.0)}
STAGE_TESTS = {"normal": ("randomised drones", "normal flying"), "extreme": ("+ weak motor / sag / calibration / air", "+ hits")}


def pid_errors():
    """What PID_ERR and TOUCH_PID are made of: run again after changing the simulator, the PID or the stages."""
    rs = [run("pid", seed=sd, lag=HEIGHT_LAG, **SCENARIOS[k]) for sd in (31, 32) for k in ("+ weak motor / sag / calibration / air", "+ hits")]
    return np.mean([r["x"] for r in rs], 0), float(np.mean([r["touch"] for r in rs]))


# KeepBest: what a crash in 256 flights costs against 0.1 of a formula (= 1). It was 1 until Dove: 2-3 unlucky crashes hid better flying
# (its second phase kept the network of 2M steps, the one of 20M was better in all four stages).
CRASH_COST = 0.3


class KeepBest(BaseCallback):
    """Every `every` steps: fly the stage's scenarios in the sim and save the network if it is the best so far.
    PPO can get worse with more training (h4L collapsed after 8M steps), so the end of a run is not the result."""

    def __init__(self, every, path, farm_, stage):
        super().__init__()
        self.farm, self.stage = farm_, stage
        self.every, self.path, self.next, self.best = every, path, every, None

    def _on_step(self):
        if self.num_timesteps < self.next:
            return True
        while self.next <= self.num_timesteps:
            self.next += self.every
        w = policy_weights(self.model.policy)
        hard = [SCENARIOS[k] for k in STAGE_TESTS[self.stage]]
        jobs = lambda **kw: ([dict(seed=8 + q, **LONG, **kw) for q in range(EVAL_SEEDS)]
                             + [dict(seed=7 + 50 * q, lag=HEIGHT_LAG, **k, **kw) for k in hard for q in range(EVAL_SEEDS)])
        r = self.farm.runs(jobs(ctl="nn", w=w, delay=DELAY))
        far, r = sum(x["crashes"] for x in r[:EVAL_SEEDS]), r[EVAL_SEEDS:]
        crashes = sum(x["crashes"] for x in r)
        missed = sum(128 - x["crashes"] - x["landed"] for x in r)  # up but never landed
        if not hasattr(self, "pid"):
            self.pid = self.farm.runs(jobs(ctl="pid"))
            print(f"PID: {sum(x['crashes'] for x in self.pid[EVAL_SEEDS:])}/{128 * len(r)} crashed, 50 s flights "
                  f"{sum(x['crashes'] for x in self.pid[:EVAL_SEEDS])}/{128 * EVAL_SEEDS}")
            self.pid = self.pid[EVAL_SEEDS:]
        J, P = np.mean([x["J"] for x in r], 0), np.mean([x["J"] for x in self.pid], 0)
        rel = J / P  # per stage, 1 = as good as the PID on the same flights
        score = CRASH_COST * (crashes + far + 0.5 * missed) / EVAL_SEEDS + 10 * float(np.mean(np.minimum(np.nan_to_num(rel, nan=3.0), 3.0)))  # lower is better
        best = self.best is None or score < self.best
        print(f"eval {self.num_timesteps / 1e6:.1f}M: crashes {crashes}/{128 * len(r)}, landed {sum(x['landed'] for x in r)}, 50 s flights {far}/{128 * EVAL_SEEDS} crashed | vs PID (1 = same, lower is better): "
              + ", ".join(f"{k} {v:.2f}" for k, v in zip(STAGES, rel)) + f" | score {score:.1f}{'  <- best, saved' if best else ''}", flush=True)
        now = scores(dict(J=J, crashes=crashes), 128 * len(r))  # the curve to look at: always the same flights, unlike ep_rew_mean
        print("     score (0 = stock drone, 1 = goal): " + ", ".join(f"{k} {v:.2f}" for k, v in now.items()), flush=True)
        worst = [(rel_x, STAGES[q], TERMS[k]) for q in range(4) for k in range(len(TERMS)) if WEIGHTS[q, k] > 0
                 for rel_x in [WEIGHTS[q, k] * (np.mean([x["x"][q, k] for x in r]) - np.mean([x["x"][q, k] for x in self.pid])) / PID_ERR[q, k]]]
        print("     loses most on: " + ", ".join(f"{a} {b} {v:+.2f}" for v, a, b in sorted(worst)[::-1][:3])
              + "; gains most on: " + ", ".join(f"{a} {b} {v:+.2f}" for v, a, b in sorted(worst)[:3]), flush=True)
        if best:
            self.best = score
            self.model.save(self.path)
        return True


def teacher_step(pid, s, took_off):
    """The warm start's teacher: the firmware PID chain (FirmwarePID3D) flying the network's own take-off and landing
    speeds. Empty on the floor at first, as the firmware keeps it; at the end of the take-off it holds the take-off height, as the
    network is asked to (Pilot.obs) and the firmware's hop does. Left to brake as after the up button, the PID held where
    it stopped, ~9 cm higher, and its copy started 1.9x worse in hold. took_off: drones in TAKEOFF before e2e_sticks."""
    # empty on the floor only for the first 1000 loops, as the firmware (FirmwareFlight: count < 1000): kept empty for good,
    # 7-10% of the drones on tired batteries never left the floor (hover thrust estimated low, nothing to build it up)
    floor = s.on_ground & (s.t < 1000 / S.LOOP_HZ)
    if floor.any():
        pid.reset(floor, s)
    arrived = took_off & (s.phase == FLYING)
    pid.height.alt_ref[arrived], pid.height.state[arrived] = s.take_alt[arrived], 0
    pid.height.alt.reset(arrived)
    return pid(s)


def pid_examples(env, seconds=200.0):
    """Behaviour cloning: the network's mean action learns to copy the simulated firmware PID. The PID flies while random
    pushes are added to its outputs (a different strength per drone), so the copy also sees how it corrects errors, and
    cannot just repeat its own last output."""
    s, c, n = env.s, env.c, env.num_envs
    pid = P.FirmwarePID3D(n)
    m = np.ones(n, bool)
    s.delay_range = (0, 0)
    env.reset()
    pid.reset(m, s)
    X, Y = [], []
    push, size, rng = np.zeros((n, N_ACT)), np.linspace(0, 1, n)[:, None] * np.array([0.5, 0.35, 0.35, 0.35]), np.random.default_rng(5)
    for k in range(int(seconds * S.LOOP_HZ)):
        push += -push * 0.075 + size * np.sqrt(0.145) * rng.normal(0, 1, push.shape)  # ~40 ms long
        x = c.obs(s)
        s.pilot()
        took_off = s.phase == TAKEOFF
        e2e_sticks(s)
        d = teacher_step(pid, s, took_off)
        y = Pilot.from_duty(d, s)  # the PID's answer right after this observation
        d = np.clip(d + mixer(height.hover_duty(s.vmeas) * LIM_T * push[:, 0], LIM_RP * push[:, 1], LIM_RP * push[:, 2],
                              LIM_Y * push[:, 3]), 0, 0.95)
        dead = s.step4(np.where((s.phase == LANDED)[:, None], 0.0, d))
        use = s.phase != LANDED
        X.append(x[use])
        Y.append(y[use])
        c.a_prev = np.clip(y + push, -1, 1)
        done = dead | (s.t >= EPISODE_S)
        if done.any():  # only the finished ones
            s.t[done] = 0
            env._reset(done)
            pid.reset(done, s)
    return torch.as_tensor(np.concatenate(X)), torch.as_tensor(np.concatenate(Y), dtype=torch.float32)


def warm_start(model, env, data=None):
    """The network becomes a copy of the simulated PID (pid_examples)."""
    X, Y = data or pid_examples(env)
    p = model.policy
    params = list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    for i in range(15000):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1 - i / 15000) + 1e-5
        b = torch.randint(0, len(X), (2048,))
        mean = p.action_net(p.mlp_extractor.policy_net(X[b]))
        loss = ((mean - Y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"warm start: copied the simulated PID on {len(X)} samples, error {loss.item():.4f}")


class TwoViews(MlpExtractor):
    """The pilot sees only its sensors (first N_OBS numbers), the critic also the truth."""

    def __init__(self, dim, net_arch, activation_fn, device):
        super().__init__(dim, net_arch, activation_fn, device)
        pilot = MlpExtractor(N_OBS, net_arch, activation_fn, device)
        self.policy_net = pilot.policy_net

    def forward_actor(self, x):
        return self.policy_net(x[:, :N_OBS])


class PilotPolicy(ActorCriticPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = TwoViews(self.features_dim, self.net_arch, self.activation_fn, self.device)


class FarmEnv(VecEnv):
    """Stands for the drones in the workers: holds the settings the callbacks change."""

    def __init__(self, farm_):
        super().__init__(DRONES, spaces.Box(-5, 5, (N_OBS + N_PRIV,), np.float32), spaces.Box(-1, 1, (N_ACT,), np.float32))
        self.farm, self.difficulty, self.anchor_w, self.anchor, self.snap, self.easy = farm_, 0.0, 0.0, None, SNAP, False
        self.s = types.SimpleNamespace(delay_range=DELAY, lag_range=HEIGHT_LAG)

    def collect(self, w, std):
        out = self.farm.collect(w=w, std=std, T=ROUND, difficulty=self.difficulty, anchor_w=self.anchor_w, anchor=self.anchor,
                                delay_range=self.s.delay_range, lag_range=self.s.lag_range, snap=self.snap, easy=self.easy)
        O, A, L, W, D = (np.concatenate([o[k] for o in out], 1) for k in range(5))
        cut = [(t, i + q * farm.SHARD, x) for q, o in enumerate(out) for t, i, x in o[6]]
        return O, A, L, W, D, np.concatenate([o[5] for o in out]), cut, [e for o in out for e in o[7]]

    def reset(self):
        return np.zeros((self.num_envs, *self.observation_space.shape), np.float32)  # the real ones start in the workers

    def step_async(self, actions):
        raise NotImplementedError("the workers fly whole rounds: collect()")

    def step_wait(self):
        raise NotImplementedError

    close, get_attr, set_attr = PilotEnv.close, PilotEnv.get_attr, PilotEnv.set_attr
    env_method, env_is_wrapped, seed = PilotEnv.env_method, PilotEnv.env_is_wrapped, PilotEnv.seed


LR_END = 0.2  # the learning rate at the end of the run, as a share of the start's


class FarmPPO(PPO):
    """PPO whose rounds are flown by the workers, network included; here only the critic's values and the learning."""

    def collect_rollouts(self, env, callback, buf, n_rollout_steps):
        self.policy.set_training_mode(False)
        callback.on_rollout_start()
        w = [(W.astype(np.float32), b.astype(np.float32)) for W, b in policy_weights(self.policy)]
        O, A, L, W, D, last, cut, eps = env.collect(w, self.policy.log_std.detach().exp().cpu().numpy())
        with torch.no_grad():
            value = lambda x: self.policy.predict_values(torch.as_tensor(x, device=self.device)).flatten().cpu().numpy()
            V, v_last = value(O.reshape(-1, O.shape[2])).reshape(D.shape), value(last)
            if cut:  # the flight was ended by the clock, not by a crash: what would have come still counts
                v = value(np.stack([x for _, _, x in cut]))
                W[[t for t, _, _ in cut], [i for _, i, _ in cut]] += self.gamma * v
        buf.reset()
        buf.observations[:], buf.actions[:], buf.log_probs[:], buf.rewards[:], buf.values[:] = O, A, L, W, V
        buf.episode_starts[0], buf.episode_starts[1:] = self._last_episode_starts, D[:-1]
        buf.pos, buf.full = buf.buffer_size, True
        buf.compute_returns_and_advantage(torch.as_tensor(v_last), D[-1])
        self._last_episode_starts = D[-1]
        self.num_timesteps += D.size
        self.ep_info_buffer.extend(eps)
        callback.update_locals(locals())
        go_on = callback.on_step()
        callback.on_rollout_end()
        return go_on

    def train(self):
        """SB3's PPO.train(), with the whole round on the learning device from the start: copying every batch cost more than
        learning from it. Unlike SB3's: when the pilot has changed enough for this round (target_kl) only the pilot stops, the critic
        goes through all its batches; their gradients are clipped apart; the pilot's steps shrink over the run (LR_END).
        Until 2026-12-24 (p25) the critic stopped too, often after 3-12 of 80 batches and just when it was most wrong."""
        self.policy.set_training_mode(True)
        buf, p, dev = self.rollout_buffer, self.policy, self.device
        X, A, L, G, Q = (torch.as_tensor(x.reshape(-1, *x.shape[2:]), dtype=torch.float32, device=dev)
                         for x in (buf.observations, buf.actions, buf.log_probs, buf.advantages, buf.returns))
        clip, n, log, v_log, go_on = self.clip_range(self._current_progress_remaining), len(X), [], [], True
        critic = [*p.mlp_extractor.value_net.parameters(), *p.value_net.parameters()]
        pilot = [*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters(), p.log_std]
        lr = self.lr_schedule(1) * (LR_END + (1 - LR_END) * self._current_progress_remaining)
        for g in p.optimizer.param_groups:
            g["lr"] = lr
        for _ in range(self.n_epochs):
            for idx in torch.randperm(n, device=dev).split(self.batch_size):
                if go_on:
                    v, lp, ent = p.evaluate_actions(X[idx], A[idx])
                    adv, d = G[idx], lp - L[idx]
                    adv, ratio = (adv - adv.mean()) / (adv.std() + 1e-8), d.exp()
                    gain = torch.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                    with torch.no_grad():
                        stats = torch.stack([((ratio - 1) - d).mean(), -gain, ((ratio - 1).abs() > clip).float().mean()])
                    log.append(stats.tolist())
                    if self.target_kl is not None and log[-1][0] > 1.5 * self.target_kl:  # the pilot changed enough for this round
                        go_on = False
                else:
                    v = p.predict_values(X[idx])
                v_loss = ((Q[idx] - v.flatten()) ** 2).mean()
                v_log.append(v_loss.detach())
                p.optimizer.zero_grad()  # to None: the optimizer leaves a pilot without gradients as it is
                (self.vf_coef * v_loss + (-gain - self.ent_coef * ent.mean() if go_on else 0)).backward()
                for part in (pilot, critic):
                    torch.nn.utils.clip_grad_norm_(part, self.max_grad_norm)
                p.optimizer.step()
        self._n_updates += self.n_epochs
        for k, v in zip(("approx_kl", "policy_gradient_loss", "clip_fraction"), np.mean(log, 0)):
            self.logger.record("train/" + k, float(v))
        self.logger.record("train/value_loss", float(torch.stack(v_log).mean()) if v_log else 0.0)
        self.logger.record("train/batches", len(log))
        self.logger.record("train/std", float(p.log_std.exp().mean()))
        self.logger.record("train/explained_variance", float(1 - np.var(buf.returns - buf.values) / (np.var(buf.returns) + 1e-9)))


def policy_weights(p):
    layers = [m for m in p.mlp_extractor.policy_net if hasattr(m, "weight")] + [p.action_net]
    return [(l.weight.detach().cpu().numpy(), l.bias.detach().cpu().numpy()) for l in layers]


def new_model(env, hidden=64, device="cpu"):
    return FarmPPO(PilotPolicy, env, n_steps=ROUND, batch_size=8192, n_epochs=5, learning_rate=2e-4, gamma=GAMMA,
                   gae_lambda=GAE, clip_range=0.2, target_kl=TARGET_KL, verbose=1, device=device,
                   policy_kwargs=dict(net_arch=dict(pi=[hidden, hidden], vf=[256, 256])))


def set_exploration(model):
    with torch.no_grad():
        model.policy.log_std[:] = torch.log(torch.tensor(EXPLORE))


class FromPid(BaseCallback):
    """The PID copy stays as it is while the critic learns to judge it (CRITIC_STEPS: an untrained critic would push
    it in random directions); then it improves, held near the PID copy by a cost that fades out (ANCHOR)."""

    def __init__(self, total, critic_steps=CRITIC_STEPS):
        super().__init__()
        self.total, self.critic_steps = total, critic_steps

    def _on_step(self):
        f = min(1.0, self.num_timesteps / (0.5 * self.total))
        self.training_env.anchor_w = ANCHOR[0] + (ANCHOR[1] - ANCHOR[0]) * f
        learn, p = self.num_timesteps >= self.critic_steps, self.model.policy
        for q in [*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters(), p.log_std]:
            q.requires_grad_(learn)
        return True


def train(steps, path, stage="normal", start=None, snap=SNAP, progressive=False, seed=0, easy=False):
    """Warm start + curriculum. `path` ends up as the best network seen by KeepBest, not the last one. With `start` it
    continues from that network instead of a copy of the PID, held near it at first. Runs are set by steps, not time."""
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0, f = time.time(), farm.Farm(DRONES, seed)
    env = FarmEnv(f)
    env.snap, env.easy = (0.0 if easy else snap), easy
    device = farm.fastest_device(lambda: new_model(env).policy, N_OBS + N_PRIV, N_ACT, 8192)
    print(f"{f.n} worker processes flying {DRONES} drones, learning on {device}", flush=True)
    copy = start
    if not start:
        teacher = PilotEnv(256, 1000 * seed)
        teacher.s.lag_range, teacher.difficulty, teacher.snap = HEIGHT_LAG, STAGE_D[stage][1] / 2, 0
        model = new_model(env)  # the copying uses small batches: fastest on the processor
        warm_start(model, teacher, pid_examples(teacher, 50.0))
        copy = path.with_name(path.stem + "_pidcopy.zip")
        model.save(copy)
    env.anchor = mlp_weights(copy)
    model = FarmPPO.load(copy, env=env, device=device)
    set_exploration(model)
    names = STAGE_TESTS[stage]  # the bar to beat
    for k, r in zip(names, f.runs([dict(ctl="pid", lag=HEIGHT_LAG, **SCENARIOS[k]) for k in names])):
        print(f"PID, {k}: " + ", ".join(f"{a} {v:.2f}" for a, v in zip(STAGES, r["J"])) + " | "
              + ", ".join(f"{a} {v:.2f}" for a, v in r.items() if np.isscalar(v)), flush=True)
    kb = KeepBest(EVAL_EVERY, path, f, stage)
    kb.model, kb.num_timesteps, kb.next = model, 0, 0
    kb._on_step()  # the copy is the first "best"
    print(f"preparation took {time.time() - t0:.0f} s", flush=True)
    t1 = time.time()
    model.learn(int(steps), callback=[FromPid(steps), Curriculum(steps, stage), DelayRamp(1 if start else steps), kb]
                + ([Progressive(steps, snap)] if progressive else []))
    model.save(path.with_name(path.stem + "_last.zip"))
    print(f"best saved as {path}; {model.num_timesteps / 1e6:.1f}M steps in {time.time() - t1:.0f} s, "
          f"{model.num_timesteps / (time.time() - t1) / 1e3:.0f}k steps/s with the checks", flush=True)
    f.close()


def mlp_weights(path):
    return policy_weights(PPO.load(path, device="cpu").policy)


def nn_forward(w, x):
    for k, (W, b) in enumerate(w):
        x = x @ W.T + b
        if k < len(w) - 1:
            x = np.tanh(x)
    return x


SCENARIOS = {
    "randomised drones": dict(randomize=True, d=0.0, hits=False),
    "normal flying": dict(randomize=True, d=MILD, hits=True),
    "+ weak motor / sag / calibration / air": dict(randomize=True, d=1.0, hits=False),
    "+ hits": dict(randomize=True, d=1.0, hits=True),
}


LONG = dict(n=128, lag=HEIGHT_LAG, seconds=50, land_at=42, randomize=True, d=0.0, hits=False)  # KeepBest: rare moments show


def run(ctl, n=128, seed=7, randomize=True, d=0.0, hits=False, seconds=22.0, w=None, delay=(0, 0), lag=(0, 0), land_at=None):
    """Whole flights (take-off, sticks, landing) by the firmware PID ("pid"), the maker's ("original"), a network ("nn", weights w), or the warm
    start's teacher ("teacher": the PID flying the network's take-off and landing, teacher_step), measured."""
    s = S.Sim3D(n, seed, randomize=randomize, hits=hits)
    s.delay_range, s.lag_range = delay, lag
    s.surfaces = True
    m = np.ones(n, bool)
    s.reset(m)
    apply_issues(s, m, d, np.random.default_rng(seed))
    e2e_start(s, m, np.random.default_rng(seed + 1))
    if land_at:
        s.land_at[:] = land_at
    s.pilot()
    c = Pilot(n)
    c.reset(m, s)
    cut = CUT_M
    if ctl in ("pid", "original"):
        pid, cut = (P.FirmwareFlight if ctl == "pid" else P.OriginalFlight)(n), 0.10  # the firmware's landing cuts the motors at 0.10 m
        if ctl == "original":
            pid.sensors(s)
        pid.reset(m, s)
        pid.start(s.take_alt)
    elif ctl == "teacher":
        pid = P.FirmwarePID3D(n)
        pid.reset(m, s)
    crashed = np.zeros(n, bool)
    tilt, head, hgt, refs, angs, wob, bob, calm, power, coast, steps = ([] for _ in range(11))
    prev_duty, prev_brake = None, np.zeros(n, bool)
    sum_x, cnt = np.zeros((4, len(TERMS))), np.zeros(4)  # errors per stage
    slid = np.zeros((n, 2))  # sideways during take-off
    drift, stops, roll_on, prev_set, was_pushed = [], [], np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)
    rel_z, rel_dir = np.zeros(n), np.zeros(n)
    step_z, step_left, step_max = np.zeros(n), np.zeros(n), np.zeros(n)
    take_t, touch = np.full(n, np.nan), np.full(n, np.nan)
    peak, dip, top, first = np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n, bool)
    for k in range(int(seconds * S.LOOP_HZ)):
        s.pilot()
        took_off = s.phase == TAKEOFF
        e2e_sticks(s, cut)  # before anything reads the sticks (the pilot model holds below Z_MIN)
        est = s.z_est
        if ctl == "original":
            s.z_est = s.z  # judged on the real height: its own estimate jumps over furniture
        x = c.obs(s)        # for the PID only the error bookkeeping the metrics use
        s.z_est = est
        if ctl in ("pid", "original"):
            duty = pid(s, s.phase == FLYING, s.phase >= LANDING)
        elif ctl == "teacher":
            duty = teacher_step(pid, s, took_off)
        else:
            a = np.clip(nn_forward(w, x), -1, 1)
            c.a_prev = a
            duty = c.filt(c.to_duty(a, s))
        duty = np.where((s.phase == LANDED)[:, None], 0.0, duty)
        vz_before, was_up = s.vz.copy(), ~s.on_ground
        crashed |= s.step4(duty)
        hit = (s.phase == LANDED) & np.isnan(touch) & s.on_ground
        touch[hit] = np.where(was_up, vz_before, 0.0)[hit]
        up = ~crashed & (s.phase != LANDED) & ~s.on_ground
        if prev_duty is not None:
            st, x = stage_of(s, c), errors(s, c, duty - prev_duty, duty)
            for q in range(4):
                k_ = up & (st == q)
                sum_x[q] += x[k_].sum(0)
                cnt[q] += k_.sum()
            calm.append(np.where(up, ((duty - prev_duty) ** 2).mean(1), np.nan))
        prev_duty = duty.copy()
        power.append(np.where(up, ((duty / height.hover_duty(s.vmeas)[:, None]) ** 3).mean(1), np.nan))
        # carrying on after the up/down button: from where it was let go to the farthest point while braking
        let_go, stopped = c.braking & ~prev_brake, prev_brake & ~c.braking & ~c.was_press
        rel_z, rel_dir = np.where(let_go, s.z, rel_z), np.where(let_go, np.sign(s.vz), rel_dir)
        coast.append(np.where(stopped & up, 100 * np.maximum(rel_dir * (s.z - rel_z), 0), np.nan))
        prev_brake = c.braking.copy()
        # sideways: from letting go of the stick to standing still; then how far from its spot
        slid += np.where((s.phase == TAKEOFF) & up, np.stack([s.u, s.v]), 0.0).T * DT
        push, hold_xy = pushed(s), up & holding(s)
        roll_on = np.where(push | ~hold_xy, np.nan, np.where(was_pushed, 0.0, roll_on)) + np.hypot(s.u, s.v) * DT
        stops.append(np.where(s.hold.set & ~prev_set, 100 * roll_on, np.nan))
        roll_on = np.where(s.hold.set, np.nan, roll_on)
        prev_set, was_pushed = s.hold.set.copy(), push
        drift.append(np.where(hold_xy & s.hold.set, 100 * np.hypot(*s.hold.true_err.T), np.nan))
        # crossing a step while holding height: how far the drone really moves in the next 1.5 s
        step_max = np.where(step_left > 0, np.maximum(step_max, np.abs(s.z - step_z)), step_max)
        ended = (step_left > 0) & (step_left <= DT)
        spoiled = crashed | (s.stick != 0)
        step_left = np.where(spoiled, 0.0, step_left - DT)
        steps.append(np.where(ended & ~spoiled, 100 * step_max, np.nan))
        new = s.surf_edge & ~c.following & ~spoiled
        step_z, step_left, step_max = np.where(new, s.z, step_z), np.where(new, 1.5, step_left), np.where(new, 0.0, step_max)
        # take-off: time to 90% of its height, sinking back on the way, and how far past it before the first stick or step
        take_t = np.where(np.isnan(take_t) & (s.z >= 0.9 * s.take_alt), s.t, take_t)
        rising = (s.t < 4.0) & (s.phase == TAKEOFF)
        peak = np.where(rising, np.maximum(peak, s.z), peak)
        dip = np.where(rising, np.maximum(dip, peak - s.z), dip)
        first &= (s.phase == TAKEOFF) | ((s.phase == FLYING) & (s.stick == 0) & (s.surf == 0))
        top = np.where(first, np.maximum(top, s.z), top)
        if k % 4 == 0 and k > 0.5 * S.LOOP_HZ:
            rr, pp = c.targets(s)
            fly = up & (s.phase != TAKEOFF)
            stick = up & pushed(s)  # centred, it tilts as it likes to stay on its spot
            tilt.append(np.where(stick, np.degrees(np.hypot(rr - s.roll, pp - s.pitch)), np.nan))
            refs.append(np.where(np.r_[stick, stick], np.r_[rr, pp], np.nan))
            angs.append(np.where(np.r_[stick, stick], np.r_[s.roll, s.pitch], np.nan))
            head.append(np.where(up & (s.stick_r == 0), np.degrees(np.abs(c._e[2])), np.nan))
            hold = fly & ~c.following
            hgt.append(np.where(hold, 100 * np.abs(c.z_hold - s.z), np.nan))  # real height, not the late reading
            bob.append(np.where(hold, 100 * s.vz, np.nan))
            # wobble: roll/pitch rotation while the sticks are centred (asked-for tilting is not wobble)
            still = (s.stick_x == 0) & (s.stick_y == 0) & (s.stick_r == 0)
            wob.append(np.where(up & still, np.degrees(np.hypot(s.p, s.q)), np.nan))
    rms = lambda x: np.sqrt(np.nanmean(np.square(np.array(x))))
    rf, an = np.array(refs).ravel(), np.array(angs).ravel()
    ok = np.isfinite(rf) & np.isfinite(an) & (np.abs(rf) > np.radians(2))  # while the stick asks for some tilt
    follow = np.sum(rf[ok] * an[ok]) / np.sum(rf[ok] ** 2)  # how much of the asked tilt it reaches
    wobble = np.nanmedian(np.sqrt(np.nanmean(np.square(np.array(wob)), axis=0)))  # typical drone's roll/pitch rate rms
    out = dict(tilt=rms(tilt), heading=rms(head), height=rms(hgt), follow=follow, wobble=wobble, bob=rms(bob),
               crashes=int(crashed.sum()), coast=float(np.nanmean(np.array(coast))), calm=1000 * np.sqrt(np.nanmean(np.array(calm))),
               power=100 * float(np.nanmean(np.array(power))))
    out["slide"] = 100 * float(np.nanmean(np.where(crashed, np.nan, np.hypot(*slid.T))))
    out["drift"], out["stop"] = rms(drift), float(np.nanmean(np.array(stops)))
    ok = (s.phase == LANDED) & ~crashed
    out["landed"] = int(ok.sum())
    out["touch"] = float(np.nanmedian(-touch[ok])) if ok.any() else np.nan  # m/s onto the floor
    out["x"] = sum_x / np.maximum(cnt, 1)[:, None]
    out["J"] = (WEIGHTS * out["x"] / PID_ERR).sum(1)
    out["J"][3] += TOUCH_W * (out["touch"] / TOUCH_PID) ** 2 if ok.any() else np.nan
    if (~crashed).any():  # the take-off charge (OVER_W), as in training
        out["J"][0] += OVER_W * float(np.mean(np.clip(top - s.take_alt, 0, OVER_CAP)[~crashed])) / OVER_REF
    out["step"] = float(np.nanmean(np.array(steps)))
    out["take_s"] = float(np.nanmean(np.where(crashed, np.nan, take_t)))
    out["dip"] = 100 * float(np.mean(dip[~crashed])) if (~crashed).any() else np.nan
    out["over"] = 100 * float(np.mean(np.maximum(top - s.take_alt, 0)[~crashed])) if (~crashed).any() else np.nan
    # the worst 10% of drones: the real one sat there (v10 flights 4-5: p13 like the sim's 90th percentile, not its median)
    out["over90"] = 100 * float(np.percentile(np.maximum(top - s.take_alt, 0)[~crashed], 90)) if (~crashed).any() else np.nan
    with warnings.catch_warnings():  # drones that never held a height: no value, not a warning
        warnings.simplefilter("ignore", RuntimeWarning)
        per_drone = np.sqrt(np.nanmean(np.square(np.array(hgt)), axis=0))
    out["height90"] = float(np.nanpercentile(per_drone, 90)) if np.isfinite(per_drone).any() else np.nan
    return out


# What the user asked for, lower is better: metric, label, unit
GOALS = (("over", "take-off, past its height", "cm"), ("dip", "take-off, sinking back", "cm"), ("touch", "touchdown speed", "m/s"),
         ("slide", "take-off, slides sideways", "cm"),
         ("coast", "carries on after up/down", "cm"), ("step", "moves up/down over a step", "cm"),
         ("drift", "distance from its spot", "cm"), ("stop", "rolls on after the stick", "cm"),
         ("tilt", "tilt away from the stick", "deg"), ("heading", "nose direction error", "deg"), ("height", "height error", "cm"),
         ("wobble", "wobble", "deg/s"), ("calm", "motor changes per loop", "/1000"), ("power", "power, 100 = hover", "%"),
         ("over90", "worst 10%: past its height", "cm"), ("height90", "worst 10%: height error", "cm"))


LONG_SEEDS = 12  # accept's 2-minute flights: 128 each


EXAM_SEEDS = (101, 102, 103)  # accept's flights; --exams adds more, as Buzzard-Eagle were compared: 6 exams = 4608 flights


def more_seeds(exams):
    return EXAM_SEEDS + tuple(301 + 10 * q + k for q in range(exams - 1) for k in range(3))


# The score's two ends (the user's idea, 2026-12-25), both measured. Formula per stage and share of flights that crash:
# STOCK: the maker's firmware (rl_pilot original, 4608 flights). GOAL: the best of the PID, Condor-1, Buzzard and Eagle-2 in ideal
# conditions (no wind or vibration, perfect sensors, average drone, no hits), rounded; about 3 cm height error, 3-4 cm from the spot, 0.25 m/s
# onto the floor. Do not move them: scores of different networks would no longer compare
STOCK, STOCK_CRASH = np.array([2.716, 2.749, 1.567, 1.114]), 239 / 4608
GOAL = np.array([0.30, 0.25, 0.50, 0.30])  # and no crashes


def scores(q, flights):
    """0 = as the stock drone, 1 = the goal. How much of the way a pilot has come, per stage and in crashes; total: their mean."""
    s = np.append((STOCK - q["J"]) / (STOCK - GOAL), 1 - q["crashes"] / flights / STOCK_CRASH)
    return dict(zip((*STAGES, "crashes", "total"), np.append(s, s.mean())))


def against_pid(p, q):
    """How many times smaller network q's error is than the PID's: decides if it passes (the README's scores until 2026-12-25)."""
    worse = np.append(q["J"] / p["J"], max(q["crashes"], 0.5) / max(p["crashes"], 0.5))
    return dict(zip((*STAGES, "crashes", "total"), 1 / np.append(worse, worse.mean())))


# To pass (the user's wish, 2026-12-25; until then one goal of 16 clearly worse than the PID's was enough to fail, and Buzzard failed
# 2 of 6 exams that way): clearly better in total, no stage much worse, no more crashes, and nothing one would notice in flight.
PASS_TOTAL, PASS_STAGE = 1.15, 0.90  # times smaller errors than the PID's
NOTICE = dict(over90=10, heading=3, touch=0.7, slide=40, tilt=5, drift=15)  # units of GOALS


def verdict(p, q, lost):
    """Why network q may not fly, empty = it passes. p, q: PID and network (GOALS, J, crashes, lost = not landed); lost: 2-minute flights not landed."""
    s, why = against_pid(p, q), []
    more = lambda a, b: a - b > 1.64 * np.sqrt(a + b)  # more than luck (95%): 384 flights each gave 17, then 36 crashes for one network
    if not s["total"] >= PASS_TOTAL:
        why.append(f"errors only {s['total']:.2f} times smaller than the PID's, needs {PASS_TOTAL}")
    why += [f"{k} {s[k]:.2f} times the PID's, needs {PASS_STAGE:.2f}" for k in STAGES if not s[k] >= PASS_STAGE]
    why += [f"{label} {q[k]:.2f} {unit}, at most {NOTICE[k]}" for k, label, unit in GOALS if k in NOTICE and not q[k] <= NOTICE[k]]
    if more(q["crashes"], p["crashes"]) or more(q["lost"], p["lost"]):
        why.append("more crashes or missed landings than the PID")
    if more(lost["nn"], lost["pid"]):
        why.append("more 2-minute flights lost than the PID")
    return why


def accept(path, seeds=EXAM_SEEDS, n=128, stage="normal"):
    """PID and network on flights never used in training or for picking the best: every goal, the score, and verdict()'s answer.
    "worse" / "better" mark a clear difference (over 5% / 10% and over a margin too small to notice); they decide nothing."""
    small = dict(slide=2, drift=1, stop=2, step=1, over=1, dip=1, heading=0.5, touch=0.05, coast=1, tilt=0.2, height=0.5, wobble=2, calm=0.5, power=0.5,
                 over90=1, height90=1)
    w, res = mlp_weights(path), {}
    # landing at 14 s: at 5-10 s, as in training, 314 of 768 PID flights had not reached their height yet (it climbs slower),
    # so its going past it was not counted
    jobs = {ctl: [dict(ctl=ctl, n=n, seed=sd, lag=HEIGHT_LAG, seconds=27.0, land_at=14.0, **SCENARIOS[k], **kw) for sd in seeds for k in ("randomised drones", STAGE_TESTS[stage][1])]
            for ctl, kw in (("pid", {}), ("nn", dict(w=w, delay=DELAY)))}
    # it trains on short flights: 2 minutes must not bring out more crashes than the PID's
    far = {ctl: [dict(ctl=ctl, n=n, seed=sd, lag=HEIGHT_LAG, seconds=130, land_at=120, **SCENARIOS["randomised drones"], **kw) for sd in range(201, 201 + LONG_SEEDS)]
           for ctl, kw in (("pid", {}), ("nn", dict(w=w, delay=DELAY)))}
    f = farm.Farm()
    done = f.runs(far["pid"] + far["nn"] + jobs["pid"] + jobs["nn"])
    f.close()
    far, done = {"pid": done[:LONG_SEEDS], "nn": done[LONG_SEEDS:2 * LONG_SEEDS]}, done[2 * LONG_SEEDS:]
    far_down = {c: sum(r["landed"] for r in rs) for c, rs in far.items()}
    for ctl, rs in (("pid", done[:len(jobs["pid"])]), ("nn", done[len(jobs["pid"]):])):
        res[ctl] = {k: float(np.nanmean([r[k] for r in rs])) for k, _, _ in GOALS}
        res[ctl]["crashes"] = sum(r["crashes"] for r in rs)
        res[ctl]["J"] = np.mean([r["J"] for r in rs], 0)
        res[ctl]["down"] = sum(r["landed"] for r in rs)
        total = n * len(rs)
        res[ctl]["lost"] = total - res[ctl]["down"]
    p, q = res["pid"], res["nn"]
    print(f"{pathlib.Path(path).name}: {total} unseen flights each, {stage} conditions\n{'':30s}{'PID':>8s}{'network':>9s}")
    print(f"{'crashes':30s}{p['crashes']:8d}{q['crashes']:9d}\n{'landed':30s}{p['down']:8d}{q['down']:9d}")
    rel = q["J"] / p["J"]
    for k, a, b, v in zip(STAGES, p["J"], q["J"], rel):
        print(f"{k + ', formula':30s}{a:8.2f}{b:9.2f}  {'worse' if v > 1.02 else 'better' if v < 0.9 else ''}")
    for k, label, unit in GOALS:
        mark = ""
        if not q[k] <= max(1.05 * p[k], p[k] + small[k]):
            mark = "worse"
        elif k != "calm" and q[k] <= 0.9 * p[k] and p[k] - q[k] > small[k]:
            mark = "better"
        print(f"{label + ', ' + unit:30s}{p[k]:8.2f}{q[k]:9.2f}  {mark}")
    print(f"{'2-minute flights, landed':30s}{far_down['pid']:8d}{far_down['nn']:9d}  of {LONG_SEEDS * n}, height error {np.mean([r['height'] for r in far['nn']]):.1f} cm")
    for name, x in (("PID", p), ("network", q)):
        print(f"score, 0 = stock drone, 1 = goal, {name}: " + ", ".join(f"{k} {v:.2f}" for k, v in scores(x, total).items()))
    lost = {c: LONG_SEEDS * n - v for c, v in far_down.items()}
    why = verdict(p, q, lost)
    print("FAIL, do not put it on the drone: " + "; ".join(why) if why else "PASS")
    return not why


def original(seeds, n=128):
    """The maker's PID on accept's exams (without the 2-minute flights): where the score's 0 comes from."""
    f = farm.Farm()
    jobs = [dict(n=n, seed=sd, lag=HEIGHT_LAG, seconds=27.0, land_at=14.0, **SCENARIOS[k]) for sd in seeds for k in ("randomised drones", STAGE_TESTS["normal"][1])]
    done = f.runs([dict(ctl=c, **j) for c in ("pid", "original") for j in jobs])
    f.close()
    p, q = (dict(J=np.mean([r["J"] for r in rs], 0), crashes=sum(r["crashes"] for r in rs), landed=sum(r["landed"] for r in rs),
                 **{k: float(np.nanmean([r[k] for r in rs])) for k, _, _ in GOALS}) for rs in (done[:len(jobs)], done[len(jobs):]))
    print(f"{n * len(jobs)} flights each\n{'':30s}{'PID':>8s}{'original':>9s}\n{'crashes':30s}{p['crashes']:8d}{q['crashes']:9d}\n{'landed':30s}{p['landed']:8d}{q['landed']:9d}")
    for k, label, unit in GOALS:
        print(f"{label + ', ' + unit:30s}{p[k]:8.2f}{q[k]:9.2f}")
    print("formula per stage, for STOCK: " + ", ".join(f"{v:.3f}" for v in q["J"]) + " | PID " + ", ".join(f"{v:.3f}" for v in p["J"]))
    print("PID's score: " + ", ".join(f"{k} {v:.2f}" for k, v in scores(p, n * len(jobs)).items()))


def export(path):
    """Weights as a C header for src/nn_pilot.cpp, with a test vector it checks itself against on boot."""
    w = mlp_weights(path)
    cf = lambda v: f"{float(v):.8e}f"
    out = pathlib.Path(__file__).resolve().parent.parent / "firmware" / "src" / "nn_pilot_weights.h"
    lines = [f"// Generated by nn/rl_pilot.py export from {pathlib.Path(path).name} -- do not edit.",
             f"// Pilot network: obs[{N_OBS}] -> {w[0][0].shape[0]} -> {w[1][0].shape[0]} -> {N_ACT} (tanh).",
             "#pragma once", f"#define NN_P_IN {N_OBS}", f"#define NN_P_HID {w[0][0].shape[0]}", f"#define NN_P_OUT {N_ACT}",
             f'#define NN_P_NAME "{pathlib.Path(path).stem}"']
    for k, (W, b) in enumerate(w):
        lines.append(f"static const float NN_P_W{k}[{W.size}] = {{{', '.join(map(cf, W.ravel()))}}};")
        lines.append(f"static const float NN_P_B{k}[{b.size}] = {{{', '.join(map(cf, b))}}};")
    x = np.linspace(-1, 1, N_OBS, dtype=np.float32)[None]
    lines.append(f"static const float NN_P_TEST_IN[{N_OBS}] = {{{', '.join(map(cf, x[0]))}}};")
    lines.append(f"static const float NN_P_TEST_OUT[{N_ACT}] = {{{', '.join(map(cf, nn_forward(w, x)[0]))}}};")
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out, f"({sum(W.size + b.size for W, b in w)} parameters)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "accept", "original", "export"])
    ap.add_argument("--policy", type=pathlib.Path, help="not for original")
    ap.add_argument("--steps", type=float, default=4e7)
    ap.add_argument("--stage", choices=list(STAGE_D), default="normal")
    ap.add_argument("--start", type=pathlib.Path, help="train: continue from this network instead of a copy of the PID")
    ap.add_argument("--snap", type=float, default=SNAP, help="train: share of flights that are snapshots; 0 = whole flights only")
    ap.add_argument("--progressive", action="store_true", help="train: whole flights first, then the snapshots (PROGRESS)")
    ap.add_argument("--easy", action="store_true", help="train: the first of two phases (EASY); then --start from it without this")
    ap.add_argument("--seed", type=int, default=0, help="train: another seed = the same recipe with other luck")
    ap.add_argument("--exams", type=int, default=6, help="accept: 768 flights each; one is too few for a close verdict")
    a = ap.parse_args()
    if a.cmd != "original" and not a.policy:
        ap.error("--policy is missing")
    if a.cmd == "train":
        train(a.steps, a.policy, a.stage, a.start, a.snap, a.progressive, a.seed, a.easy)
    elif a.cmd == "accept":
        raise SystemExit(0 if accept(a.policy, more_seeds(a.exams), stage=a.stage) else 1)
    elif a.cmd == "original":
        original(more_seeds(a.exams))
    else:
        export(a.policy)
