// The pilot network without the drone around it: what it sees (50 inputs) and its four outputs. Same as Pilot.obs() and
// e2e_sticks() in nn/rl_pilot.py. No Arduino in here: nn/nn_core_check.py compiles this file and flies it in the simulator.
#pragma once
#include <math.h>
#include <string.h>
#include "nn_pilot_weights.h"

namespace nn {
constexpr float DT = 1.0f / 330.0f;  // the loop it was trained at; memories below are kept in steps of this
constexpr int HIST = 4, BINS = 4, BIN_LEN = 33, AGO1 = 33, AGO2 = 99;
constexpr float LIM_T = 0.15f, LIM_RP = 0.30f, LIM_Y = 0.25f;  // outputs at +-1: share of hover thrust, motor duty
static_assert(NN_P_IN == 22 + BINS + 4 * HIST + 2 + 6 && NN_P_OUT == 4, "weights of another network");
enum Phase { TAKEOFF, FLYING, LANDING };

struct In {
    float dt;                        // s since the last step
    bool landing;
    float take_alt;                  // m
    float stick_z, stick_r;          // up/down and turn buttons, -1..1
    float roll_ref, pitch_ref;       // rad: tilt asked by the sticks, or by position hold with them centred
    float roll, pitch, yaw, p, q, r; // rad, rad/s
    float z, vz, below;              // m, m/s: height, climb speed, distance to what is below
    float volt, push;                // V; g felt upwards (1 = standing still)
    float vel[2], err[2];            // position hold: speed, distance to its spot (forward, right)
    bool view, set;                  // it sees the floor, it has a spot
};

static inline float clip(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// tanh within 1e-3, several times faster than tanhf on the ESP32
static inline float tanh_(float x) {
    if (x > 4.9f) return 1.0f;
    if (x < -4.9f) return -1.0f;
    const float s = x * x;
    return x * (135135.0f + s * (17325.0f + s * (378.0f + s))) / (135135.0f + s * (62370.0f + s * (3150.0f + s * 28.0f)));
}

static inline float dot(const float *a, const float *b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return s0 + s1 + s2 + s3;
}

static void forward(const float *x, float *y) {
    float h1[NN_P_HID], h2[NN_P_HID];
    for (int i = 0; i < NN_P_HID; i++) h1[i] = tanh_(NN_P_B0[i] + dot(NN_P_W0 + i * NN_P_IN, x, NN_P_IN));
    for (int i = 0; i < NN_P_HID; i++) h2[i] = tanh_(NN_P_B1[i] + dot(NN_P_W1 + i * NN_P_HID, h1, NN_P_HID));
    for (int k = 0; k < NN_P_OUT; k++) y[k] = NN_P_B2[k] + dot(NN_P_W2 + k * NN_P_HID, h2, NN_P_HID);
}

struct Core {
    Phase phase;
    bool following;  // the height target follows the drone
    float z_hold, yaw_hold, eh;
    float x[NN_P_IN], out[4];

    void reset(const In &s) {
        memset(this, 0, sizeof(*this));
        phase    = TAKEOFF;
        z_hold   = s.z;
        yaw_hold = s.yaw;
        for (float &v : zs) v = s.z;
    }

    // used: what really drove the motors since the last step, if that was not its own output (the PID flies)
    void step(const In &s, const float *used = nullptr) {
        const float dt = clip(s.dt, 0.001f, 0.05f);
        remember(used ? used : out, dt, s.z);

        bool arrived = false;
        if (s.landing)
            phase = LANDING;
        else if (phase == TAKEOFF && s.z >= s.take_alt - 0.05f)
            phase = FLYING, arrived = true;
        const bool flying = phase == FLYING;

        // sticks as it was trained: taking off = up held, landing = down held, both slower near the end
        float stick = phase == TAKEOFF ? 1.0f : phase == LANDING ? -0.75f : s.stick_z;
        if (flying && stick > 0 && s.z >= 1.2f) stick = 0;
        const bool pressing = fabsf(stick) >= 0.2f;
        float vz_cmd        = pressing ? 0.4f * stick : 0.0f;
        if (phase == TAKEOFF) vz_cmd = clip(0.7f * (s.take_alt - s.z), 0.10f, 0.3f);  // rl_pilot TAKE_K, TAKE_V
        if (phase == LANDING) vz_cmd = -clip(0.8f * s.below, 0.12f, 0.3f);

        // heading: hold where it points when the turn button is released
        const float turn = flying ? s.stick_r : 0.0f;
        if (turn != 0) yaw_hold = s.yaw;
        eh = remainderf(yaw_hold - s.yaw, 2 * (float)M_PI);

        // height: the target follows the drone while the button is held and while braking after it
        const bool released = was_press && !pressing && !arrived;
        brake_t             = released ? 0.0f : brake_t + dt;
        braking             = !pressing && (braking || released) && !(fabsf(s.vz) < 0.05f || brake_t > 400 * DT);
        was_press           = pressing;
        // the limits of flight_control.cpp: 25 cm from what is below, 1.5 m high, 1.1 m from what is below
        const bool high     = flying && (s.z > 1.5f || s.below > 1.1f);
        const bool low      = s.below < 0.25f && stick > -0.2f && !high;
        following           = pressing || braking || low || high;
        if (following)
            z_hold = s.z;
        else if (arrived)
            z_hold = s.take_alt;
        if (low && vz_cmd < 0.15f) vz_cmd = 0.15f;
        if (high && vz_cmd > -0.15f) vz_cmd = -0.15f;

        // error memory, as the PID's integrals; from the first step (motors from standstill, in training too)
        const float er = s.roll_ref - s.roll, ep = s.pitch_ref - s.pitch, e = z_hold - s.z;
        const float r_ref  = turn != 0 ? (float)M_PI / 2 * turn : clip(2 * eh, -(float)M_PI / 3, (float)M_PI / 3);
        const float vz_ref = following ? vz_cmd : 0.38f * e;
        ir = clip(ir + (5 * er - s.p) * dt, -3, 3);
        ip = clip(ip + (5 * ep - s.q) * dt, -3, 3);
        iy = clip(iy + (r_ref - s.r) * dt, -0.25f, 0.25f);
        iz = clip(iz + (vz_ref - s.vz) * dt, -1, 1);
        const float rate[3] = {s.p, s.q, s.r};
        for (int k = 0; k < 3; k++) {
            rate_d[k] += ((rate[k] - rate_was[k]) / dt - rate_d[k]) * dt / (dt + 0.005f);
            rate_was[k] = rate[k];
        }
        push += (s.push - push) * (started ? dt / (dt + 0.03f) : 1.0f);
        started = true;

        int n = 0;
        const float first[19] = {s.roll_ref / 0.2f, s.pitch_ref / 0.2f, clip(er / 0.2f, -3, 3), clip(ep / 0.2f, -3, 3),
                                 clip(s.p / 3, -3, 3), clip(s.q / 3, -3, 3), clip(s.r / 3, -3, 3), turn, clip(eh / 0.05f, -5, 5),
                                 clip(e / 0.3f, -3, 3), clip(s.vz / 0.5f, -3, 3), vz_cmd / 0.4f, following ? 1.0f : 0.0f,
                                 iz / 0.3f, (s.volt - 3.8f) / 0.3f, ir, ip, iy / 0.05f, clip((push - 1) / 0.2f, -3, 3)};
        for (float v : first) x[n++] = v;
        for (float v : rate_d) x[n++] = clip(v / 50, -3, 3);
        for (int b = 0; b < BINS; b++) {  // oldest first
            float sum = 0;
            for (int i = 0; i < BIN_LEN; i++) sum += ts[(t_at + b * BIN_LEN + i) % (BINS * BIN_LEN)];
            x[n++] = sum / BIN_LEN;
        }
        for (auto &h : hist)
            for (float v : h) x[n++] = v;
        const int agos[2] = {AGO1, AGO2};
        for (int ago : agos) x[n++] = clip((s.z - zs[(z_at + AGO2 - ago) % (AGO2 + 1)]) / 0.2f, -3, 3);
        for (float v : s.vel) x[n++] = clip(v / 0.3f, -3, 3);
        for (float v : s.err) x[n++] = clip(v / 0.2f, -3, 3);
        x[n++] = s.view;
        x[n++] = s.set;

        float y[4];
        forward(x, y);
        for (int k = 0; k < 4; k++) out[k] = clip(y[k], -1, 1);
    }

    // Motor duties FR, FL, RR, RL, before the firmware's duty filter and limits
    static void duty(const float *a, float hover, float *d) {
        const float T = hover * (1 + LIM_T * a[0]), R = LIM_RP * a[1], P = LIM_RP * a[2], Y = LIM_Y * a[3];
        d[0] = T - R + P + Y;
        d[1] = T + R + P - Y;
        d[2] = T - R - P - Y;
        d[3] = T + R - P + Y;
    }
    static void from_duty(const float *d, float hover, float *a) {
        a[0] = clip(((d[0] + d[1] + d[2] + d[3]) / 4 / hover - 1) / LIM_T, -1, 1);
        a[1] = clip((d[1] + d[3] - d[0] - d[2]) / 4 / LIM_RP, -1, 1);
        a[2] = clip((d[0] + d[1] - d[2] - d[3]) / 4 / LIM_RP, -1, 1);
        a[3] = clip((d[0] + d[3] - d[1] - d[2]) / 4 / LIM_Y, -1, 1);
    }

   private:
    bool was_press, braking, started;
    float brake_t, ir, ip, iy, iz, push, carry;
    float rate_was[3], rate_d[3], hist[HIST][4];  // hist[0] = its last output
    float ts[BINS * BIN_LEN], zs[AGO2 + 1];           // rings: thrust outputs, heights
    int t_at, z_at;                               // next to write = oldest

    // The loop stops 8-12 ms while a height sensor is read: that counts as the steps it lasted, as in the simulator
    void remember(const float *a, float dt, float z) {
        const int steps = started ? (int)fmaxf(1, roundf(dt / DT)) : 0;
        for (int k = 0; k < steps; k++) {
            memmove(hist[1], hist[0], sizeof(hist) - sizeof(hist[0]));
            memcpy(hist[0], a, sizeof(hist[0]));
        }
        carry += dt / DT;
        for (; carry >= 0.5f; carry -= 1) {
            if (started) ts[t_at] = a[0], t_at = (t_at + 1) % (BINS * BIN_LEN);
            zs[z_at] = z, z_at = (z_at + 1) % (AGO2 + 1);
        }
    }
};
}  // namespace nn
