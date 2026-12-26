// Barrel roll and Koiogran turn: what the drone should do at every loop. Attitude from the gyro, height and climb speed from the motors'
// thrust, corrected by the height sensor whenever the drone is upright. Not from the accelerometer: with more thrust it feels only
// about half of what is added (vibration), so the first real roll (0.12.0, v11 flight 21) read 1.1 m/s at a real 2.6 and hit the ceiling.
// The strong thrust of the climb and the catch ends by time and by height too, whatever the estimate says. The tuned rate PIDs do
// the turning. No Arduino in here: sim/check_tricks.py compiles this file and flies it in the simulator.
// Axes as in sensor.cpp, body and world: x forward, y right, z DOWN. Attitude as a matrix: angles do not work past 90 deg.
#pragma once
#include <math.h>

namespace trick {
enum Kind { ROLL, KOIOGRAN };                    // a full turn around its nose; half a loop + half a roll: the nose ends up backwards
enum Stage { CLIMB, TURN, CATCH, READY, LOST };  // READY: level, not falling, height measured again

struct Core {
    static constexpr float PI_ = 3.14159265f, G = 9.81f;
    static constexpr float UP_V = 1.5f, UP_V_KOIOGRAN = 2.1f, UP_LEAST = 1.0f;  // climb: until this fast (m/s), too weak under
    static constexpr float UP_MAX = 0.70f, UP_MAX_KOIOGRAN = 0.95f, CATCH_MAX = 0.45f;  // s of strong thrust at most
    static constexpr float ROOM = 1.1f, ROOM_KOIOGRAN = 1.6f;           // m above the start: no strong thrust up there
    static constexpr float MOTOR = 0.055f;                              // s the thrust is late
    static constexpr float TOF_LATE = 0.09f, DISAGREE = 0.35f;          // s; m between sensor and estimate while climbing: called off
    static constexpr float FALLS = 0.4f;                                // m/s down, measured: strong thrust again
    static constexpr float BLIND_MAX = 0.30f;                           // s without a height reading while it should see: called off, or given back
    static constexpr float HIT = 1.5f;                                  // g sideways: it touched something (a roll feels up to ~0.9)
    static constexpr float BOOST = 0.17f, CATCH_BOOST = 0.20f;           // duty above hover
    static constexpr float KT = 9.0f, KA = 5.0f;                         // attitude error -> rate: turning, level
    float R[3][3], v[3], z, t, stage_t, level_s, blind_s, ref[3], thrust;
    int stage;
    bool weak, wrong, hit, caught;  // called off: too weak, height sensor disagrees, touched something

    void start(Kind k, float roll, float pitch, float yaw, float height, float climb, float forward, float right) {
        kind = k, psi = yaw, stage = CLIMB, t = stage_t = level_s = 0, weak = wrong = hit = caught = false, z = z0 = height, push = 1, shift = seen = boost_s = blind_s = 0;
        const float c = cosf(yaw), s = sinf(yaw);
        v[0] = c * forward - s * right, v[1] = s * forward + c * right, v[2] = -climb;
        euler(R, roll, pitch, yaw);
    }
    float up(void) const { return R[2][2]; }  // 1 level, 0 on its side, -1 upside down
    float climbing(void) const { return -v[2]; }
    float heading(void) const { return psi; }  // where the nose should point
    void ground_speed(float out[2]) const {    // forward, right
        const float c = cosf(psi), s = sinf(psi);
        out[0] = c * v[0] + s * v[1], out[1] = c * v[1] - s * v[0];
    }

    // The height sensor may look now: while climbing, and once level again
    bool sees(void) const { return stage == CLIMB || (stage >= CATCH && level_s > 0.12f); }
    // A reading of it, m above the take-off floor. The first two after the turn are older than it: dropped
    void measure(float h) {
        if (!sees()) return;
        blind_s = 0;
        float e = h + TOF_LATE * climbing() - z;
        if (stage == CLIMB) {
            if (fabsf(e) > DISAGREE) {
                wrong = true;
                go(CATCH);
                return;
            }
        } else {
            if (++seen < 3) return;
            if (seen == 3) {  // after the turn the estimate may be off by that much; further: something else is below now
                shift = fabsf(e) < 0.6f ? 0 : e;
                z += e - shift;
                return;
            }
            e -= shift;
        }
        z += 0.5f * e, v[2] -= 2.5f * e;
    }

    // w: rad/s, side: g the accelerometer feels sideways, duty: the motors' mean now, hover: this drone's hover duty.  -> ref (rad/s), thrust (duty)
    void step(float dt, const float w[3], float side, float duty, float hover) {
        spin(w, dt);
        push += (duty / hover - push) * dt / (MOTOR + dt);
        for (int i = 0; i < 3; i++) v[i] += (-R[i][2] * push * G - (i < 2 ? 0.5f : 0.4f) * v[i] + (i == 2 ? G : 0)) * dt;
        if (side > HIT && stage != CLIMB) hit = true;
        z -= v[2] * dt;
        t += dt, stage_t += dt;

        const float T = kind == ROLL ? 0.50f : 0.46f, late = kind == ROLL ? 0 : 0.115f;  // s: one turn; the half roll starts this much later
        const bool high = z - z0 > (kind == ROLL ? ROOM : ROOM_KOIOGRAN);
        if (stage == CLIMB && (climbing() >= (kind == ROLL ? UP_V : UP_V_KOIOGRAN) || stage_t >= (kind == ROLL ? UP_MAX : UP_MAX_KOIOGRAN) || high)) {
            weak = climbing() < UP_LEAST;
            go(weak ? CATCH : TURN);
        }
        blind_s = sees() ? blind_s + dt : 0;
        if (stage == CLIMB && blind_s > BLIND_MAX) wrong = true, go(CATCH);
        if (stage == TURN && stage_t >= T + late) {
            if (kind == KOIOGRAN) psi = remainderf(psi + PI_, 2 * PI_);
            go(CATCH);
        }
        float D[3][3], ff[3] = {0, 0, 0}, th = 0, dth = 0, fi = 0, dfi = 0;
        if (stage == TURN) {
            if (kind == KOIOGRAN) plan(stage_t, T, PI_, th, dth), plan(stage_t - late, T, PI_, fi, dfi);
            else plan(stage_t, T, 2 * PI_, fi, dfi);
            ff[0] = dfi, ff[1] = dth * cosf(fi), ff[2] = -dth * sinf(fi);
        }
        euler(D, fi, th, psi);

        // The turn that is still missing, around the drone's own axes
        float E[3][3], tr = 0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) E[i][j] = R[0][i] * D[0][j] + R[1][i] * D[1][j] + R[2][i] * D[2][j];
        for (int i = 0; i < 3; i++) tr += E[i][i];
        const float a = acosf(clip((tr - 1) / 2, 1)), k = a / fmaxf(sinf(a), 0.05f) / 2;
        const float e[3] = {k * (E[2][1] - E[1][2]), k * (E[0][2] - E[2][0]), k * (E[1][0] - E[0][1])};
        if (stage == TURN)
            for (int i = 0; i < 3; i++) ref[i] = ff[i] + KT * e[i];
        else
            ref[0] = KA * e[0], ref[1] = KA * e[1], ref[2] = clip(2 * e[2], 1.05f);

        if (stage == CLIMB)
            thrust = fminf(hover + BOOST, 0.90f);
        else if (stage == TURN)
            thrust = hover * (up() > 0.7f ? 0.9f : up() > 0 ? 0.45f : 0.30f);
        else {
            if (up() > 0.5f) boost_s += dt;
            if ((climbing() > -0.15f && up() > 0.5f) || boost_s > CATCH_MAX || high || hit) caught = true;
            const bool falls = seen >= 3 && climbing() < -FALLS && !high && !hit;  // measured, not believed: strong thrust again
            thrust = up() < 0.5f ? 0.45f * hover : !caught || falls ? fminf(hover + CATCH_BOOST, 0.88f) : hover * (1 - clip(0.25f * climbing(), 0.15f));
            level_s = up() > 0.94f ? level_s + dt : 0;
            if (stage == CATCH && caught && seen >= 6 && (fabsf(climbing()) < 0.5f || stage_t > 0.8f)) go(READY);
            if (up() < 0.5f && stage_t > 0.35f) go(LOST);
        }
    }

   private:
    Kind kind;
    float psi, z0, push, shift, boost_s;  // push: thrust now, 1 = hovering
    int seen;
    void go(int s) { stage = s, stage_t = 0; }
    static float clip(float x, float m) { return x > m ? m : (x < -m ? -m : x); }
    static void plan(float t, float T, float A, float &x, float &dx) {  // smoothly from 0 to A in T: angle and speed
        const float s = t <= 0 ? 0 : t >= T ? 1 : t / T;
        x  = A * s * s * s * (10 - 15 * s + 6 * s * s);
        dx = A / T * 30 * s * s * (1 - s) * (1 - s);
    }
    static void euler(float m[3][3], float r, float p, float y) {
        const float cr = cosf(r), sr = sinf(r), cp = cosf(p), sp = sinf(p), cy = cosf(y), sy = sinf(y);
        const float q[3][3] = {{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                               {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
                               {-sp, cp * sr, cp * cr}};
        for (int i = 0; i < 9; i++) m[i / 3][i % 3] = q[i / 3][i % 3];
    }
    void spin(const float w[3], float dt) {  // R turned by w for dt
        const float a = sqrtf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) * dt;
        if (a < 1e-7f) return;
        const float s = sinf(a) / a * dt, c = (1 - cosf(a)) / (a * a) * dt * dt;
        for (int i = 0; i < 3; i++) {
            const float x = R[i][0], y = R[i][1], u = R[i][2], d = x * w[0] + y * w[1] + u * w[2], n = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            R[i][0] = x + s * (y * w[2] - u * w[1]) + c * (w[0] * d - x * n);
            R[i][1] = y + s * (u * w[0] - x * w[2]) + c * (w[1] * d - y * n);
            R[i][2] = u + s * (x * w[1] - y * w[0]) + c * (w[2] * d - u * n);
        }
    }
};
}  // namespace trick
