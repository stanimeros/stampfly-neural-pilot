// See poshold.hpp. Position error -> wanted speed -> wanted acceleration -> tilt, in body axes (forward, right).
// Gains from 300 simulated drones (motor lag, sensor lag, scale error, air): wanders ~0.15 m where it drifted ~4 m.
#include "poshold.hpp"
#include <Arduino.h>
#include "flight_control.hpp"
#include "flow.hpp"
#include "nn_pilot.hpp"
#include "rc.hpp"
#include "sensor.hpp"

#define HOLD_P        1.0f   // m/s wanted per m off
#define HOLD_SPEED    0.3f   // at most, on the way back
#define HOLD_V        1.8f   // m/s2 per m/s of speed error
#define HOLD_I        0.5f   // m/s2 per m/s of speed error, per s: learns the level error and a steady draught
#define HOLD_I_MAX    0.35f  // m/s2, about 2 deg
#define HOLD_TILT     0.105f // rad, 6 deg
#define HOLD_REACH    0.5f   // m: further off than this counts as this
#define HOLD_SET      0.1f   // m/s: slower than this after braking, the spot is here
#define HOLD_BLIND_MS 300    // no usable reading for this long: no view
#define HOLD_MIN_M    0.12f
// What Int settles on is mostly the level error. Averaged after LEVEL_AFTER_S on one spot without turning, over LEVEL_FOR_S
#define LEVEL_AFTER_S 3.0f
#define LEVEL_FOR_S   5.0f
#define STICK_RAD     0.628f // tilt at 1 Stick unit (flight_control.cpp: 0.5 * PI * 0.4)
// Something is wrong (a sensor that reads backwards speeds it up): moving this fast long after the sticks were let go
#define FAULT_SPEED   0.6f
#define FAULT_AFTER_S 1.0f
#define FAULT_FOR_S   0.4f

volatile bool Holding = false;

static float Err[2], Vel[2], Int[2];  // forward, right
static bool Set = false, Fault = false, View = false;
static float Centred_s = 0.0f, Fast_s = 0.0f;
static float Go = 0.0f, Travel = 0.0f;  // test part "go": speed of the spot; how far forward the drone has come
static float Steady_s = 0.0f, Level_s = 0.0f, Level_sum[2];

void poshold_start(void) {
    for (int k = 0; k < 2; k++) Err[k] = Vel[k] = Int[k] = 0.0f;
    Set = Fault = View = false;
    Centred_s = Fast_s = Go = Travel = 0.0f;
    Steady_s = Level_s = Level_sum[0] = Level_sum[1] = 0.0f;
}

void poshold_resume(const float vel[2]) {
    for (int k = 0; k < 2; k++) Err[k] = 0.0f, Vel[k] = vel[k];
    Set       = false;
    Centred_s = Fast_s = Steady_s = 0.0f;
}

bool poshold_level(float *roll, float *pitch) {
    if (Fault || Level_s < LEVEL_FOR_S) return false;
    *pitch = -Level_sum[0] / Level_s / 9.81f;  // forward = nose down
    *roll  = Level_sum[1] / Level_s / 9.81f;
    return true;
}

void poshold_state(float vel[2], float err[2], bool *view, bool *set) {
    const bool on = Flow_ok && (Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE);
    for (int k = 0; k < 2; k++) vel[k] = on ? Vel[k] : 0.0f, err[k] = on && Set ? Err[k] : 0.0f;
    *view = on && View;
    *set  = on && Set;
}

void poshold_go(float speed) { Go = speed; }
float poshold_spot(void) { return Travel + Err[0]; }

void poshold_blocked(void) {
    if (Err[0] > 0) Err[0] = 0.0f;
}

static void turn(float *v, float a) {  // the drone turned right by a: the same arrow seen from the new heading
    const float x = v[0];
    v[0] += a * v[1];
    v[1] -= a * x;
}

void poshold_update(float dt) {
    static uint32_t seq = 0, good_ms = 0;
    Holding = false;
    const bool pushed = Stick_input[0] != 0 || Stick_input[1] != 0;
    if (!pushed) Stick[ELEVATOR] = Stick[AILERON] = 0;  // or the last correction would stay when the hold lets go
    if (!Flow_ok || (Mode != FLIGHT_MODE && Mode != AUTO_LANDING_MODE)) return;
    dt = constrain(dt, 0.0f, 0.03f);

    // Speed: from the tilt, corrected by each floor reading
    const float push[2] = {-sinf(Pitch_angle), sinf(Roll_angle)};
    const float a       = Yaw_rate * dt;
    turn(Err, a), turn(Vel, a), turn(Int, a);
    for (int k = 0; k < 2; k++) Vel[k] += 0.8f * 9.81f * push[k] * dt;
    if (Flow_seq != seq) {
        seq = Flow_seq;
        if (Flow_good) {
            good_ms = millis();
            Vel[0] += 0.2f * (Flow_raw_vx - Vel[0]);
            Vel[1] += 0.2f * (Flow_raw_vy - Vel[1]);
        }
    }
    const bool view = View = millis() - good_ms < HOLD_BLIND_MS;
    if (!view)
        for (int k = 0; k < 2; k++) Vel[k] -= Vel[k] * fminf(dt * 2.0f, 1.0f);

    Travel += Vel[0] * dt;

    Centred_s         = pushed ? 0.0f : Centred_s + dt;
    if (pushed || !view || Clearance < HOLD_MIN_M) {
        Set    = false;
        Err[0] = Err[1] = 0.0f;
    }
    if (pushed || Fault || Clearance < HOLD_MIN_M) return;  // the network flies on these tilt targets too (trained so)

    float acc[2] = {Int[0], Int[1]};  // no view: only what it learned about being level
    if (view) {
        const float speed = hypotf(Vel[0], Vel[1]);
        Fast_s            = speed > FAULT_SPEED && Centred_s > FAULT_AFTER_S ? Fast_s + dt : 0.0f;
        if (Fast_s > FAULT_FOR_S) {
            Fault = true;
            link_log('E', "position hold off for this flight: moving %.1f m/s with the sticks centred", speed);
            return;
        }
        if (!Set && speed < HOLD_SET) Set = true;
        for (int k = 0; k < 2; k++) {
            const float go = Set && k == 0 ? Go : 0.0f;
            if (Set) Err[k] = constrain(Err[k] + (go - Vel[k]) * dt, -HOLD_REACH, HOLD_REACH);
            const float e = go + constrain(HOLD_P * Err[k], -HOLD_SPEED, HOLD_SPEED) - Vel[k];
            Int[k]        = constrain(Int[k] + HOLD_I * e * dt, -HOLD_I_MAX, HOLD_I_MAX);
            acc[k]        = HOLD_V * e + Int[k];
        }
        const bool steady = Set && speed < 0.2f && fabsf(Yaw_rate) < 0.2f && Mode == FLIGHT_MODE;
        Steady_s = steady ? Steady_s + dt : 0.0f;
        if (Steady_s > LEVEL_AFTER_S) {
            Level_s += dt;
            for (int k = 0; k < 2; k++) Level_sum[k] += Int[k] * dt;
        }
        Holding = true;
    }
    const float f   = constrain(acc[0] / 9.81f, -HOLD_TILT, HOLD_TILT), r = constrain(acc[1] / 9.81f, -HOLD_TILT, HOLD_TILT);
    Stick[ELEVATOR] = STICK_PITCH_SIGN * f / STICK_RAD;
    Stick[AILERON]  = STICK_ROLL_SIGN * r / STICK_RAD;
}
