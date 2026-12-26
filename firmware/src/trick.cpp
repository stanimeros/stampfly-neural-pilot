// See trick.hpp
#include "trick.hpp"
#include <Arduino.h>
#include "flight_control.hpp"
#include "mission.hpp"
#include "nn_pilot.hpp"
#include "poshold.hpp"
#include "rc.hpp"
#include "sensor.hpp"
#include "trick_core.hpp"

// With the motors running a fresh battery shows 3.9-4.0 V. Simulated (sim/check_tricks.py): 3.8-4.0 V works 95%, the rest is called off; 3.6-3.8 V 67%
#define TRICK_VOLT    3.80f
#define TRICK_MIN_M   0.90f   // above what is below: it comes back ~0.1 m under where it started
#define TRICK_MAX_M   1.40f
#define TRICK_FRONT_MM 1000
#define TRICK_AFTER_S 4.0f    // of normal flight first: the hover thrust is an average over 1 s
#define TRICK_LAST_S  1.5f    // after the turn at most: then normal flight has it, and lands if there is no height reading

static trick::Core Core;
static float Own = 0.0f, Watched_s = 0.0f;  // duty this drone needs over hover_duty()
static float Raw = 0.0f;                     // last height sensor reading of the trick, m
static bool Gyro_only = false;

static void gyro_only(bool on) {  // in a fall the accelerometer does not know where down is
    Gyro_only = on;
    ahrs_set_gain(on ? 0.0f : 0.1f);  // stock (AHRS_NORMAL_GAIN)
}

void trick_watch(void) {
    if (Gyro_only && Mode != FLIP_MODE) gyro_only(false);  // killed in the middle of it
    const float dt = constrain(Interval_time, 0.0f, 0.03f);
    if (Mode != FLIGHT_MODE || Clearance < 0.3f) {
        Watched_s = 0.0f;
        return;
    }
    if (Watched_s == 0.0f) Own = 0.0f;
    Watched_s += dt;
    Own += (Thrust_command / (float)BATTERY_VOLTAGE - hover_duty(Voltage) - Own) * dt;
}

bool trick_start(void) {
    const char *why = nullptr;
    if (Nn_selected || Nn_active)
        why = "PID only";
    else if (mission_testing())
        why = "a test is running";
    else if (Watched_s < TRICK_AFTER_S)
        why = "hover a few seconds first";
    else if (Voltage < TRICK_VOLT)
        why = "battery too low, needs a fresh one";
    else if (!tof_fresh(200) || Clearance < TRICK_MIN_M)
        why = "too low, go up to 1 m";
    else if (Altitude2 > TRICK_MAX_M)
        why = "too high";
    else if (Front_mm < TRICK_FRONT_MM)
        why = "something ahead";
    else if (fabsf(Alt_velocity) > 0.3f || fmaxf(fabsf(Roll_angle), fabsf(Pitch_angle)) > 0.3f)
        why = "not steady";
    if (why) {
        link_log('W', "roll refused: %s (%.2f V, %.2f m)", why, (float)Voltage, (float)Clearance);
        return false;
    }
    float vel[2], err[2];
    bool view, set;
    poshold_state(vel, err, &view, &set);
    Core.start(trick::ROLL, Roll_angle, Pitch_angle, Yaw_angle, Altitude2, Alt_velocity, vel[0], vel[1]);
    Raw = 0.0f;
    Flip_flag = 1;       // rate_control(): no height loop on the thrust
    gyro_only(true);
    Mode = FLIP_MODE;
    link_log('I', "roll: start at %.2f m, %.2f V, hover %+.3f", (float)Altitude2, (float)Voltage, Own);
    return true;
}

static void finish(void) {
    float vel[2];
    Core.ground_speed(vel);
    poshold_resume(vel);
    gyro_only(false);
    const bool seen = Core.stage == trick::READY;
    if (seen) sensor_resume(Raw, Core.z, Core.climbing());
    trick_handover();
    Flip_flag = 0;
    Mode      = FLIGHT_MODE;
    const char *how = Core.hit ? "touched something" : Core.wrong ? "called off, height sensor disagrees" : Core.weak ? "called off, too weak" : "done";
    link_log(strcmp(how, "done") ? 'W' : 'I', "roll: %s after %.2f s, %.2f m, %+.2f m/s%s", how, Core.t, Core.z, Core.climbing(), seen ? "" : ", no height reading");
    if (Core.hit) mission_request("land");
}

void trick_update(void) {
    const float w[3] = {Roll_rate, Pitch_rate, Yaw_rate};
    const float duty = (FrontRight_motor_duty + FrontLeft_motor_duty + RearRight_motor_duty + RearLeft_motor_duty) / 4;
    const float hover = hover_duty(Voltage);
    Core.step(constrain(Interval_time, 0.001f, 0.03f), w, hypotf(Accel_x, Accel_y), duty, hover + constrain(Own, -0.15f * hover, 0.15f * hover));
    Roll_rate_reference  = Core.ref[0];
    Pitch_rate_reference = Core.ref[1];
    Yaw_rate_reference   = Core.ref[2];
    Thrust_command       = Core.thrust * (float)BATTERY_VOLTAGE;
    if (Core.stage == trick::LOST)
        mission_kill("lost it in the roll");
    else if (Core.stage == trick::READY || (Core.stage == trick::CATCH && (Core.stage_t > TRICK_LAST_S || Core.blind_s > trick::Core::BLIND_MAX)))
        finish();
}

bool trick_blind(void) { return Mode == FLIP_MODE && !Core.sees(); }

void trick_height(float raw, float off) {
    if (raw <= 0.02f || raw > 2.5f) return;
    Raw = raw;
    Core.measure(raw + off);
}

float trick_z(void) { return Core.z; }
float trick_vz(void) { return Core.climbing(); }
