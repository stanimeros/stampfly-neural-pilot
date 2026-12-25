// See nn_pilot.hpp. What the network sees is built in nn_core.hpp; here only where each input comes from on the drone.
#include "nn_pilot.hpp"
#include <Arduino.h>
#include "flight_control.hpp"
#include "mission.hpp"
#include "nn_core.hpp"
#include "poshold.hpp"
#include "rc.hpp"
#include "sensor.hpp"

#define NN_TILT_MAX    25.0f  // deg: more -> the PID lands it
#define NN_TOO_HIGH    1.5f   // m (CEILING_M)
#define NN_ALT_ERR_MAX 0.30f  // m from its height target while holding
#define NN_SAT_MS      500    // a roll/pitch/yaw output pinned at its limit this long

volatile float Nn_out[4]     = {0, 0, 0, 0};
volatile uint16_t Nn_us      = 0;
volatile uint8_t Nn_ok       = 0;
volatile uint8_t Nn_selected = 0;
volatile uint8_t Nn_active   = 0;

static nn::Core Core;
static bool Used = false;  // it starts once per flight, at the first loop of the take-off
static float Take_alt = 0.6f;
static uint32_t Active_since = 0, Sat_since = 0;

void nn_pilot_init(void) {
    float y[NN_P_OUT];
    const uint32_t t0 = micros();
    for (int i = 0; i < 20; i++) nn::forward(NN_P_TEST_IN, y);
    const float us = (micros() - t0) / 20.0f;
    float err = 0;
    for (int k = 0; k < NN_P_OUT; k++) err = fmaxf(err, fabsf(y[k] - NN_P_TEST_OUT[k]));
    Nn_ok = err < 2e-3f;  // the fast tanh is within 1e-3
    link_log(Nn_ok ? 'I' : 'E', "NN pilot (%s): self-test %s (max err %.5f), %.0f us a pass", NN_P_NAME, Nn_ok ? "ok" : "FAILED", err, us);
}

static nn::In inputs(void) {
    nn::In s;
    s.dt        = Interval_time;
    s.landing   = Mode == AUTO_LANDING_MODE;
    s.take_alt  = Take_alt;
    s.stick_z   = Stick_input[2] + Test_climb;
    s.stick_r   = Stick[RUDDER] + Test_yaw;
    s.roll_ref  = Roll_angle_reference;  // the sticks', or position hold's with them centred (as in training)
    s.pitch_ref = Pitch_angle_reference;
    s.roll = Roll_angle, s.pitch = Pitch_angle, s.yaw = Yaw_angle;
    s.p = Roll_rate, s.q = Pitch_rate, s.r = Yaw_rate;
    s.z = Altitude2, s.vz = Alt_velocity, s.below = Clearance;
    s.volt = Voltage;
    s.push = -Accel_z_raw;  // g, 1 standing still (nn_core filters it)
    poshold_state(s.vel, s.err, &s.view, &s.set);
    return s;
}

// On trouble the PID takes over to land (it never takes over to keep flying)
static void stop(const char *why) {
    Nn_active = 0;
    reset_attitude_pids();  // wound up while the network was flying
    reset_climb_pid();
    link_log('W', "NN pilot stopped: %s (after %.1f s) -> PID landing", why, (millis() - Active_since) / 1000.0f);
    if (Mode == FLIGHT_MODE) mission_request("land");
}

static void supervise(void) {
    const uint32_t now = millis();
    bool pinned = false;
    for (int k = 1; k < 4; k++) pinned |= fabsf(Core.out[k]) >= 0.99f;
    Sat_since = pinned ? (Sat_since ? Sat_since : now) : 0;
    if (Mode == AUTO_LANDING_MODE && !Land_routine)
        stop("a failsafe landing");
    else if (fmaxf(fabsf(Roll_angle), fabsf(Pitch_angle)) * (float)RAD_TO_DEG > NN_TILT_MAX)
        stop("tilt over 25 deg");
    else if (Altitude2 > NN_TOO_HIGH)
        stop("too high (over 1.5 m)");
    else if (Core.phase == nn::FLYING && !Core.following && fabsf(Core.z_hold - Altitude2) > NN_ALT_ERR_MAX)
        stop("height 0.3 m off target");
    else if (!tof_fresh(300))
        stop("height sensor silent");
    else if (Sat_since && now - Sat_since > NN_SAT_MS)
        stop("an output pinned at its limit");
}

void nn_pilot_update(void) {
    const bool airborne = Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE;
    if (!airborne) {
        Nn_active = 0;
        Used      = false;
        for (int k = 0; k < 4; k++) Nn_out[k] = 0;
        return;
    }
    if (!Nn_active) {
        if (Used || !Nn_selected || !Nn_ok || Mode != FLIGHT_MODE || !tof_fresh(300)) return;
        Used = true, Nn_active = 1;
        Take_alt     = Alt_ref;  // mission.cpp's take-off height
        Active_since = millis();
        Sat_since    = 0;
        Core.reset(inputs());
        link_log('I', "NN pilot flying (%s): take-off to %.2f m", NN_P_NAME, Take_alt);
    }
    const uint32_t t0 = micros();
    Core.step(inputs());
    for (int k = 0; k < 4; k++) Nn_out[k] = Core.out[k];
    Nn_us = (uint16_t)min<uint32_t>(micros() - t0, 65535);
    supervise();
}

void nn_pilot_duty(float duty[4]) {
    const float hover = hover_duty(Voltage);
    nn::Core::duty(Core.out, hover, duty);
    for (int k = 0; k < 4; k++) duty[k] += Test_step * hover;  // thrust test steps, on top as for the PID
}
