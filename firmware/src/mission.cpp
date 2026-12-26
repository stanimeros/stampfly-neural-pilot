// Autonomous hop mission and failsafes. See mission.hpp.
//
// Hop: take off to P_alt, hold altitude, land by itself after CLIMB_MS + P_hover.
// Manual: once the app sends a non-zero stick, the hop timer is off and it flies until landed.
// Hop calibrates the gyro first, on the ground: the drone must be still, but may stand up to START_MAX_DEG tilted.
// "Level" (how far the sensor sits from it) is measured on the ground only once, the first time, on flat ground. It is
// kept in flash, and every flight that holds its place for a while corrects it a little.
// Obstacle stop: forward stick is ignored when the front ToF sees something within FRONT_STOP_MM,
// and the drone tilts back, harder the closer it gets. Front only: no sensors on the sides or back.
// Test flights: planned in the app, which sends the parts one by one after a Hop (see mission_test_part).
// Any pilot input ends them; Land and Kill work as always.
// Failsafes, checked every loop (400 Hz):
//   kill command or tilt > TILT_KILL_DEG     -> motors off immediately (the tilt not during a trick, trick.cpp)
//   land command, link lost, hop finished,
//   above CEILING_M, or battery low          -> automatic landing
#include "flow.hpp"
#include "poshold.hpp"
#include "mission.hpp"
#include <Arduino.h>
#include <Preferences.h>
#include <math.h>
#include "flight_control.hpp"
#include "sensor.hpp"
#include "rc.hpp"
#include "blackbox.hpp"
#include "baro.hpp"
#include "nn_pilot.hpp"
#include "trick.hpp"

#define REQ_NONE    0
#define REQ_TAKEOFF 1
#define REQ_LAND    2
#define REQ_KILL    3
#define REQ_ROLL    4

#define CLIMB_MS           3000
#define TILT_KILL_DEG      60.0f
#define MIN_TAKEOFF_VOLT   3.7f
// Height sensor failsafes (fw 0.6.1 flew with a frozen bottom ToF: it read 'on the floor', climbed ~3 m, and the
// landing then saw 'touched down' and cut the motors at height). The barometer is independent of the ToF.
#define TOF_FRESH_MS       200   // takeoff needs a bottom ToF reading this recent
#define TOF_STALE_MS       300   // in flight, no reading for this long -> land (not trusting the ToF's touchdown)
#define BARO_CEILING_M     3.5f  // barometer says this far above the takeoff point -> land (see baro_climb_m)
#define TOUCHDOWN_M        0.12f  // pilot going down and this close to whatever is below -> land on it
#define TOUCHDOWN_LOOPS    100    // for 0.25 s
#define FRONT_STOP_MM      250   // kept free ahead, as CLEARANCE_MIN_M below
#define FRONT_AIM_M        0.35f // the brake aims here, so that 0.25 m stays free
#define FRONT_SLOW_M       1.20f // from here in, the forward stick counts less and less: nothing left at FRONT_AIM_M
#define BRAKE_FROM_M       2.0f  // nearer than this the closing speed is limited to BRAKE_SPEED x the way left to FRONT_AIM_M
#define BRAKE_SPEED        0.5f  // m/s per m
#define BRAKE_GAIN         0.6f  // Stick units back per m/s too fast
#define BRAKE_MAX          0.32f // = the pilot's own full stick, about 11 deg
#define FRONT_LATE_S       0.2f  // how old a front reading is when it is used
#define FORWARD_STICK      0.32f // Stick units at full forward (rc.cpp, STICK_TILT_SCALE)
#define FRONT_CLEAR_MM     350   // hysteresis: "clear" only beyond this
#define BACKOFF_STICK      0.16f // Stick units back when 0.2 m inside FRONT_AIM_M, about 6 deg

#define TRIM_SETTLE_LOOPS  200  // 0.5 s for the attitude estimate to settle after the gyro calibration
#define TRIM_SAMPLE_LOOPS  200  // then average 0.6 s
#define QUICK_SETTLE       70   // hop again soon after a calibration: 0.2 s for the attitude estimate,
#define QUICK_LOOPS        100  // 0.3 s to see that the gyro offset still holds
#define QUICK_MS           600000
#define START_MAX_DEG      5.0f  // take off from this tilted at most: it slides ~0.6 m before it has levelled out (sim)
#define LEVEL_LEARN        0.5f  // part of the level error a flight showed that goes into the stored level: the rest may be draught
#define LEVEL_STEP_DEG     0.5f  // at most this much per flight
#define QUICK_DPS          1.0f  // gyro error
#define TRIM_MAX_DEG       3.0f // more than this is not a trim error: the surface is not flat. Real trim is
                                // -0.5..-0.9 deg; flight 7 accepted -4.6 and flew tilted into a shelf
#define AHRS_SETTLE_GAIN   1.0f // Madgwick beta while settling: a 30 deg error is gone in ~0.2 s
#define AHRS_NORMAL_GAIN   0.1f // stock beta (MadgwickAHRS.h betaDef)

void motor_stop(void);
extern uint16_t OffsetCounter;

static volatile uint8_t Request  = REQ_NONE;
static volatile float P_alt      = 0.60f;
static volatile float P_hover    = 15.0f;  // untouched hop hovers this long, then lands. Any control = manual (no time limit)
static uint32_t Flight_start_ms  = 0;
static uint8_t Last_mode         = 255;
static volatile bool Manual      = false;
static int Trim_count            = -1;  // -1 idle, else loops spent parked since calibration started
static float Trim_roll_sum = 0, Trim_pitch_sum = 0;
static uint32_t Calibrated_ms    = 0;   // last good calibration, 0 = none to rely on
static int Quick_count           = -1;  // -1 idle, else loops of the quick check
static bool Level_known          = false;  // Trim_roll/pitch hold a level measured before (this boot or from flash)
static bool Takeoff_pending      = false;  // Hop pressed: calibrating, takes off when done

static const char *mode_name(uint8_t m) {
    switch (m) {
        case INIT_MODE: return "INIT";
        case AVERAGE_MODE: return "CAL";
        case FLIGHT_MODE: return "FLY";
        case PARKING_MODE: return "PARK";
        case LOG_MODE: return "LOG";
        case AUTO_LANDING_MODE: return "LAND";
        case FLIP_MODE: return "FLIP";
        default: return "?";
    }
}

static float tilt_deg(void) {
    return fmaxf(fabsf(Roll_angle), fabsf(Pitch_angle)) * (float)RAD_TO_DEG;
}

// Pilot is holding down and it is about to touch the floor, a bed or a table
bool tof_fresh(uint32_t max_ms) { return millis() - Tof_last_ms < max_ms; }

// Barometer height, a backup for a ToF that reads but lies. The props lower the pressure at the sensor: it reads
// 0.4-0.9 m high once they spin, before leaving the floor (fw 0.6.2 landed itself at a real 1.08 m with a ceiling
// zeroed on the floor). So it is re-zeroed at liftoff (first ToF >= 0.3 m) to match the ToF, then only drift is
// left: up to 2.14 m read on 23 logged flights that never went above 1.5 m. Before liftoff the floor zero stays.
static float Baro_ref_pa    = 0.0f;   // pressure at the reference point
static float Baro_ref_m     = 0.0f;   // height of the reference point (0 = floor, ToF height at liftoff)
static float Baro_smooth_pa = 0.0f;   // ~0.4 s average (single samples jump 0.1-0.2 m)
static bool  Baro_lifted    = false;

static void baro_reset(void) {
    Baro_ref_pa = Baro_smooth_pa = Baro_pa;
    Baro_ref_m  = 0.0f;
    Baro_lifted = false;
}

static float baro_climb_m(void) {  // height above the takeoff point from the barometer (0 if unknown)
    static uint32_t last_ms = 0;
    const uint32_t now = millis();
    if (Baro_ref_pa <= 0.0f || Baro_pa <= 0.0f) return 0.0f;
    Baro_smooth_pa += fminf((now - last_ms) / 400.0f, 1.0f) * (Baro_pa - Baro_smooth_pa);
    last_ms = now;
    if (!Baro_lifted && Clearance >= 0.3f && tof_fresh(TOF_STALE_MS)) {
        Baro_ref_pa = Baro_smooth_pa;
        Baro_ref_m  = Clearance;
        Baro_lifted = true;
    }
    return Baro_ref_m + (Baro_ref_pa - Baro_smooth_pa) * 0.085f;
}

static bool touchdown(void) {
    static uint16_t count = 0;
    const bool going_down = Stick_input[2] <= -0.2f && millis() - Flight_start_ms > CLIMB_MS;
    count = (going_down && Clearance < TOUCHDOWN_M && tof_fresh(TOF_STALE_MS)) ? count + 1 : 0;
    return count >= TOUCHDOWN_LOOPS;
}

static void kill(const char *reason) {
    motor_stop();
    Mode          = PARKING_MODE;
    Calibrated_ms = 0;
    link_log('E', "KILL: %s", reason);
}

void mission_kill(const char *reason) { kill(reason); }

bool Land_routine = false;  // the pilot's land command, the hop timer or a touchdown: the network may land it itself

static void land(const char *reason) {
    Land_routine = strcmp(reason, "land command") == 0 || strcmp(reason, "hop complete") == 0 ||
                   strcmp(reason, "touched down") == 0;
    Mode = AUTO_LANDING_MODE;
    link_log('W', "auto land: %s", reason);
}

// Test flights: the plans are in the app (app/lib/core/test_flights.dart). It sends Hop, then one part at a time
// ("t:kind,amount,ms,cycles"); here is only what needs exact timing or the drone's own sensors. Recorded at 100 Hz.
//   thrust (part of hover), roll, pitch (stick units, 0.32 = full stick), turn (turn button): +amount, 0, -amount, 0, each ms
//     long, `cycles` times. For fitting the simulator (PID flights), and to compare the PID and the network
//   roll_swing, pitch_swing: +, -, -, +: tilted long enough to really move sideways (~0.5 m), and back where it started
//   climb: "up" held until this height (m)      go: the spot of position hold walks this far forward (m, below 0 = back)
//   home: back to where the first go started    rest: hover.   These last at most ms
// Any pilot input ends the test: the pilot flies on and lands with Land. No next part for TEST_IDLE_MS: it lands.
enum { T_REST, T_THRUST, T_ROLL, T_PITCH, T_YAW, T_ROLL_SWING, T_PITCH_SWING, T_CLIMB, T_GO, T_HOME, T_KINDS };
static const char *const T_ID[T_KINDS]   = {"rest", "thrust", "roll", "pitch", "turn", "roll_swing", "pitch_swing", "climb", "go", "home"};
static const char *const T_NAME[T_KINDS] = {"rest", "thrust steps", "roll steps", "pitch steps", "turn steps", "roll swings",
                                            "pitch swings", "climb", "go", "home"};  // the analysis finds each part by "test: name"
static const float T_MOST[T_KINDS]       = {0, 0.15f, 0.32f, 0.32f, 1.0f, 0.32f, 0.32f, 1.0f, 3.0f, 0};
struct TestPart {
    uint8_t kind;
    float amp;
    uint16_t ms;
    uint8_t cycles;
};
#define TEST_IDLE_MS 15000
#define GO_SPEED     0.4f  // m/s, about as fast as the pilot crosses a bed by hand

volatile float Test_step = 0.0f, Test_roll = 0.0f, Test_pitch = 0.0f, Test_yaw = 0.0f;  // added in flight_control.cpp
volatile float Test_climb = 0.0f;
static TestPart Part_new, Part;               // from the app (BLE task), and the one running
static volatile bool Part_waiting = false;
static bool Test_flight           = false;    // a part arrived this flight: no hop timer
static bool Test_over             = false;    // stopped this flight: no more parts
static bool Testing               = false;    // a part is running
static uint32_t Test_t0 = 0, Test_idle_ms = 0;
static float Go_to = 0.0f, Home = 0.0f;       // m forward of the take-off (poshold_spot)
static bool Home_set = false;

void mission_test_part(const char *text) {  // "kind,amount,ms,cycles"
    char id[16];
    float amp = 0;
    int ms = 0, cycles = 0;
    if (sscanf(text, "%15[^,],%f,%d,%d", id, &amp, &ms, &cycles) == 4 && !Part_waiting && isfinite(amp))
        for (int k = 0; k < T_KINDS; k++)
            if (strcmp(id, T_ID[k]) == 0) {
                Part_new     = {(uint8_t)k, constrain(amp, -T_MOST[k], T_MOST[k]), (uint16_t)constrain(ms, 50, 20000), (uint8_t)constrain(cycles, 0, 10)};
                Part_waiting = true;
                return;
            }
    link_log('W', "test part not understood: %s", text);
}

static void test_outputs(int kind, float v) {
    Test_step  = kind == T_THRUST ? v : 0.0f;
    Test_roll  = kind == T_ROLL || kind == T_ROLL_SWING ? v : 0.0f;
    Test_pitch = kind == T_PITCH || kind == T_PITCH_SWING ? v : 0.0f;
    Test_yaw   = kind == T_YAW ? v : 0.0f;
    Test_climb = kind == T_CLIMB ? 1.0f : 0.0f;
    poshold_go(kind == T_GO || kind == T_HOME ? (Go_to > poshold_spot() ? GO_SPEED : -GO_SPEED) : 0.0f);
}

static void test_stop(const char *why) {
    if (!Test_flight) return;
    link_log('I', "test flight: %s", why);
    Test_over   = true;
    Test_flight = Testing = false;
    test_outputs(T_REST, 0.0f);
}

static void test_reset(void) {  // at every take-off
    Test_flight = Test_over = Testing = Part_waiting = Home_set = false;
    test_outputs(T_REST, 0.0f);
}

static bool test_left_alone(void) { return !Testing && millis() - Test_idle_ms > TEST_IDLE_MS; }

// Called every loop
static void test_update(void) {
    if (Mode != FLIGHT_MODE) {
        Part_waiting = false;
        if (Test_flight) test_stop("over");
        return;
    }
    if (Manual) test_stop("you took control: fly on, land with Land");
    if (Part_waiting) {
        Part         = Part_new;
        Part_waiting = false;
        if (Manual || Test_over) return;
        Test_flight = Testing = true;
        Test_t0               = millis();
        const float spot      = poshold_spot();
        if (Part.kind == T_GO) {
            if (!Home_set) Home = spot, Home_set = true;
            Go_to = spot + Part.amp;
        } else if (Part.kind == T_HOME)
            Go_to = Home_set ? Home : spot;
        link_log('I', "test: %s", T_NAME[Part.kind]);
        test_outputs(Part.kind, 0.0f);
    }
    if (!Testing) return;
    const uint32_t t = millis() - Test_t0;
    const bool walks = Part.kind == T_GO || Part.kind == T_HOME;
    bool done;
    if (Part.cycles) {
        done = t >= 4u * Part.cycles * Part.ms;
        static const float step[4] = {1.0f, 0.0f, -1.0f, 0.0f}, swing[4] = {1.0f, -1.0f, -1.0f, 1.0f};
        const float *shape = Part.kind == T_ROLL_SWING || Part.kind == T_PITCH_SWING ? swing : step;
        if (!done) test_outputs(Part.kind, Part.amp * shape[(t / Part.ms) % 4]);
    } else
        done = t >= Part.ms || (Part.kind == T_CLIMB && Altitude2 >= Part.amp);
    if (walks && !done) {  // there, or past it?
        const float left = Go_to - poshold_spot();
        static bool ahead;
        if (t < 5) ahead = left > 0;
        done = ahead != (left > 0);
    }
    if (!done) return;
    if (walks) link_log('I', "now %.2f m forward of home", poshold_spot() - Home);
    Testing      = false;
    Test_idle_ms = millis();
    test_outputs(T_REST, 0.0f);
}

bool mission_testing(void) { return Testing; }

void mission_request(const char *id) {
    if (strcmp(id, "kill") == 0)
        Request = REQ_KILL;  // kill always wins
    else if (strcmp(id, "land") == 0) {
        if (Request != REQ_KILL) Request = REQ_LAND;
    } else if (strcmp(id, "takeoff") == 0) {
        if (Request == REQ_NONE) Request = REQ_TAKEOFF;
    } else if (strcmp(id, "roll") == 0) {
        if (Request == REQ_NONE) Request = REQ_ROLL;
    } else
        link_log('W', "unknown control '%s'", id);
}

void mission_set_param(const char *key, float v) {
    if (strcmp(key, "alt") == 0) {
        P_alt = constrain(v, 0.15f, 1.0f);
        link_log('I', "height set to %.2f m", (float)P_alt);
    } else if (strcmp(key, "hover") == 0) {
        P_hover = constrain(v, 1.0f, 15.0f);
        link_log('I', "hover set to %.0f s", (float)P_hover);
    } else if (strcmp(key, "nn") == 0) {
        // Who flies: only changes on the ground, so a flight never swaps pilots in the air
        if (Mode != PARKING_MODE || Takeoff_pending)
            link_log('W', "pilot not changed: only while parked");
        else if (v >= 0.5f && !Nn_ok)
            link_log('E', "pilot not changed: the network failed its self-test");
        else {
            Nn_selected = v >= 0.5f;
            link_log('I', "pilot: %s", Nn_selected ? "network" : "PID");
        }
    } else
        link_log('W', "unknown param '%s'", key);
}

void mission_manual_input(void) {
    if (!Manual && Mode == FLIGHT_MODE) {
        Manual = true;
        link_log('I', "manual control: hop timer off");
    }
}

static void start_flight(void) {
    Stick[AILERON] = Stick[ELEVATOR] = Stick[THROTTLE] = Stick[RUDDER] = 0;
    Manual          = false;
    baro_reset();
    Mode            = FLIGHT_MODE;
    Alt_ref         = P_alt;
    Flight_start_ms = millis();
    flow_reset();
    poshold_start();
    test_reset();
    link_log('I', "takeoff: hop to %.2f m, hover %.0f s", (float)P_alt, (float)P_hover);
}

static void level_load(void) {  // once, at the first Hop after boot
    static bool tried = false;
    if (tried) return;
    tried = true;
    Preferences p;
    if (!p.begin("level", true)) return;  // never saved
    const float r = p.getFloat("roll", NAN), q = p.getFloat("pitch", NAN);
    p.end();
    const float most = TRIM_MAX_DEG * (float)DEG_TO_RAD;
    if (!(fabsf(r) <= most && fabsf(q) <= most)) return;  // also NAN
    Trim_roll   = r;
    Trim_pitch  = q;
    Level_known = true;
}

static void level_save(void) {  // motors off only: writing flash stops the loop for a moment
    Level_known = true;
    Preferences p;
    if (!p.begin("level", false)) {
        link_log('E', "level not saved");
        return;
    }
    p.putFloat("roll", Trim_roll);
    p.putFloat("pitch", Trim_pitch);
    p.end();
}

static void level_learn(void) {  // after a landing, parked
    float r, q;
    if (!Level_known || !poshold_level(&r, &q)) return;
    const float step = LEVEL_STEP_DEG * (float)DEG_TO_RAD, most = TRIM_MAX_DEG * (float)DEG_TO_RAD;
    Trim_roll  = constrain(Trim_roll + constrain(LEVEL_LEARN * r, -step, step), -most, most);
    Trim_pitch = constrain(Trim_pitch + constrain(LEVEL_LEARN * q, -step, step), -most, most);
    level_save();
    link_log('I', "level learned in the air: was off %.1f / %.1f, now roll %.1f, pitch %.1f deg", r * RAD_TO_DEG, q * RAD_TO_DEG,
             Trim_roll * RAD_TO_DEG, Trim_pitch * RAD_TO_DEG);
}

static void start_calibration(void) {
    if (!Level_known) Trim_roll = Trim_pitch = 0;  // measure the raw angles
    OffsetCounter = 0;           // without this the gyro calibration would be skipped
    Mode          = INIT_MODE;   // stock INIT -> CAL (gyro, 2 s) -> PARK
    Trim_count    = 0;
    Trim_roll_sum = Trim_pitch_sum = 0;
    link_log('I', Level_known ? "calibrating before takeoff: keep it still" : "first calibration: keep it flat and still");
}

// Standing too tilted to take off? Says so and cancels.
static bool too_tilted(float r, float p, float most) {
    if (fabsf(r) * RAD_TO_DEG <= most && fabsf(p) * RAD_TO_DEG <= most) return false;
    Takeoff_pending = false;
    link_log('W', "takeoff cancelled: tilted %.1f / %.1f deg, %.0f at most", r * RAD_TO_DEG, p * RAD_TO_DEG, most);
    return true;
}

static void takeoff_now(void) {
    if (!Takeoff_pending) return;
    Takeoff_pending = false;
    if (!rc_isconnected())
        link_log('W', "takeoff cancelled: no heartbeat");
    else if (Voltage < MIN_TAKEOFF_VOLT)
        link_log('W', "takeoff cancelled: battery %.2f V", (float)Voltage);
    else if (!tof_fresh(TOF_FRESH_MS))
        link_log('E', "takeoff cancelled: height sensor (bottom ToF) silent");
    else
        start_flight();
}

// Hop soon after a good calibration: 0.3 s parked and still, to see that the gyro still reads the same, then go.
// Anything off, and it calibrates as usual.
static void quick_check_update(void) {
    static float sum[5];
    if (Quick_count < 0) return;
    if (!Takeoff_pending || Mode != PARKING_MODE) {
        Quick_count = -1;
        ahrs_set_gain(AHRS_NORMAL_GAIN);
        return;
    }
    if (Quick_count == 0) {
        memset(sum, 0, sizeof(sum));
        ahrs_set_gain(AHRS_SETTLE_GAIN);
    }
    if (Quick_count == QUICK_SETTLE) ahrs_set_gain(AHRS_NORMAL_GAIN);
    if (Quick_count < QUICK_SETTLE) {
        Quick_count++;
        return;
    }
    const float now[5] = {Roll_angle, Pitch_angle, Roll_rate, Pitch_rate, Yaw_rate};
    for (int k = 0; k < 5; k++) sum[k] += now[k] * (float)RAD_TO_DEG / QUICK_LOOPS;
    if (++Quick_count < QUICK_SETTLE + QUICK_LOOPS) return;
    Quick_count = -1;
    if (fabsf(sum[2]) > QUICK_DPS || fabsf(sum[3]) > QUICK_DPS ||
        fabsf(sum[4]) > QUICK_DPS) {
        start_calibration();
        return;
    }
    if (too_tilted(sum[0] * (float)DEG_TO_RAD, sum[1] * (float)DEG_TO_RAD, START_MAX_DEG)) return;
    Roll_rate_offset  = Roll_rate_offset + sum[2] * (float)DEG_TO_RAD;
    Pitch_rate_offset = Pitch_rate_offset + sum[3] * (float)DEG_TO_RAD;
    Yaw_rate_offset   = Yaw_rate_offset + sum[4] * (float)DEG_TO_RAD;
    link_log('I', "last calibration still good");
    takeoff_now();
}

// Runs every loop: after the gyro calibration, samples the level trim while parked, then takes off
static void calibration_update(void) {
    if (Trim_count < 0 || Mode != PARKING_MODE) return;
    // Let the attitude estimate snap to the accelerometer while settling: at the normal gain a guess left over
    // from being carried converges only a few deg/s and failed the tilt check while sitting still (32, then 14 deg).
    if (Trim_count == 0) ahrs_set_gain(AHRS_SETTLE_GAIN);
    Trim_count++;
    if (Trim_count == TRIM_SETTLE_LOOPS) ahrs_set_gain(AHRS_NORMAL_GAIN);
    if (Trim_count <= TRIM_SETTLE_LOOPS) return;
    Trim_roll_sum += Roll_angle;
    Trim_pitch_sum += Pitch_angle;
    if (Trim_count < TRIM_SETTLE_LOOPS + TRIM_SAMPLE_LOOPS) return;

    float r = Trim_roll_sum / TRIM_SAMPLE_LOOPS, p = Trim_pitch_sum / TRIM_SAMPLE_LOOPS;
    Trim_count = -1;
    if (too_tilted(r, p, Level_known ? START_MAX_DEG : TRIM_MAX_DEG)) return;
    if (!Level_known) {
        Trim_roll  = r;
        Trim_pitch = p;
        level_save();
    }
    link_log('I', "calibrated: level trim roll %.1f, pitch %.1f deg", Trim_roll * RAD_TO_DEG, Trim_pitch * RAD_TO_DEG);

    Calibrated_ms = millis();
    takeoff_now();
}

static void center_sticks(void) {
    Stick[AILERON]  = 0;
    Stick[ELEVATOR] = 0;
    Stick[THROTTLE] = 0;
    Stick[RUDDER]   = 0;
}

bool mission_takeoff_pending(void) { return Takeoff_pending; }

void mission_update(void) {
    uint8_t req = __atomic_exchange_n(&Request, (uint8_t)REQ_NONE, __ATOMIC_SEQ_CST);
    test_update();
    trick_watch();
    static bool land_after = false;  // Land pressed during a trick: once it is level again
    if (Mode == FLIP_MODE && req == REQ_LAND) land_after = true;
    if (Mode == FLIGHT_MODE && land_after) req = req == REQ_KILL ? req : REQ_LAND;
    if (Mode != FLIP_MODE) land_after = false;
    bool airborne = (Mode == FLIGHT_MODE) || (Mode == AUTO_LANDING_MODE) || (Mode == FLIP_MODE);

    // Land or kill while calibrating before a hop: cancel the takeoff, let the calibration finish
    // (motors are off; interrupting the gyro calibration would leave it half done)
    if (Takeoff_pending && (req == REQ_LAND || req == REQ_KILL)) {
        Takeoff_pending = false;
        req             = REQ_NONE;
        link_log('W', "takeoff cancelled: Land or Kill pressed while preparing");
    }

    if (req == REQ_KILL) {
        kill("kill command");
    } else if (airborne && Mode != FLIP_MODE && tilt_deg() > TILT_KILL_DEG) {
        kill("tilt over 60 deg");
    } else if (Mode == FLIGHT_MODE) {
        if (req == REQ_LAND)
            land("land command");
        else if (!rc_isconnected())
            land("link lost");
        else if (!Manual && (Test_flight ? test_left_alone() : millis() - Flight_start_ms > CLIMB_MS + (uint32_t)(P_hover * 1000.0f)))
            land("hop complete");
        else if (!tof_fresh(TOF_STALE_MS))
            land("height sensor silent");
        else if (baro_climb_m() > BARO_CEILING_M)
            land("barometer: over 3.5 m above takeoff");
        else if (touchdown())
            land("touched down");
        else if (Under_voltage_flag >= UNDER_VOLTAGE_COUNT)
            land("battery low");
        else if (req == REQ_ROLL && trick_start())
            Manual = true;  // no hop timer after it
    } else if (req == REQ_TAKEOFF) {
        if (Mode != PARKING_MODE)
            link_log('W', "takeoff refused: not parked (%s)", mode_name(Mode));
        else if (!rc_isconnected())
            link_log('W', "takeoff refused: no heartbeat");
        else if (Voltage < MIN_TAKEOFF_VOLT)
            link_log('W', "takeoff refused: battery %.2f V", (float)Voltage);
        else if (!tof_fresh(TOF_FRESH_MS))
            link_log('E', "takeoff refused: height sensor (bottom ToF) silent");
        // No tilt check here: a bad gyro offset makes the estimate drift, and the calibration below
        // is what fixes it. calibration_update() refuses takeoff if it is really tilted (START_MAX_DEG).
        else if (Takeoff_pending || Trim_count >= 0)
            link_log('W', "takeoff refused: already calibrating");
        else if (blackbox_busy())
            link_log('W', "takeoff refused: black box is saving or sending, try again in a moment");
        else {
            Takeoff_pending = true;
            level_load();
            if (Calibrated_ms && millis() - Calibrated_ms < QUICK_MS)
                Quick_count = 0;
            else
                start_calibration();
        }
    } else if (req == REQ_LAND) {
        link_log('I', "land ignored: not flying (%s)", mode_name(Mode));
    }
    calibration_update();
    quick_check_update();

    // Sticks steer while flying or landing with a live link (landing: tilt and turn only); otherwise centred
    const bool steering = (Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE) && rc_isconnected();
    if (!steering) center_sticks();
    if (Mode == AUTO_LANDING_MODE) Stick[THROTTLE] = 0;
    if (Mode == FLIGHT_MODE && Alt_ref > ALT_REF_CAP) Alt_ref = ALT_REF_CAP;

    poshold_update(Interval_time);

    // Obstacle stop (front only)
    static bool blocked = false;
    int16_t front       = Front_mm;
    bool near = (Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE) && front < (blocked ? FRONT_CLEAR_MM : FRONT_STOP_MM);
    // Closing speed from the front readings (one every ~0.15 s). A jump of over 3 m/s is another object, not movement.
    static uint32_t front_seen = 0;
    static float front_prev = 9.999f, closing = 0.0f;
    if (Front_ms != front_seen) {
        const float f = front / 1000.0f, gap = (Front_ms - front_seen) / 1000.0f;
        const float v = (f < 4.0f && front_prev < 4.0f && gap < 0.5f) ? (front_prev - f) / gap : 0.0f;
        closing    = v < 3.0f ? 0.6f * constrain(v, 0.0f, 2.0f) + 0.4f * closing : 0.0f;
        front_prev = f;
        front_seen = Front_ms;
    }
    // Brake, whoever is causing the movement: 0.9.7 only weakened the forward stick, and drifted into the wall at 0.5 m/s
    // with the sticks centred (v8 flight 3)
    if ((Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE) && millis() - Front_ms < 500) {
        const float now  = front / 1000.0f - closing * FRONT_LATE_S;  // where the wall is by now
        const float left = now - FRONT_AIM_M;
        const float most = FORWARD_STICK * constrain(left / (FRONT_SLOW_M - FRONT_AIM_M), 0.0f, 1.0f);
        float back = 0.0f;
        if (front < BRAKE_FROM_M * 1000) back = BRAKE_GAIN * (closing - (left > 0 ? BRAKE_SPEED * left : 0.0f));
        back = constrain(max(back, BACKOFF_STICK * constrain(-left / 0.2f, 0.0f, 1.0f)), 0.0f, BRAKE_MAX);
        // Only ever less forward than the pilot asks: pulling back harder than this always counts
        const float limit = back > 0 ? -back : most;
        if (STICK_PITCH_SIGN * Stick[ELEVATOR] > limit) {
            Stick[ELEVATOR] = STICK_PITCH_SIGN * limit;
            poshold_blocked();
        }
    }
    if (near != blocked) {
        blocked = near;
        if (near) {
            link_log('W', "obstacle ahead %.2f m: forward blocked", front / 1000.0f);
            if (Testing) test_stop("stopped: obstacle ahead, landing");
        }
        else if (Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE)
            link_log('I', "path ahead clear");
    }

    if (Mode != Last_mode) {
        // The stock code cuts the motors on its own when acceleration goes over 2 g (a jolt)
        if (Mode == PARKING_MODE && (Last_mode == FLIGHT_MODE || Last_mode == AUTO_LANDING_MODE || Last_mode == FLIP_MODE) && OverG_flag)
            Calibrated_ms = 0, link_log('E', "motors cut: jolt (stock over-G protection)");
        else if (Mode == PARKING_MODE && Last_mode == AUTO_LANDING_MODE && Calibrated_ms)  // a normal landing, not a kill
            level_learn();
        link_log('I', "mode %s -> %s (alt %.2f m, bat %.2f V)", Last_mode == 255 ? "-" : mode_name(Last_mode),
                 mode_name(Mode), (float)Altitude2, (float)Voltage);
        Last_mode = Mode;
    }
}

int mission_telemetry(char *buf, size_t len) {
    bool flying = (Mode == FLIGHT_MODE) || (Mode == AUTO_LANDING_MODE);
    float ft    = flying ? (millis() - Flight_start_ms) / 1000.0f : 0.0f;
    int n = snprintf(buf, len, "mode=%s;alt=%.3f;ref=%.2f;bat=%.2f;roll=%.1f;pitch=%.1f;yaw=%.1f;front=%d;ft=%.1f;link=%d;nn=%d;vx=%.2f;vy=%.2f;fq=%d;hold=%d;test=%d",
                     Takeoff_pending ? "PREP" : mode_name(Mode), (float)Altitude2, flying ? (float)Alt_ref : (float)P_alt, (float)Voltage,
                     Roll_angle * (float)RAD_TO_DEG, Pitch_angle * (float)RAD_TO_DEG, Yaw_angle * (float)RAD_TO_DEG,
                     (int)Front_mm, ft, (int)rc_isconnected(), (int)Nn_selected, (float)Flow_vx, (float)Flow_vy,
                     Flow_ok ? (Flow_good ? Flow_quality : 0) : -1, (int)Holding, Test_over ? -1 : (int)Testing);
    return n < (int)len ? n : (int)len - 1;
}
