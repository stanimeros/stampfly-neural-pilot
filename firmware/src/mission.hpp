// Autonomous hop mission and failsafes.
// Requests arrive from the BLE task; mission_update() applies them inside the 400 Hz loop.
#ifndef MISSION_HPP
#define MISSION_HPP

#include <stdint.h>
#include <stddef.h>

bool tof_fresh(uint32_t max_ms);  // a bottom ToF reading within max_ms
extern bool Land_routine;         // last landing was routine (land command, hop timer, touchdown), not a failsafe
#define CEILING_M   1.5f  // above this (takeoff floor) it sinks gently back, see flight_control.cpp
#define CLEARANCE_MIN_M 0.25f  // and never closer than this unless the pilot holds down
#define CLEARANCE_MAX_M 1.1f  // never further than this from whatever is below: the ToF's reliable range
#define ALT_REF_CAP 1.2f  // highest the pilot can climb to (m above the takeoff floor, see sensor.cpp)
bool mission_takeoff_pending(void);  // Hop pressed: calibrating, about to take off
void mission_update(void);                        // call once per control loop, before the mode switch
void mission_request(const char *id);             // "takeoff" | "land" | "kill" (thread-safe)
void mission_test_part(const char *text);         // one part of a test flight, from the app (thread-safe)
bool mission_testing(void);                       // a test part is running
extern volatile float Test_climb;                  // test part "climb": its up button, 1 (0 otherwise)
extern volatile float Test_step, Test_roll, Test_pitch, Test_yaw;  // test flight steps (0 otherwise): thrust part of hover, stick units, turn button
void mission_set_param(const char *key, float v);  // "alt" | "hover" | "nn" (1 = network flies, 0 = PID)
void mission_kill(const char *reason);             // motors off now
void mission_manual_input(void);                  // a non-zero stick arrived: no hop timer
int mission_telemetry(char *buf, size_t len);     // one telemetry line, returns length

#endif
