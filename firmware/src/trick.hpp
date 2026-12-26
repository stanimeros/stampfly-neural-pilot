// Barrel roll in the air, flown by the tuned PID (Mode FLIP_MODE). What to do when: trick_core.hpp; here the start checks, the
// drone's sensors and the hand-over back to normal flight. The network does not fly it.
#pragma once

void trick_watch(void);              // every loop of normal flight: this drone's real hover thrust and accelerometer error
bool trick_start(void);              // false: refused, and says why
void trick_update(void);             // every loop in FLIP_MODE, sets the rate targets and Thrust_command
bool trick_blind(void);              // the height sensor looks at the walls: do not read it
void trick_height(float raw_m, float off);  // a height sensor reading (0 = none), and what to add to it for the height above the take-off floor
float trick_z(void);                 // the trick's own height and climb speed
float trick_vz(void);
