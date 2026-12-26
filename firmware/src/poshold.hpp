#pragma once

// Position hold: with the sticks centred the drone stops and stays over its spot, using the floor sensor (flow.hpp).
// Pushing a stick tilts the drone as before. Without a view of the floor it flies level, as it did without this.
extern volatile bool Holding;  // it is steering right now

void poshold_start(void);               // at takeoff
void poshold_resume(const float vel[2]); // after a trick: moving this fast (forward, right), the old spot forgotten
void poshold_update(float dt);          // every loop, after the sticks and before the obstacle brake
// Level error (rad) this flight's hold had to lean against, averaged over its steady part. false: not enough of it.
bool poshold_level(float *roll, float *pitch);
// For the pilot network: speed and distance from the spot (forward, right), sees the floor, has a spot
void poshold_state(float vel[2], float err[2], bool *view, bool *set);
// Test part "go": the spot itself walks forward (m/s, below 0 = back), only while it has one. Where the spot is now: m forward of
// the take-off, by the floor sensor
void poshold_go(float speed);
float poshold_spot(void);
void poshold_blocked(void);             // the obstacle brake took over: forget the spot ahead
