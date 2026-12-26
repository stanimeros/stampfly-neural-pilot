// Tells "the surface below changed" (furniture's edge) from "the drone climbed or sank". The same as sim/firmware_surface.py,
// where the numbers are explained; sim/check_surface.py compares the two on the real flights. No Arduino here: it runs on the Mac too.
#pragma once
#include <math.h>
#include <string.h>

class Surface {
   public:
    float off    = 0.0f;   // m: height above the take-off floor = ToF + off
    bool caught  = false;  // this reading was an edge
    int follow   = 0;      // readings left on the accelerometer alone
    float height(void) const { return h; }

    // At take-off, and all the time on the ground. raw: the ToF now (m)
    void reset(float raw) {
        *this = Surface();
        h = last = raw;
    }

    // After a trick, when nobody watched the surface: a first reading, with height and climb speed as the trick has them.
    // Within TOO_FAR of what it expects it is the same surface
    void resume(float raw, float z, float climb) {
        const float keep = floor, bias = b, was = fabsf(raw + off - z) < TOO_FAR ? off : z - raw;
        reset(raw);
        floor = keep, b = bias, off = was > keep ? was : keep, h = raw + off, v = climb, air = SETTLE + 4;
    }

    // Every loop. acc: m/s^2 up, 0 hovering, unfiltered
    void push(float acc, float dt) {
        pos       = (pos + 1) % RING;
        ring[pos] = acc;
        const float a = ring[(pos - LATE + RING) % RING] - b;
        dh += dv * dt + 0.5f * a * dt * dt;
        dv += a * dt;
        T += dt;
    }

    // A new ToF reading, m. Under 2 cm (0 = nothing in range) or over 2.5 m (it flies up to 1.5) is none. false: not a reading to use
    bool read(float raw) {
        caught = false;
        if (raw <= 0.02f || raw > MOST) return false;
        const float moved = v * T + dh;  // since the last reading, by the accelerometer
        const float jump  = raw - last - moved;
        // Farther than the lowest floor so far can be: a false reading (one of 5.08 m over a bed, v11 flight 12). If it stays,
        // there is a lower floor (it took off from furniture): the height goes on from where it was, never jumps
        const bool deep = raw + floor - (h + moved) > TOO_FAR;
        if (deep && far < FAR_N) {
            far++;
            return false;
        }
        far = 0;
        if (deep) floor = h + moved - raw;
        const bool lost = T > GAP, near = raw < NEAR;
        air = near && follow == 0 ? 0 : air + 1;
        const bool ready = air > SETTLE && !near;
        const float v1   = v + dv;
        const float s3   = jump + past[0] + past[1] + pushed[0] * T + pushed[1] * 2 * T;
        const bool slid  = !deep && ready && follow == 0 && fabsf(jump) <= EDGE && fabsf(s3) > EDGE3 && (jump > 0) == (s3 > 0) && jump != 0 && air > SETTLE + 3;
        const bool sharp = deep || slid || (ready && follow == 0 && (fabsf(jump) > EDGE || lost)) || fabsf(jump) > TOO_FAR;
        const bool on    = follow > 0;
        // The edge began a reading or two before the catch (0.10 m, just not an edge, then 0.18: v11 flight 13): that part went
        // into height and speed as a climb, so it is taken back. However small: slices of 4 cm read as sinking stopped v11 flight 15
        const bool step = sharp && !slid && !deep && !lost && !on;
        const bool part = step && past[0] * jump > 0;
        const bool more = part && past[1] * jump > 0;
        const float back = slid ? pushed[0] + pushed[1] : (part ? pushed[0] : 0.0f) + (more ? pushed[1] : 0.0f);
        const float all  = jump + (part ? past[0] + pushed[0] * T : 0.0f) + (more ? past[1] + pushed[1] * 2 * T : 0.0f);
        off -= slid ? s3 : (sharp || on ? all : 0.0f);
        if (deep || off < floor) off = floor;  // nothing is lower than the floor
        follow = sharp ? FOLLOW : (on ? follow - 1 : follow);
        const float pred = h + moved, seen = raw + off;
        const bool edge  = sharp || on;
        const float e    = edge ? 0.0f : clip(seen - pred, 0.2f);
        h                = edge ? seen : pred + KH * e;
        const float fix  = air > 0 ? e : 0.0f;
        v                = v1 - back + KV * fix;
        b                = clip(b - KB * fix, BIAS_MAX);
        past[1] = past[0], pushed[1] = pushed[0];
        past[0] = edge ? 0.0f : jump, pushed[0] = KV * e;
        if (sharp) past[0] = past[1] = pushed[0] = pushed[1] = 0.0f;
        last = raw;
        dv = dh = T = 0.0f;
        caught      = sharp;
        return true;
    }

   private:
    static constexpr int RING = 40, LATE = 30;  // loops (~330 Hz): the ToF is 0.09 s late against the unfiltered accelerometer
    static constexpr int FOLLOW = 3, SETTLE = 12;
    static constexpr float EDGE = 0.10f, EDGE3 = 0.16f, NEAR = 0.15f, GAP = 0.45f, KH = 0.6f, KV = 5.0f, KB = 1.0f, BIAS_MAX = 1.5f, TOO_FAR = 0.25f, MOST = 2.5f;
    static constexpr int FAR_N = 3;
    static float clip(float x, float m) { return x > m ? m : (x < -m ? -m : x); }
    float floor = 0;  // the lowest `off` can be: 0 = the floor it took off from
    float h = 0, v = 0, b = 0, last = 0, dv = 0, dh = 0, T = 0;
    float past[2] = {0, 0}, pushed[2] = {0, 0}, ring[RING] = {0};
    int air = 0, pos = 0, far = 0;
};
