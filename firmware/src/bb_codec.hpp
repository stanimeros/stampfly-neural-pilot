// Black box packing: blocks of 1024 bytes, each readable on its own (a damaged one loses ~1 s, not the flight).
// A block: magic u16, samples u16, bytes used u16, 0 u16, crc32 u32 of the used bytes, then the first sample as it is, then
// for each next one only what changed: a bit per field, then the differences in 4-bit groups (3 bits of the number, 1 "more
// follows"), lowest first, sign folded in (0, -1, 1, -2, ... -> 0, 1, 2, 3, ...). Keep in sync with tools/pull_blackbox.py.
// No Arduino in here, so that it can be tested on the Mac.
#pragma once
#include <stdint.h>
#include <string.h>

#define BB_BLOCK       1024
#define BB_BLOCK_HEAD  12
#define BB_BLOCK_MAGIC 0xB10C

// Bytes of each field of Sample (blackbox.cpp), in order
static const uint8_t BB_FIELDS[] = {4, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2,
                                    1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1};
#define BB_N_FIELDS  sizeof(BB_FIELDS)
#define BB_MASK      ((BB_N_FIELDS + 7) / 8)
#define BB_T_STEP    12  // ms between samples (100 Hz nominal, ~80 real): the time counts as changed only when it differs

static inline uint32_t bb_field(const uint8_t *p, uint8_t n) {
    return n == 1 ? p[0] : n == 2 ? (uint32_t)(p[0] | p[1] << 8)
                                  : (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

struct BbPacker {
    uint8_t buf[BB_BLOCK];
    uint8_t prev[128];
    uint16_t used, n;

    void begin(void) {
        memset(buf, 0xFF, sizeof(buf));
        used = BB_BLOCK_HEAD;
        n    = 0;
    }

    // false: no room left, close this block and add the sample to the next one
    bool add(const uint8_t *s, size_t size) {
        if (n == 0) {
            memcpy(buf + used, s, size);
            used += size;
        } else {
            uint8_t out[BB_MASK + 160] = {0};
            size_t nib = 2 * BB_MASK;
            const uint8_t *a = prev, *b = s;
            for (size_t k = 0; k < BB_N_FIELDS; k++) {
                const uint8_t w = BB_FIELDS[k];
                uint32_t d      = bb_field(b, w) - bb_field(a, w) - (k == 0 ? BB_T_STEP : 0);
                const int32_t v = w == 1 ? (int8_t)d : w == 2 ? (int16_t)d : (int32_t)d;  // wraps like the field does
                a += w;
                b += w;
                if (v == 0) continue;
                out[k / 8] |= 1 << (k % 8);
                uint32_t u = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
                do {
                    const uint8_t g = (u & 7) | (u > 7 ? 8 : 0);
                    out[nib / 2] |= nib & 1 ? g << 4 : g;
                    nib++;
                    u >>= 3;
                } while (u);
            }
            const size_t len = (nib + 1) / 2;
            if (used + len > BB_BLOCK) return false;
            memcpy(buf + used, out, len);
            used += len;
        }
        memcpy(prev, s, size);
        n++;
        return true;
    }

    void finish(uint32_t (*crc)(const uint8_t *, size_t)) {
        const uint16_t h[4] = {BB_BLOCK_MAGIC, n, used, 0};
        const uint32_t c    = crc(buf + BB_BLOCK_HEAD, used - BB_BLOCK_HEAD);
        memcpy(buf, h, 8);
        memcpy(buf + 8, &c, 4);
    }
};
