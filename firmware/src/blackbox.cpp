// Black box flight recorder.
//
// The 400 Hz loop records a 70-byte sample at 100 Hz into a small RAM ring, always (the loop really runs at ~320 Hz, so
// ~80 Hz: the CSV's t column has the real times). 25 Hz until fw 0.11.9, plus a 2 s fast burst at 200 Hz in RAM: now every
// sample is fast enough for motor lag and tilt dynamics, over the whole flight. Log lines go to a second ring. During a
// flight (from 5 s before takeoff to 2 s after it ends) a task packs the samples to about half (bb_codec.hpp) and writes them
// to the flash "spiffs" partition, which this firmware does not use otherwise, so a flight can be as long as the battery.
// Writing flash stops both CPU cores: a 256-byte page for ~1 ms, ~12 times a second at 100 Hz (loop_max_us shows it).
// Erasing takes ~45 ms per 4 KB, so that is done ahead, on the ground, over the oldest flights; takeoff waits for it.
// A flight that ends without a landing (battery out, reset) is closed at the next start: samples kept, log lines lost.
//
// Download over the WiFi CLI while parked (needs src/secrets.h, see wifi_cli.cpp), from the Mac:
//   python3 tools/pull_blackbox.py
//   bb            -> "flight <seq> <samples> <events bytes> <bytes>" per saved flight, then "end"
//   bb get 3      -> "BB <bytes>", then the raw record: header, samples, events (format below)
//   bb erase      -> every saved flight gone (~20 s), numbering from 1 again
//   mem, flow     -> RAM and flash / floor sensor, live
#include "blackbox.hpp"
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_partition.h>
#include "flight_control.hpp"
#include "rc.hpp"
#include "sensor.hpp"
#include "tof.hpp"
#include "baro.hpp"
#include "flow.hpp"
#include "poshold.hpp"
#include "nn_pilot.hpp"
#include "bb_codec.hpp"
#include "mission.hpp"
#include "wifi_cli.hpp"
#include <esp_rom_crc.h>

#define SAMPLE_DIVIDER 4      // 400 Hz / 4 = 100 Hz (really ~80: the loop runs at ~320 Hz)
#define SAMPLE_HZ      (400 / SAMPLE_DIVIDER)
#define PREROLL_S      4      // keep this much from before takeoff (covers the calibration, ~3.5 s)
#define TAIL_MS        2000   // and this much after the flight ends
#define EVENT_BYTES    6144
#define RING_S         6      // seconds in RAM at 100 Hz (really ~7.5 s): what came before takeoff, plus room while flash is busy
#define REGION         (512 * 1024)  // erased ahead for the next flight: ~4 min at 100 Hz
#define REGION_MIN     (192 * 1024)  // enough to take off with: ~1.5 min
#define DATA_AT        256    // the samples start here in a record; before it, the header
#define SECTOR         4096
#define BB_MAGIC       0x42424653u  // "SFBB"
#define BB_VERSION     11  // a new number when Sample or its rate changes: the drone then ignores its older flights (11: 100 Hz)

// Keep in sync with tools/pull_blackbox.py
struct __attribute__((packed)) Sample {
    uint32_t t_ms;
    uint8_t mode;
    uint8_t flags;                  // bit0: phone link ok, bit1: under-voltage, bit2: pilot network self-test ok, bit3: it flies, bit4: position hold steers
    int16_t roll, pitch, yaw;       // deg * 100
    int16_t p, q, r;                // body rates, deg/s * 10
    int16_t alt_mm, ref_mm;         // altitude estimate and target
    uint16_t vbat_mv;
    uint8_t m_fr, m_fl, m_rr, m_rl; // motor duty * 255
    int8_t sx, sy, sz;              // pilot sticks * 100
    int8_t sr;                      // turn button * 100
    int16_t ax, ay, az;             // accelerometer, g * 1000 (body frame, filtered)
    uint16_t baro;                  // pressure: (Pa - 80000) * 2, 0 = no barometer
    int16_t baro_c;                 // barometer temperature, deg C * 100
    uint16_t below_mm, front_mm;    // raw ToF readings, mm (0 = no reading)
    int8_t nn[4];                   // pilot network (shadow) outputs * 100: thrust, roll, pitch, yaw push
    uint16_t nn_us;                 // its forward pass time, microseconds
    uint16_t loop_max_us;           // slowest loop body since the previous sample (> 2500: a lost timer tick)
    int16_t vz_mm_s;                // climb speed the PID uses (Alt_velocity)
    int16_t flow_dx, flow_dy;       // floor sensor counts since the previous sample (sensor axes)
    int16_t flow_roll, flow_pitch;  // turn over the same time, rad * 10000
    int16_t flow_vx, flow_vy;       // its speed over the floor, mm/s: forward, right
    uint8_t flow_q;                 // texture it sees
    uint8_t flow_n;                 // readings in this sample; bit7: the last one was usable
};
static_assert(sizeof(Sample) == 70, "sample must stay 70 bytes");

struct __attribute__((packed)) Header {
    uint32_t magic;
    uint16_t version, sample_size, rate_hz, flags;  // flags bit0: start of flight was cut (ring too small), bit1: storage full,
                                                    // bit2: power lost (no log lines)
    uint32_t seq, n_samples, events_len, t0_ms;
    char fw[16];
    uint16_t fast_size, fast_rate;  // fast burst (until fw 0.11.9): sample size, Hz; now always 0
    uint32_t fast_n, fast_t0_ms;    // samples, millis() of the first one
    uint32_t fast_t1_ms;            // millis() of the last one (the loop is slower than nominal: use t0..t1)
    uint32_t data_len;              // bytes of packed samples (whole blocks); all ones while the flight is being recorded
};
static_assert(sizeof(Header) == 64, "header must stay 64 bytes");


static Sample *Ring       = nullptr;
static uint32_t Ring_cap  = 0;           // samples
static volatile uint32_t Head = 0;       // samples written since boot

static char Events[EVENT_BYTES];
static uint32_t Ev_head = 0;             // bytes written since boot
static portMUX_TYPE Ev_mux = portMUX_INITIALIZER_UNLOCKED;

static const esp_partition_t *Part = nullptr;
static uint32_t Next_off = 0, Next_seq = 1;  // where the next flight goes
static uint32_t Erased_to = 0;               // flash is blank from Next_off to here
static volatile bool Saving = false, Serving = false;
static uint32_t Page_max_us = 0;  // slowest 256-byte flash write of the last flight

static inline int16_t clamp16(float v) { return (int16_t)constrain(v, -32768.0f, 32767.0f); }
static inline uint8_t duty8(float d) { return (uint8_t)constrain(d * 255.0f, 0.0f, 255.0f); }
static inline int8_t stick8(float s) { return (int8_t)constrain(s * 100.0f, -100.0f, 100.0f); }

static bool flying(void) {
    uint8_t m = Mode;
    return m == FLIGHT_MODE || m == AUTO_LANDING_MODE || m == FLIP_MODE;
}

void blackbox_sample(void) {
    static uint8_t div = 0;
    if (++div < SAMPLE_DIVIDER) return;
    div = 0;
    if (!Ring) return;
    Sample &s = Ring[Head % Ring_cap];
    s.t_ms    = millis();
    s.mode    = Mode;
    s.flags   = (rc_isconnected() ? 1 : 0) | (Under_voltage_flag ? 2 : 0) | (Nn_ok ? 4 : 0) | (Nn_active ? 8 : 0) | (Holding ? 16 : 0);
    s.roll    = clamp16(Roll_angle * RAD_TO_DEG * 100.0f);
    s.pitch   = clamp16(Pitch_angle * RAD_TO_DEG * 100.0f);
    s.yaw     = clamp16(Yaw_angle * RAD_TO_DEG * 100.0f);
    s.p       = clamp16(Roll_rate * RAD_TO_DEG * 10.0f);
    s.q       = clamp16(Pitch_rate * RAD_TO_DEG * 10.0f);
    s.r       = clamp16(Yaw_rate * RAD_TO_DEG * 10.0f);
    s.alt_mm  = clamp16(Altitude2 * 1000.0f);
    s.ref_mm  = clamp16(Alt_ref * 1000.0f);
    s.vbat_mv = (uint16_t)constrain(Voltage * 1000.0f, 0.0f, 65535.0f);
    s.m_fr    = duty8(FrontRight_motor_duty);
    s.m_fl    = duty8(FrontLeft_motor_duty);
    s.m_rr    = duty8(RearRight_motor_duty);
    s.m_rl    = duty8(RearLeft_motor_duty);
    s.sx      = stick8(Stick_input[0]);
    s.sy      = stick8(Stick_input[1]);
    s.sz      = stick8(Stick_input[2]);
    s.sr       = stick8(Stick[RUDDER]);
    s.ax       = clamp16(Accel_x * 1000.0f);
    s.ay       = clamp16(Accel_y * 1000.0f);
    s.az       = clamp16(Accel_z * 1000.0f);
    s.baro     = Baro_pa > 0 ? (uint16_t)constrain((Baro_pa - 80000.0f) * 2.0f, 1.0f, 65535.0f) : 0;
    s.baro_c   = clamp16(Baro_c * 100.0f);
    s.below_mm = (uint16_t)constrain((int)RawRange, 0, 65535);
    s.front_mm = (uint16_t)constrain((int)RawRangeFront, 0, 65535);
    for (int k = 0; k < 4; k++) s.nn[k] = (int8_t)constrain(Nn_out[k] * 100.0f, -100.0f, 100.0f);
    s.nn_us       = Nn_us;
    s.loop_max_us = Loop_max_us;
    Loop_max_us   = 0;
    s.vz_mm_s  = clamp16(Alt_velocity * 1000.0f);
    const FlowSums fs = flow_take();
    s.flow_dx    = fs.dx;
    s.flow_dy    = fs.dy;
    s.flow_roll  = fs.roll;
    s.flow_pitch = fs.pitch;
    s.flow_vx    = clamp16(Flow_vx * 1000.0f);
    s.flow_vy    = clamp16(Flow_vy * 1000.0f);
    s.flow_q     = Flow_quality;
    s.flow_n     = (fs.readings & 0x7F) | (Flow_good ? 0x80 : 0);
    Head = Head + 1;
}

void blackbox_event(const char *line) {
    char buf[140];
    int n = snprintf(buf, sizeof(buf), "%lu %s\n", (unsigned long)millis(), line);
    if (n <= 0) return;
    if (n >= (int)sizeof(buf)) n = sizeof(buf) - 1;
    portENTER_CRITICAL(&Ev_mux);
    for (int i = 0; i < n; i++) Events[(Ev_head + i) % EVENT_BYTES] = buf[i];
    Ev_head += n;
    portEXIT_CRITICAL(&Ev_mux);
}

bool blackbox_busy(void) { return Saving || Serving || wifi_cli_busy() || (Part && Ring && Erased_to < Next_off + REGION_MIN); }

// ---------------------------------------------------------------------------
// Flash

static uint32_t round_up(uint32_t n) { return (n + SECTOR - 1) / SECTOR * SECTOR; }

static bool read_header(uint32_t off, Header &h) {
    if (esp_partition_read(Part, off, &h, sizeof(h)) != ESP_OK) return false;
    return h.magic == BB_MAGIC && h.version == BB_VERSION && h.sample_size == sizeof(Sample);
}

static uint32_t record_bytes(const Header &h) {
    return DATA_AT + h.data_len + h.events_len + h.fast_n * h.fast_size;
}

// Calls fn(offset, header) for every saved flight
template <typename F>
static void for_each_flight(F fn) {
    Header h;
    for (uint32_t off = 0; off + SECTOR <= Part->size;) {
        if (read_header(off, h) && h.data_len <= REGION && off + record_bytes(h) <= Part->size) {
            fn(off, h);
            off += round_up(record_bytes(h));
        } else {
            off += SECTOR;
        }
    }
}

static uint32_t crc_of(const uint8_t *p, size_t n) { return esp_rom_crc32_le(0, p, n); }

// Write one flash page at a time, with a breath in between: both cores stand still for each
static bool put(uint32_t &off, const uint8_t *p, uint32_t len) {
    while (len > 0) {
        const uint32_t n = min(len, 256 - off % 256), t = micros();
        if (esp_partition_write(Part, off, p, n) != ESP_OK) return false;
        Page_max_us = max(Page_max_us, (uint32_t)(micros() - t));
        off += n;
        p += n;
        len -= n;
        vTaskDelay(2 / portTICK_PERIOD_MS);
    }
    return true;
}

// The same from a ring that starts at `base` (size `cap`), from logical position `from`
static bool put_ring(uint32_t &off, const uint8_t *base, uint32_t cap, uint32_t from, uint32_t len) {
    while (len > 0) {
        const uint32_t i = from % cap, n = min(len, cap - i);
        if (!put(off, base + i, n)) return false;
        from += n;
        len -= n;
    }
    return true;
}

// On the ground, one sector per call: keep flash blank ahead for the next flight
static void erase_ahead(void) {
    if (!Part || Mode != PARKING_MODE || mission_takeoff_pending()) return;
    if (Next_off + REGION > Part->size) Next_off = Erased_to = 0;  // no room for a flight before the end: start over
    if (Erased_to >= Next_off + REGION) return;
    static uint32_t b[64];
    bool blank = true;
    for (uint32_t i = 0; i < SECTOR && blank; i += sizeof(b)) {
        if (esp_partition_read(Part, Erased_to + i, b, sizeof(b)) != ESP_OK) return;
        for (uint32_t w : b) blank = blank && w == UINT32_MAX;
    }
    if (blank || esp_partition_erase_range(Part, Erased_to, SECTOR) == ESP_OK) Erased_to += SECTOR;
}

// The flight being recorded
static BbPacker Pack;
static Header Rec;
static uint32_t Rec_off = 0, Rec_w = 0, Rec_tail = 0, Rec_ev = 0;  // record start, next write, next sample, first log line
static bool Rec_on = false;

static void rec_start(void) {
    const uint32_t pre = PREROLL_S * SAMPLE_HZ;
    Rec_tail           = Head > pre ? Head - pre : 0;
    Rec_ev             = Ev_head > EVENT_BYTES ? Ev_head - EVENT_BYTES : 0;
    Page_max_us        = 0;
    if (!Part || Head == 0) return;
    memset(&Rec, 0xFF, sizeof(Rec));  // what is not known yet stays blank, to be filled in at the end
    Rec.magic       = BB_MAGIC;
    Rec.version     = BB_VERSION;
    Rec.sample_size = sizeof(Sample);
    Rec.rate_hz     = SAMPLE_HZ;
    Rec.seq         = Next_seq;
    Rec.t0_ms       = Ring[Rec_tail % Ring_cap].t_ms;
    memset(Rec.fw, 0, sizeof(Rec.fw));
    strncpy(Rec.fw, FW_VERSION, sizeof(Rec.fw) - 1);
    Rec_off    = Next_off;
    uint32_t w = Rec_off;
    Rec_w      = Rec_off + DATA_AT;
    Pack.begin();
    Rec_on = put(w, (const uint8_t *)&Rec, sizeof(Rec));
    Rec.n_samples = Rec.data_len = 0;
    Rec.flags = 0;
    if (!Rec_on) link_log('E', "black box: flash write failed, this flight is not recorded");
}

static void rec_block(void) {
    if (Pack.n == 0) return;
    Pack.finish(crc_of);
    // Room for the log lines must be left
    const uint32_t tail = EVENT_BYTES;
    if (Rec_w + BB_BLOCK + tail > Erased_to) {
        if (!(Rec.flags & 2)) link_log('W', "black box: storage for this flight is full");
        Rec.flags |= 2;
    } else if (!put(Rec_w, Pack.buf, BB_BLOCK)) {
        link_log('E', "black box: flash write failed");
        Rec.flags |= 2;
    } else {
        Rec.n_samples += Pack.n;
        Rec.data_len += BB_BLOCK;
    }
    Pack.begin();
}

static void rec_pump(void) {
    if (!Rec_on || (Rec.flags & 2)) return;
    for (uint32_t end = Head; Rec_tail != end; Rec_tail++) {
        if (Head - Rec_tail >= Ring_cap) {  // flash was too slow: the oldest were overwritten
            Rec_tail = Head - Ring_cap / 2;
            Rec.flags |= 1;
        }
        const Sample s = Ring[Rec_tail % Ring_cap];
        if (Pack.add((const uint8_t *)&s, sizeof(s))) continue;
        rec_block();
        if (Rec.flags & 2) return;
        Pack.add((const uint8_t *)&s, sizeof(s));
    }
}

static void rec_finish(void) {
    if (!Rec_on) return;
    Rec_on = false;
    rec_block();
    portENTER_CRITICAL(&Ev_mux);
    const uint32_t ev_end = Ev_head;
    portEXIT_CRITICAL(&Ev_mux);
    // Keep only the flight's own lines, and only what the ring still holds
    if (ev_end - Rec_ev > EVENT_BYTES) Rec_ev = ev_end - EVENT_BYTES;
    Rec.events_len  = ev_end - Rec_ev;
    Rec.fast_size = Rec.fast_rate = 0;
    Rec.fast_n = Rec.fast_t0_ms = Rec.fast_t1_ms = 0;
    uint32_t head   = Rec_off;
    const bool ok   = put_ring(Rec_w, (const uint8_t *)Events, EVENT_BYTES, Rec_ev, Rec.events_len) &&
                    put(head, (const uint8_t *)&Rec, sizeof(Rec));  // the blanks filled in: now it counts
    Next_off = round_up(Rec_w);
    Next_seq++;
    if (!ok) {
        link_log('E', "black box: flash write failed");
        return;
    }
    link_log('I', "black box: flight %lu saved (%.0f s, %lu KB, slowest page %lu us%s%s)", (unsigned long)Rec.seq,
             Rec.n_samples / (float)SAMPLE_HZ, (unsigned long)(record_bytes(Rec) / 1024), (unsigned long)Page_max_us,
             "", Rec.flags & 3 ? ", INCOMPLETE" : "");
}

// At start: a flight that never ended (battery out, reset) gets its sample count from the blocks that made it
static void rec_recover(void) {
    Header h;
    for (uint32_t off = 0; off + SECTOR <= Part->size; off += SECTOR) {
        if (!read_header(off, h) || h.data_len != UINT32_MAX) continue;
        h.n_samples = h.data_len = h.events_len = 0;
        for (uint32_t b = off + DATA_AT; b + BB_BLOCK <= Part->size && h.data_len < REGION; b += BB_BLOCK) {
            uint16_t bh[4];
            uint32_t crc;
            if (esp_partition_read(Part, b, Pack.buf, BB_BLOCK) != ESP_OK) break;
            memcpy(bh, Pack.buf, 8);
            memcpy(&crc, Pack.buf + 8, 4);
            if (bh[0] != BB_BLOCK_MAGIC || bh[2] < BB_BLOCK_HEAD || bh[2] > BB_BLOCK ||
                crc != crc_of(Pack.buf + BB_BLOCK_HEAD, bh[2] - BB_BLOCK_HEAD)) break;
            h.n_samples += bh[1];
            h.data_len += BB_BLOCK;
        }
        h.flags     = 4;
        h.fast_size = h.fast_rate = 0;
        h.fast_n = h.fast_t0_ms = h.fast_t1_ms = 0;
        esp_partition_write(Part, off, &h, sizeof(h));
        link_log('W', "black box: flight %lu had no end (power lost?), %.0f s recovered", (unsigned long)h.seq,
                 h.n_samples / (float)SAMPLE_HZ);
    }
}

// ---------------------------------------------------------------------------
// WiFi CLI commands (wifi_cli.cpp checks that the drone is parked)

static void cmd_mem(Print &out) {
    uint32_t used = 0, n = 0;
    if (Part) for_each_flight([&](uint32_t, const Header &h) { used += round_up(record_bytes(h)), n++; });
    out.printf("{\"ram_total\":%u,\"ram_free\":%u,\"ram_lowest\":%u,\"ram_largest_block\":%u,\"recorder_bytes\":%u,\"recorder_s\":%u,"
               "\"storage_total\":%u,\"storage_used\":%u,\"flights\":%u,\"page_write_max_us\":%u}\nend\n",
               (unsigned)ESP.getHeapSize(), (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMinFreeHeap(),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT), (unsigned)(Ring_cap * sizeof(Sample)),
               (unsigned)(Ring_cap / SAMPLE_HZ), Part ? (unsigned)Part->size : 0, (unsigned)used, (unsigned)n, (unsigned)Page_max_us);
}

// Floor sensor, live: for checking it by hand with the propellers off
static void cmd_flow(Print &out, bool reset) {
    if (reset) flow_reset();
    out.printf("{\"ok\":%d,\"good\":%d,\"q\":%d,\"vx\":%.3f,\"vy\":%.3f,\"x\":%.3f,\"y\":%.3f,\"below\":%d,\"front\":%d,\"loop_us\":%d}\nend\n",
               (int)Flow_ok, (int)Flow_good, (int)Flow_quality, (float)Flow_vx, (float)Flow_vy, (float)Flow_x, (float)Flow_y,
               (int)RawRange, (int)Front_mm, (int)Loop_max_us);
}

// Slowest time of each loop part since the last `prof`, then reset (see Prof_us in sensor.hpp)
static void cmd_prof(Print &out) {
    out.print("{");
    for (int i = 0; i < PROF_N; i++) {
        out.printf("%s\"%s\":%u", i ? "," : "", PROF_NAMES[i], (unsigned)Prof_us[i]);
        Prof_us[i] = 0;
    }
    out.printf(",\"tof_bottom_n\":%u,\"tof_front_n\":%u,\"tof_i2c_fails\":%u,\"tof_rearms\":%u,\"tof_isr_n\":%u,\"tof_slow_n\":%u,\"tof_zero_n\":%u,\"i2c_stack_free\":%u}\n",
               (unsigned)Tof_bottom_seq, (unsigned)Tof_front_seq, (unsigned)Vl53lx_i2c_fails, (unsigned)Tof_rearms,
               (unsigned)Tof_isr_n, (unsigned)Tof_slow_n, (unsigned)Tof_zero_n,
               Tof_task ? (unsigned)uxTaskGetStackHighWaterMark(Tof_task) : 0u);
    out.print("status");
    for (int i = 0; i < 18; i++) out.printf(" %u", (unsigned)Tof_status_n[i]);
    out.print("\nend\n");
}

static void cmd_list(Print &out) {
    for_each_flight([&](uint32_t, const Header &h) {
        out.printf("flight %lu %lu %lu %lu\n", (unsigned long)h.seq, (unsigned long)h.n_samples,
                   (unsigned long)h.events_len, (unsigned long)record_bytes(h));
    });
    out.print("end\n");
}

static void cmd_get(Print &out, uint32_t seq) {
    uint32_t found = UINT32_MAX;
    Header hit;
    for_each_flight([&](uint32_t off, const Header &h) {
        if (h.seq == seq) found = off, hit = h;
    });
    if (found == UINT32_MAX) {
        out.print("error: no such flight\n");
        return;
    }
    const uint32_t total = record_bytes(hit);
    out.printf("BB %lu\n", (unsigned long)total);
    static uint8_t buf[2048];
    Serving = true;  // takeoff is refused meanwhile
    for (uint32_t done = 0; done < total && Mode == PARKING_MODE;) {
        uint32_t n = min((uint32_t)sizeof(buf), total - done);
        if (esp_partition_read(Part, found + done, buf, n) != ESP_OK) break;
        if (out.write(buf, n) != n) break;
        done += n;
    }
    Serving = false;
}

// Every saved flight gone, numbering from 1 again. Erasing stops both cores ~45 ms per 4 KB: parked only (wifi_cli.cpp)
static void cmd_erase(Print &out) {
    Serving = true;  // takeoff is refused meanwhile
    for (uint32_t off = 0; off < Part->size; off += SECTOR) {
        esp_partition_erase_range(Part, off, SECTOR);
        vTaskDelay(2 / portTICK_PERIOD_MS);  // let BLE and WiFi breathe
    }
    Next_off  = 0;
    Next_seq  = 1;
    Erased_to = Part->size < REGION ? Part->size : REGION;  // all blank now
    Serving   = false;
    link_log('I', "black box: all flights erased");
    out.print("erased\nend\n");
}

bool blackbox_command(const char *line, Print &out) {
    if (Saving) {
        out.print("error: saving a flight, try again in a second\n");
        return true;
    }
    if (!Part && !strncmp(line, "bb", 2)) {
        out.print("error: no black box partition\n");
        return true;
    }
    unsigned long seq;
    if (!strcmp(line, "bb")) cmd_list(out);
    else if (sscanf(line, "bb get %lu", &seq) == 1) cmd_get(out, seq);
    else if (!strcmp(line, "bb erase")) cmd_erase(out);
    else if (!strcmp(line, "mem")) cmd_mem(out);
    else if (!strcmp(line, "flow")) cmd_flow(out, false);
    else if (!strcmp(line, "prof")) cmd_prof(out);
    else if (!strncmp(line, "tofmode ", 8)) {
        Tof_mode = constrain(atoi(line + 8), 0, 5);
        for (int i = 0; i < 18; i++) Tof_status_n[i] = 0;
        out.printf("ToF mode %d\nend\n", (int)Tof_mode);
    }
    else if (!strcmp(line, "flow reset")) cmd_flow(out, true);
    else return false;
    return true;
}

// ---------------------------------------------------------------------------

static void task_blackbox(void *) {
    enum { IDLE, FLYING, TAIL } state = IDLE;
    uint32_t tail_until = 0;
    for (;;) {
        bool f = flying();
        if (state == IDLE && f) {
            state      = FLYING;
            rec_start();
        } else if (state == FLYING && !f) {
            tail_until = millis() + TAIL_MS;
            state      = TAIL;
        } else if (state == TAIL && f) {
            state = FLYING;  // took off again within the tail: same flight
        } else if (state == TAIL && (int32_t)(millis() - tail_until) >= 0 && Mode == PARKING_MODE) {
            Saving = true;
            rec_pump();
            rec_finish();
            Saving = false;
            state  = IDLE;
        }
        if (state != IDLE) rec_pump();
        if (state == IDLE) {
            wifi_cli_poll();  // only on the ground: WiFi traffic must not starve the BLE link
            erase_ahead();
        }
        vTaskDelay(20 / portTICK_PERIOD_MS);
    }
}
void blackbox_init(void) {
    Part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_DATA_SPIFFS, NULL);
    if (!Part) link_log('W', "black box: no spiffs partition, flights are not saved");

    Ring_cap     = RING_S * SAMPLE_HZ;
    Ring         = (Sample *)heap_caps_malloc(Ring_cap * sizeof(Sample), MALLOC_CAP_8BIT);
    size_t avail = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    if (!Ring) {
        link_log('E', "black box: not enough RAM (%u bytes free), recorder off", (unsigned)avail);
        return;
    }

    uint32_t newest = 0, n = 0;
    if (Part) {
        rec_recover();
        for_each_flight([&](uint32_t off, const Header &h) {
            n++;
            if (h.seq >= newest) {
                newest   = h.seq;
                Next_off = off + round_up(record_bytes(h));
            }
        });
    }
    Next_seq  = newest + 1;
    Erased_to = Next_off;
    link_log('I', "black box: recording to flash at %d Hz, %lu flights stored, barometer %s", SAMPLE_HZ, (unsigned long)n,
             baro_ok() ? "ok" : "missing");
    xTaskCreatePinnedToCore(task_blackbox, "TaskBlackbox", 1024 * 6, NULL, 1, NULL, 0);
}
