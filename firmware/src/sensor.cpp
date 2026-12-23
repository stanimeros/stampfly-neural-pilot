/*
 * MIT License
 *
 * Copyright (c) 2024 Kouhei Ito
 * Copyright (c) 2024 M5Stack
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "flow.hpp"
#include "sensor.hpp"
#include "baro.hpp"
#include "imu.hpp"
#include "tof.hpp"
#include "flight_control.hpp"
#include "rc.hpp"

Madgwick Drone_ahrs;
Alt_kalman EstimatedAltitude;

static void i2c_start_task(void);
INA3221 ina3221(INA3221_ADDR40_GND);  // Set I2C address to 0x40 (A0 pin -> GND)
Filter acc_filter;
Filter az_filter;
Filter voltage_filter;
Filter raw_ax_filter;
Filter raw_ay_filter;
Filter raw_az_filter;
Filter raw_az_d_filter;
Filter raw_gx_filter;
Filter raw_gy_filter;
Filter raw_gz_filter;
Filter alt_filter;

// Sensor data
volatile float Roll_angle = 0.0f, Pitch_angle = 0.0f, Yaw_angle = 0.0f;
volatile float Roll_rate, Pitch_rate, Yaw_rate;
volatile float Roll_rate_offset = 0.0f, Pitch_rate_offset = 0.0f, Yaw_rate_offset = 0.0f;
volatile float Accel_z_d;
volatile float Accel_z_offset = 0.0f;
volatile float Accel_x_raw, Accel_y_raw, Accel_z_raw;
volatile float Accel_x, Accel_y, Accel_z;
volatile float Roll_rate_raw, Pitch_rate_raw, Yaw_rate_raw;
volatile float Mx, My, Mz, Mx0, My0, Mz0, Mx_ave, My_ave, Mz_ave;
volatile uint16_t Prof_us[PROF_N] = {0};
const char *const PROF_NAMES[PROF_N] = {"imu",    "ahrs_flow", "tof_bottom", "tof_front", "height",
                                        "power",  "baro",      "sensor_all", "mission_bb", "control"};
volatile int16_t RawRange      = 0;
volatile int16_t Range         = 0;
volatile int16_t RawRangeFront = 0;
volatile int16_t RangeFront    = 0;
volatile int16_t Front_mm      = 9999;
volatile uint32_t Front_ms     = 0;
volatile float Trim_roll = 0.0f, Trim_pitch = 0.0f;  // level trim in rad, set by mission.cpp calibration  // front distance for obstacle stop, 9999 = nothing seen
volatile float Altitude        = 0.0f;
volatile float Altitude2       = 0.0f;
volatile uint32_t Tof_last_ms   = 0;  // millis() of the last bottom ToF reading (failsafes: mission.cpp)
volatile float Clearance       = 0.0f;  // real distance to whatever is below (m), furniture included

// Height comes from the bottom ToF; the barometer confirms falls. The ToF measures the distance to
// whatever is below, so flying onto a bed it reads 0.6 m "lower" and the drone climbed to make up for it.
// The barometer cannot be the height itself (it sits in the prop wash: 0.2-0.9 m off, changing with
// thrust, v3 flight 3), but over half a second while flying its changes are good (v3 flight 2: flat
// while the ToF dropped 0.6 m onto the bed). So: if the ToF moved a lot in CHECK_WINDOW and the barometer
// did not confirm it, the surface changed, not the drone: that part goes into Surface_offset_mm and the
// height stays continuous (height above the takeoff floor). Clearance stays the raw ToF.
#define BARO_M_PER_PA    0.085f  // 1 Pa = 8.5 cm near sea level
#define CHECK_WINDOW     15      // ToF samples, ~0.5 s at 30 Hz
#define CHECK_MIN_MM     250     // ToF must move at least this much in the window
#define CHECK_UNCONF_MM  200     // and the barometer must disagree by this much
                                // Replaying v3 flights 1-3 (3 bed crossings): 350/300 caught 3, no false;
                                // 250/200 caught 3, 3 false (fast overshoots the barometer lags); 200/150: 13 false
#define CHECK_SETTLE     105     // samples (~3.5 s) after the motors start: takeoff prop wash settled
#define CHECK_MIN_RANGE  150     // below this: ground effect, landing, touchdown
#define CHECK_FOLLOW     15      // after a catch, follow the rest of the edge for up to ~0.5 s (v3 flight 4:
                                 // catching only part of each step left ~0.2 m per crossing, adding up to 0.5 m)
// The barometer alone took real smooth sinks and climbs for steps (v10 flight 4 at 31.5 s: falling at 0.9 m/s, height
// +0.26 m; flight 5 at 40.8 s: landing, +0.94 m, fell, 2 g cut; at 35.5 s: a climb, -0.35 m). So the accelerometer
// must disagree too: the height it predicts over the window (speed at the start + the push since) is what the drone
// really moved; a floor step moves the ToF without any push. Replayed on 25 flights: no catch while landing, the bed
// crossings (v6 8, v7 1, v8 2) still caught.
static float Imu_dv = 0.0f, Imu_dh = 0.0f, Imu_dt = 0.0f;  // since the last ToF sample: speed and height from the push
// Furniture edges need a faster catch: low over a couch the ToF went 0.31 -> 0.69 m in one sample (v10 flights 6, 7),
// the height estimate jumped 0.4 m up in 50 ms, long before the window above could see it, the PID cut the thrust
// and the drone hit the couch (2 g cut). So each reading is also checked against the one before (across a few
// 0 readings, which come right at an edge): a jump the accelerometer does not explain is the surface.
// Unexplained jumps between readings: up to 116 mm in normal flights (v10 1-5), dozens over 150 over furniture.
#define EDGE_MM          150     // unexplained jump between two readings
#define EDGE_GAP         4       // 0 readings bridged (~130 ms; normal flights had up to 3 in a row)
static int16_t Surface_offset_mm = 0;
static float Baro_smooth_mm      = 0.0f;  // barometer height, smoothed (only changes are used)
volatile float Alt_velocity    = 0.0f;
volatile float Az              = 0.0;
volatile float Az_bias         = 0.0;
int16_t deltaX, deltaY;

volatile uint16_t Offset_counter = 0;

volatile float Voltage;
volatile float Current_a[3] = {0, 0, 0};  // power monitor channels 1-3, A (only during the bench motor test)
float Acc_norm = 0.0f;
float Over_g = 0.0f, Over_rate = 0.0f;
uint8_t OverG_flag                  = 0;
uint8_t Range0flag                  = 0;
volatile uint8_t Under_voltage_flag = 0;

uint8_t scan_i2c() {
    USBSerial.println("I2C scanner. Scanning ...");
    delay(50);
    byte count = 0;
    for (uint8_t i = 1; i < 127; i++) {
        Wire1.beginTransmission(i);        // Begin I2C transmission Address (i)
        if (Wire1.endTransmission() == 0)  // Receive 0 = success (ACK response)
        {
            USBSerial.print("Found address: ");
            USBSerial.print(i, DEC);
            USBSerial.print(" (0x");
            USBSerial.print(i, HEX);
            USBSerial.println(")");
            count++;
        }
    }
    USBSerial.print("Found ");
    USBSerial.print(count, DEC);  // numbers of devices
    USBSerial.println(" device(s).");
    return count;
}

void sensor_reset_offset(void) {
    Roll_rate_offset  = 0.0f;
    Pitch_rate_offset = 0.0f;
    Yaw_rate_offset   = 0.0f;
    Accel_z_offset    = 0.0f;
    Offset_counter    = 0;
}

void sensor_calc_offset_avarage(void) {
    Roll_rate_offset  = (Offset_counter * Roll_rate_offset + Roll_rate_raw) / (Offset_counter + 1);
    Pitch_rate_offset = (Offset_counter * Pitch_rate_offset + Pitch_rate_raw) / (Offset_counter + 1);
    Yaw_rate_offset   = (Offset_counter * Yaw_rate_offset + Yaw_rate_raw) / (Offset_counter + 1);
    Accel_z_offset    = (Offset_counter * Accel_z_offset + Accel_z_raw) / (Offset_counter + 1);

    Offset_counter++;
}

void test_voltage(void) {
    for (uint16_t i = 0; i < 1000; i++) {
        USBSerial.printf("Voltage[%03d]:%f\n\r", i, ina3221.getVoltage(INA3221_CH2));
    }
}

void ahrs_reset(void) {
    Drone_ahrs.reset();
}

void ahrs_set_gain(float beta) {
    Drone_ahrs.set_gain(beta);
}

void sensor_init() {

    Wire1.begin(SDA_PIN, SCL_PIN, 400000UL);
    if (scan_i2c() == 0) {
        USBSerial.printf("No I2C device!\r\n");
        USBSerial.printf("Can not boot AtomFly2.\r\n");
        while (1);
    }

    tof_init();
    imu_init();
    flow_init();
    Drone_ahrs.begin(400.0);
    ina3221.begin(&Wire1);
    ina3221.reset();
    baro_init();
    voltage_filter.set_parameter(0.005, 0.0025);

    uint16_t cnt = 0;
    while (cnt < 10) {
        if (ToF_bottom_data_ready_flag) {
            ToF_bottom_data_ready_flag = 0;
            cnt++;
            USBSerial.printf("%d %d\n\r", cnt, tof_bottom_get_range());
        }
    }
    i2c_start_task();  // from here on every I2C read (ToF, battery, barometer) is done by that task
    delay(10);

    // Acceleration filter
    acc_filter.set_parameter(0.005, 0.0025);

    raw_ax_filter.set_parameter(0.003, 0.0025);
    raw_ay_filter.set_parameter(0.003, 0.0025);
    raw_az_filter.set_parameter(0.003, 0.0025);

    raw_gx_filter.set_parameter(0.003, 0.0025);
    raw_gy_filter.set_parameter(0.003, 0.0025);
    raw_gz_filter.set_parameter(0.003, 0.0025);

    raw_az_d_filter.set_parameter(0.1, 0.0025);  // alt158
    az_filter.set_parameter(0.1, 0.0025);        // alt158
    alt_filter.set_parameter(0.005, 0.0025);
}

// ---------------------------------------------------------------------------
// The I2C task (core 1, under the loop: it runs between loop passes): all I2C reads, so the loop never waits for them. A ToF reading takes ~5 ms, and
// a loop read of the battery or barometer waited up to 3 ms for it. Every 5 ms at least:
//   bottom ToF  when ready, at most every TOF_MIN_MS (the falling edge wakes the task, the level catches missed ones)
//   front ToF   with every bottom reading while parked (stock), every 3rd in flight (~10 Hz, obstacle stop)
//   battery     every 10 ms (and the three currents during the bench motor test)
//   barometer   every 40 ms (25 Hz, as before)
// Bench test of how the ToFs are read (WiFi CLI `tofmode N`), 2026-12-23: held at 0.6 m the loop read 100% valid,
// the task ~60% (most "wrap target fail"). 0 task, sensor says ready (from 30 ms)  1 in the loop, as before 0.11.10
// 2 task, on the interrupt  3 task, interrupt and 45 ms since the last  4 = 0 without the front ToF  5 = 1 without it
volatile uint8_t Tof_mode = 0;
#define TOF_IN_LOOP (Tof_mode == 1 || Tof_mode == 5)

// One bottom reading, and the front one with it when due
static void tof_read_both(void) {
    static uint8_t front_cnt = 0;
    ToF_bottom_data_ready_flag = 0;
    uint32_t t                 = micros();
    const int16_t b            = tof_bottom_get_range();
    prof_mark(PROF_TOF_BOTTOM, t);
    if (micros() - t > 3000) Tof_slow_n++;
    if (b <= 0) Tof_zero_n++;
    Tof_bottom_mm = b;
    Tof_bottom_us = t;
    Tof_bottom_seq++;
    if (Tof_mode != 4 && Tof_mode != 5 && (Mode == PARKING_MODE || ++front_cnt >= 3)) {
        front_cnt       = 0;
        t               = micros();
        const int16_t f = tof_front_get_range();
        prof_mark(PROF_TOF_FRONT, t);
        Tof_front_mm = f;
        Tof_front_seq++;
    }
}

#define TOF_MIN_MS 30  // a reading takes ~33 ms: no asking before this
static void i2c_task(void *) {
    uint32_t last_tof = millis(), last_v = 0, last_baro = 0;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(5));
        const uint32_t now = millis();
        // Ready: asked of the sensor itself (one register), from TOF_MIN_MS after the last read. Going by the
        // interrupt line instead, about half the readings came back empty (bench A/B with `tofloop`, 2026-12-23).
        uint8_t ready = 0;
        if (Tof_mode == 0 || Tof_mode == 4) {
            if (now - last_tof >= TOF_MIN_MS) VL53LX_GetMeasurementDataReady(ToF_bottom, &ready);
        } else if (Tof_mode == 2) {
            ready = ToF_bottom_data_ready_flag;
        } else if (Tof_mode == 3) {
            ready = ToF_bottom_data_ready_flag && now - last_tof >= 45;
        }
        if (TOF_IN_LOOP) {
            last_tof = now;
        } else if (ready) {
            last_tof = now;
            tof_read_both();
        } else if (now - last_tof > 150) {
            // Nothing for 150 ms: start both again. The loop's TOF_STALE_MS landing still
            // covers a sensor that stays silent.
            VL53LX_ClearInterruptAndStartMeasurement(ToF_bottom);
            VL53LX_ClearInterruptAndStartMeasurement(ToF_front);
            last_tof = now;
            Tof_rearms++;
        }
        if (now - last_v >= 10) {
            last_v           = now;
            const uint32_t t = micros();
            Voltage          = ina3221.getVoltage(INA3221_CH2);
            if (Motor_test >= 0) {  // bench motor test only: three more reads
                Current_a[0] = ina3221.getCurrent(INA3221_CH1);
                Current_a[1] = ina3221.getCurrent(INA3221_CH2);
                Current_a[2] = ina3221.getCurrent(INA3221_CH3);
            }
            prof_mark(PROF_POWER, t);
        }
        if (now - last_baro >= 40) {
            last_baro        = now;
            const uint32_t t = micros();
            baro_read();
            prof_mark(PROF_BARO, t);
        }
    }
}

static void i2c_start_task(void) {
    xTaskCreatePinnedToCore(i2c_task, "TaskI2c", 1024 * 16, NULL, 1, &Tof_task, 1);  // core 1, under the loop
}

float sensor_read(void) {
    float acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z;
    float ax, ay, az, gx, gy, gz, acc_norm, rate_norm;
    float filterd_v;
    static float dp, dq, dr;
    static uint16_t dcnt = 0u;
    int16_t deff;
    static int16_t old_range[4]    = {0};
    static float alt_time          = 0.0f;
    static float sensor_time       = 0.0f;
    static float old_alt_time      = 0.0f;
    static uint8_t first_flag      = 0;
    static uint8_t preMode         = 0;
    static uint8_t outlier_counter = 0;
    const uint8_t interval         = 400 / 30 + 1;
    float old_sensor_time          = 0.0;
    uint32_t st;
    float sens_interval;
    float h;
    static float opt_interval = 0.0;

    st              = micros();
    old_sensor_time = sensor_time;
    sensor_time     = (float)st * 1.0e-6;
    sens_interval   = sensor_time - old_sensor_time;
    opt_interval    = opt_interval + sens_interval;

    // 以下では航空工学の座標軸の取り方に従って
    // X軸：前後（前が正）左肩上がりが回転の正
    // Y軸：右左（右が正）頭上げが回転の正
    // Z軸：下上（下が正）右回りが回転の正
    // となる様に軸の変換を施しています
    // BMI270の座標軸の撮り方は
    // X軸：右左（右が正）頭上げが回転の正
    // Y軸：前後（前が正）左肩上がりが回転の正
    // Z軸：上下（上が正）左回りが回転の正

    // Get IMU raw data
    uint32_t pt = micros();
    imu_update();  // IMUの値を読む前に必ず実行
    acc_x  = imu_get_acc_x();
    acc_y  = imu_get_acc_y();
    acc_z  = imu_get_acc_z();
    gyro_x = imu_get_gyro_x();
    gyro_y = imu_get_gyro_y();
    gyro_z = imu_get_gyro_z();
    prof_mark(PROF_IMU, pt);
    pt = micros();


    // Axis Transform
    Accel_x_raw    = acc_y;
    Accel_y_raw    = acc_x;
    Accel_z_raw    = -acc_z;
    Roll_rate_raw  = gyro_y;
    Pitch_rate_raw = gyro_x;
    Yaw_rate_raw   = -gyro_z;

    if ((Mode == PARKING_MODE) && (Mode != preMode))  // モードが遷移した時Static変数を初期化する。外れ値除去のバグ対策
    {
        first_flag   = 0;
        old_range[0] = 0;
        old_range[1] = 0;
        old_range[2] = 0;
        old_range[3] = 0;

        raw_ax_filter.reset();
        raw_ay_filter.reset();
        raw_az_filter.reset();
        raw_az_d_filter.reset();

        raw_gx_filter.reset();
        raw_gy_filter.reset();
        raw_gz_filter.reset();

        az_filter.reset();
        alt_filter.reset();

        acc_filter.reset();
    }

    if (Mode > AVERAGE_MODE) {
        Accel_x   = raw_ax_filter.update(Accel_x_raw, Interval_time);
        Accel_y   = raw_ay_filter.update(Accel_y_raw, Interval_time);
        Accel_z   = raw_az_filter.update(Accel_z_raw, Interval_time);
        Accel_z_d = raw_az_d_filter.update(Accel_z_raw - Accel_z_offset, Interval_time);

        Roll_rate  = raw_gx_filter.update(Roll_rate_raw - Roll_rate_offset, Interval_time);
        Pitch_rate = raw_gy_filter.update(Pitch_rate_raw - Pitch_rate_offset, Interval_time);
        Yaw_rate   = raw_gz_filter.update(Yaw_rate_raw - Yaw_rate_offset, Interval_time);

        // The filter integrates the gyro with a fixed step (begin(400) = 2.5 ms), but the loop really runs at
        // ~330-340 Hz: every turn read 16% short (black box: heading change = 0.81-0.86 x the gyro's turn,
        // all v3/v4 flights). Give it the real step each time.
        Drone_ahrs.begin(1.0f / constrain(Interval_time, 0.001f, 0.01f));
        Drone_ahrs.updateIMU((Pitch_rate) * (float)RAD_TO_DEG, (Roll_rate) * (float)RAD_TO_DEG,
                             -(Yaw_rate) * (float)RAD_TO_DEG, Accel_y, Accel_x, -Accel_z);
        Roll_angle  = Drone_ahrs.getPitch() * (float)DEG_TO_RAD - Trim_roll;
        Pitch_angle = Drone_ahrs.getRoll() * (float)DEG_TO_RAD - Trim_pitch;
        Yaw_angle   = -Drone_ahrs.getYaw() * (float)DEG_TO_RAD;


        flow_update(Roll_rate, Pitch_rate, sens_interval);
        prof_mark(PROF_AHRS_FLOW, pt);
        pt = micros();

        // Get Altitude (30Hz)
        Az = az_filter.update(-Accel_z_d, sens_interval);
        {
            const float a = Az * 9.81f;  // m/s^2 up (Az: g, 0 hovering)
            Imu_dh += Imu_dv * sens_interval + 0.5f * a * sens_interval * sens_interval;
            Imu_dv += a * sens_interval;
            Imu_dt += sens_interval;
        }

        static uint32_t bottom_seen = 0, front_seen = 0;
        if (TOF_IN_LOOP && dcnt > interval && ToF_bottom_data_ready_flag) tof_read_both();  // the old way (A/B)
        if (dcnt > interval) {
            if (Tof_bottom_seq != bottom_seen) {
                bottom_seen  = Tof_bottom_seq;
                dcnt         = 0u;
                old_alt_time = alt_time;
                alt_time     = Tof_bottom_us * 1.0e-6;  // when its task read it
                h            = alt_time - old_alt_time;

                // 距離の値の更新
                RawRange = Tof_bottom_mm;
                // In the air 0 (nothing in range) is no reading. It counted as one: the "height sensor silent" landing
                // never came, the height froze and the drone went up to the ceiling (v10 flight 8)
                const bool in_air = Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE;
                if (RawRange > 0 || !in_air) Tof_last_ms = millis();
                // Front ToF (its task reads it: every reading parked, every 3rd bottom one in flight)
                if (Tof_front_seq != front_seen) {
                    front_seen    = Tof_front_seq;
                    RawRangeFront = Tof_front_mm;
                    Front_mm      = RawRangeFront > 0 ? RawRangeFront : 9999;
                    Front_ms      = millis();
                }
                if (RawRange > 20) {
                    Range = RawRange;
                }
                if (RawRangeFront > 0.01) {
                    RangeFront = RawRangeFront;
                }

                // 外れ値処理
                deff = Range - old_range[1];
                if (deff > 500 && outlier_counter < 2) {
                    Range = old_range[1] + (old_range[1] - old_range[3]) / 2;
                    outlier_counter++;
                } else if (deff < -500 && outlier_counter < 2) {
                    Range = old_range[1] + (old_range[1] - old_range[3]) / 2;
                    outlier_counter++;
                }
                else {
                    outlier_counter = 0;
                    old_range[3]    = old_range[2];
                    old_range[2]    = old_range[1];
                    old_range[1]    = Range;
                }

                // Falls confirmed by the barometer (see CHECK_WINDOW)
                {
                    static int16_t tof[CHECK_WINDOW + 1];  // [0] newest
                    static float baro[CHECK_WINDOW + 1];
                    static float vk[CHECK_WINDOW + 1], dv[CHECK_WINDOW + 1], dh[CHECK_WINDOW + 1], dts[CHECK_WINDOW + 1];
                    const float imu_dv = Imu_dv, imu_dh = Imu_dh, imu_dt = Imu_dt;  // the interval ending now
                    Imu_dv = Imu_dh = Imu_dt = 0.0f;
                    static uint8_t n           = 0;
                    static uint16_t airborne_n = 0;
                    static uint8_t follow      = 0;  // samples left following an edge
                    static int16_t tof_d, off_a, off_d, prev;  // edge start offset; ToF and offset at the catch
                    static uint8_t still = 0;
                    static int16_t e_tof = 0;              // edge check: the last good reading,
                    static float e_v = 0.0f, e_h = 0.0f;  // the speed then and the height moved since (accelerometer)
                    static uint8_t e_gap = 0;
                    static bool e_ok     = false;
                    static uint16_t lost = 0;    // 0 readings in a row
                    static int16_t h_was = 0;    // height (mm) at the last sample
                    // Landing too: a ToF jump or dropout while landing made a hard landing (v3 flight 4)
                    const bool airborne = (Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE) && baro_ok();
                    if (RawRange > 0) {
                        if (airborne && lost > EDGE_GAP) {
                            // The floor is back in range: where it went meanwhile is unknown, so the height goes on from
                            // the last one instead of jumping (a jump reads as a fast climb or fall)
                            Surface_offset_mm = constrain(h_was - Range, -1500, 1500);
                            follow = 0, n = 0, e_ok = false;
                        }
                        lost = 0;
                    } else if (lost < 0xFFFF)
                        lost++;
                    if (!airborne) {
                        Surface_offset_mm = 0;
                        n                 = 0;
                        airborne_n        = 0;
                        follow            = 0;
                        e_ok              = false;
                    } else if (follow > 0) {
                        // ready for the next edge the moment this one is done (v10 flight 6: couch, then off it 0.8 s later)
                        if (RawRange > 20) e_tof = Range, e_v = Alt_velocity, e_h = 0.0f, e_gap = 0, e_ok = Range >= CHECK_MIN_RANGE;
                        else e_h += e_v * imu_dt + imu_dh, e_v += imu_dv, e_gap++;
                        // The rest of the edge: the drone holds its height now (the estimate did not jump), so
                        // what the ToF still slides is the surface. ToF only: the barometer's prop-wash error
                        // moves with the motors right at the edge. Ends once the ToF settles.
                        follow--;
                        if (Range >= CHECK_MIN_RANGE) {
                            still             = abs(Range - prev) < 20 ? still + 1 : 0;
                            prev              = Range;
                            Surface_offset_mm = constrain(off_d - (Range - tof_d), -1000, 1000);
                        }
                        if (still >= 3) follow = 0;
                        if (follow == 0) {
                            link_log('I', "surface below changed: %+.2f m, height kept",
                                     (Surface_offset_mm - off_a) / 1000.0f);
                            n = 0;
                        }
                    } else {
                        if (airborne_n < 0xFFFF) airborne_n++;
                        for (int i = CHECK_WINDOW; i > 0; i--) {
                            tof[i]  = tof[i - 1];
                            baro[i] = baro[i - 1];
                            vk[i]   = vk[i - 1];
                            dv[i]   = dv[i - 1];
                            dh[i]   = dh[i - 1];
                            dts[i]  = dts[i - 1];
                        }
                        tof[0]  = Range;
                        baro[0] = Baro_smooth_mm;
                        vk[0]   = Alt_velocity;
                        dv[0] = imu_dv, dh[0] = imu_dh, dts[0] = imu_dt;
                        if (Range < CHECK_MIN_RANGE) n = 0;  // near the ground: start over
                        if (n < CHECK_WINDOW + 1) n++;
                        // The edge check (EDGE_MM)
                        e_h += e_v * imu_dt + imu_dh;
                        e_v += imu_dv;
                        bool edge = false;
                        if (RawRange > 20 && Range >= CHECK_MIN_RANGE) {
                            const float jump = (float)(Range - e_tof) - e_h * 1000.0f;  // mm the drone did not move
                            if (e_ok && airborne_n > CHECK_SETTLE && fabsf(jump) > EDGE_MM) {
                                off_a             = Surface_offset_mm;
                                Surface_offset_mm = constrain(off_a - (int)jump, -1000, 1000);
                                edge              = true;
                            }
                            e_tof = Range, e_v = Alt_velocity, e_h = 0.0f, e_gap = 0, e_ok = true;
                        } else if (++e_gap > EDGE_GAP || Range < CHECK_MIN_RANGE) {
                            e_ok = false;
                            n    = 0;  // out of range: the window would span it
                        }
                        if (edge) {
                            off_d  = Surface_offset_mm;
                            tof_d  = Range;
                            prev   = Range;
                            still  = 0;
                            follow = CHECK_FOLLOW;
                        } else if (airborne_n > CHECK_SETTLE && n > CHECK_WINDOW) {
                            const float d_tof  = (float)(tof[0] - tof[CHECK_WINDOW]);
                            const float d_baro = baro[0] - baro[CHECK_WINDOW];
                            const float unconf = d_tof - d_baro;
                            float v = vk[CHECK_WINDOW], d_imu = 0.0f;  // m, from the speed at the window's start
                            for (int i = CHECK_WINDOW - 1; i >= 0; i--) {
                                d_imu += v * dts[i] + dh[i];
                                v += dv[i];
                            }
                            d_imu *= 1000.0f;
                            const bool imu_disagrees =
                                fabsf(d_tof - d_imu) > CHECK_UNCONF_MM && fabsf(d_imu) < 0.5f * fabsf(d_tof);
                            if (fabsf(d_tof) > CHECK_MIN_MM && fabsf(unconf) > CHECK_UNCONF_MM &&
                                fabsf(d_baro) < 0.5f * fabsf(d_tof) && imu_disagrees) {
                                // From the start of the window: the whole edge so far, then follow the rest
                                off_a             = Surface_offset_mm;
                                Surface_offset_mm = constrain(off_a - (int)unconf, -1000, 1000);
                                off_d             = Surface_offset_mm;
                                tof_d             = Range;
                                prev              = Range;
                                still             = 0;
                                follow            = CHECK_FOLLOW;
                            }
                        }
                    }
                    h_was = Range + Surface_offset_mm;
                }

            }
        } else
            dcnt++;

        Clearance = (float)Range / 1000.0f;
        if (Baro_pa > 0.0f) {
            const float mm = -Baro_pa * BARO_M_PER_PA * 1000.0f;  // absolute, only differences matter
            Baro_smooth_mm = Baro_smooth_mm == 0.0f ? mm : Baro_smooth_mm + (mm - Baro_smooth_mm) * 0.02f;  // ~0.12 s
        }
        Altitude  = alt_filter.update((float)(Range + Surface_offset_mm) / 1000.0f, Interval_time);
        if (first_flag == 1)
            EstimatedAltitude.update(Altitude, Az, Interval_time);
        else
            first_flag = 1;
        Altitude2 = EstimatedAltitude.Altitude;
        // MAX_ALTを超えたら高度下げる（自動着陸）
        if ((Altitude2 > ALT_LIMIT && Alt_flag >= 1 && Flip_flag == 0) || RawRange == 0)
            Range0flag++;
        else
            Range0flag = 0;
        if (Range0flag > RNAGE0FLAG_MAX) Range0flag = RNAGE0FLAG_MAX;
        Alt_velocity = EstimatedAltitude.Velocity;
        Az_bias      = EstimatedAltitude.Bias;
    }

    // Accel fail safe
    acc_norm = sqrt(Accel_x * Accel_x + Accel_y * Accel_y + Accel_z_d * Accel_z_d);
    Acc_norm = acc_filter.update(acc_norm, Control_period);
    if (Acc_norm > 2.0) {
        OverG_flag = 1;
        if (Over_g == 0.0) Over_g = acc_norm;
    }

    prof_mark(PROF_HEIGHT, pt);  // the rest of the sensor work: filters, ToF and height (ToF reads included)

    // Battery voltage check (Voltage and the barometer: read by the I2C task)
    filterd_v = voltage_filter.update(Voltage, Control_period);

    if (Under_voltage_flag != UNDER_VOLTAGE_COUNT) {
        if (filterd_v < POWER_LIMIT)
            Under_voltage_flag++;
        else
            Under_voltage_flag = 0;
        if (Under_voltage_flag > UNDER_VOLTAGE_COUNT) Under_voltage_flag = UNDER_VOLTAGE_COUNT;
    }

    preMode = Mode;  // 今のモードを記憶

    uint32_t et = micros();
    prof_mark(PROF_SENSOR, st);
    return (et - st) * 1.0e-6;
}