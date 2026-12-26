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
#include "surface.hpp"
#include "baro.hpp"
#include "imu.hpp"
#include "tof.hpp"
#include "flight_control.hpp"
#include "rc.hpp"
#include "trick.hpp"

Madgwick Drone_ahrs;
Alt_kalman EstimatedAltitude;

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

// Height comes from the bottom ToF, which measures to whatever is below: flying onto a bed it reads 0.45 m "lower". The edge check
// (surface.hpp) works out from the accelerometer what the drone itself moved; the rest is the surface and goes into Below.off, so
// the height stays the one above the take-off floor. Clearance stays the raw ToF.
// Until 0.11.15 it used a filtered (late) accelerometer and the barometer, and put the drone's own climb at an edge on the surface:
// 0.3 m up by itself (v11 flight 10), 0.4 m over a bed (flight 11).
static Surface Below;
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

float sensor_resume(float raw, float z, float climb) {
    Below.resume(raw, z, climb);
    Range       = raw * 1000.0f;
    Tof_last_ms = millis();
    EstimatedAltitude.set(raw + Below.off, climb);
    for (int i = 0; i < 20; i++) alt_filter.update(raw + Below.off, 0.0025f);
    return Below.off;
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
        // m/s^2 up, unfiltered: the filters above are ~0.2 s late
        Below.push(-(Accel_z_raw - Accel_z_offset) * cosf(Roll_angle) * cosf(Pitch_angle) * 9.81f, sens_interval);

        if (dcnt > interval) {
            if (ToF_bottom_data_ready_flag && !trick_blind()) {
                dcnt                       = 0u;
                old_alt_time               = alt_time;
                alt_time                   = micros() * 1.0e-6;
                h                          = alt_time - old_alt_time;
                ToF_bottom_data_ready_flag = 0;

                // 距離の値の更新
                const uint32_t bt = micros();
                RawRange          = tof_bottom_get_range();
                prof_mark(PROF_TOF_BOTTOM, bt);
                // In the air 0 (nothing in range) is no reading. It counted as one: the "height sensor silent" landing
                // never came, the height froze and the drone went up to the ceiling (v10 flight 8)
                const bool trick  = Mode == FLIP_MODE;
                const bool in_air = Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE || trick;
                if (!in_air) Tof_last_ms = millis();
                // Front ToF: every cycle while parked (stock), about 10 Hz in flight (obstacle stop)
                static uint8_t front_cnt = 0;
                if (Mode == PARKING_MODE || (!trick && ++front_cnt >= 3)) {
                    front_cnt     = 0;
                    const uint32_t ft = micros();
                    RawRangeFront     = tof_front_get_range();
                    prof_mark(PROF_TOF_FRONT, ft);
                    Front_mm      = RawRangeFront > 0 ? RawRangeFront : 9999;
                    Front_ms      = millis();
                }
                if (!in_air && RawRange > 20) {
                    Range = RawRange;
                }
                if (RawRangeFront > 0.01) {
                    RangeFront = RawRangeFront;
                }

                // 外れ値処理 (on the ground only: in the air the edge check needs every reading as it is)
                deff = Range - old_range[1];
                if (!in_air && deff > 500 && outlier_counter < 2) {
                    Range = old_range[1] + (old_range[1] - old_range[3]) / 2;
                    outlier_counter++;
                } else if (!in_air && deff < -500 && outlier_counter < 2) {
                    Range = old_range[1] + (old_range[1] - old_range[3]) / 2;
                    outlier_counter++;
                }
                else {
                    outlier_counter = 0;
                    old_range[3]    = old_range[2];
                    old_range[2]    = old_range[1];
                    old_range[1]    = Range;
                }

                // Did the surface below change?
                if (trick) {
                    Tof_last_ms = millis();
                    trick_height(RawRange / 1000.0f, Below.off);
                } else if (!in_air) {
                    Below.reset(Range / 1000.0f);
                } else {
                    static float off_was = 0.0f;
                    const float off      = Below.off;
                    const bool open      = Below.follow > 0;
                    const bool used = Below.read(RawRange / 1000.0f);
                    if (used) Range = RawRange;
                    if (used || (RawRange > 0 && RawRange <= 20)) Tof_last_ms = millis();  // on the floor it is under 2 cm
                    if (Below.caught) off_was = off;
                    if (open && Below.follow == 0) link_log('I', "surface below changed: %+.2f m, height kept", Below.off - off_was);
                }
            }
        } else
            dcnt++;

        Clearance = (float)Range / 1000.0f;
        Altitude  = alt_filter.update((float)Range / 1000.0f + Below.off, Interval_time);
        if (Mode == FLIP_MODE)
            EstimatedAltitude.set(trick_z(), trick_vz());
        else if (first_flag == 1)
            EstimatedAltitude.update(Altitude, Az, Interval_time);
        else
            first_flag = 1;
        Altitude2 = EstimatedAltitude.Altitude;
        // MAX_ALTを超えたら高度下げる（自動着陸）
        if ((Altitude2 > ALT_LIMIT && Alt_flag >= 1 && Flip_flag == 0) || (RawRange == 0 && Mode != FLIP_MODE))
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
    if (Acc_norm > (Mode == FLIP_MODE ? 4.0f : 2.0f)) {  // a trick feels up to 1.8 g (sim)
        OverG_flag = 1;
        if (Over_g == 0.0) Over_g = acc_norm;
    }

    prof_mark(PROF_HEIGHT, pt);  // the rest of the sensor work: filters, ToF and height (ToF reads included)

    // Battery voltage check
    pt        = micros();
    Voltage   = ina3221.getVoltage(INA3221_CH2);
    if (Motor_test >= 0) {  // bench motor test only: three more I2C reads
        Current_a[0] = ina3221.getCurrent(INA3221_CH1);
        Current_a[1] = ina3221.getCurrent(INA3221_CH2);
        Current_a[2] = ina3221.getCurrent(INA3221_CH3);
    }
    prof_mark(PROF_POWER, pt);
    pt = micros();
    baro_update();
    prof_mark(PROF_BARO, pt);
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