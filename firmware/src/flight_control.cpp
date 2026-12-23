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

//
// StampFly Flight Control Main Module
//
// Desigend by Kouhei Ito 2023~2024
//
// 2024-06-20 高度制御改良　段差対応
// 2024-06-25 高度制御改良　上昇持続バグ修正
// 2024-06-29 自動離陸追加
// 2024-06-29 自動着陸追加
// 2024-06-29 送信機OFFで自動着陸
// 2024-06-29 着陸時、Madgwick Filter Off
// 2024-07-21 flip関数追加、高度センサの測定限界で自動降下（暫定版）
// 2024-08-10 Acroモードで高度制御働かないバグを修正

#include "flight_control.hpp"
#include "rc.hpp"
#include "pid.hpp"
#include "sensor.hpp"
#include "led.hpp"
#include "telemetry.hpp"
#include "button.hpp"
#include "buzzer.h"
#include "mission.hpp"
#include "wifi_cli.hpp"
#include "blackbox.hpp"
#include "nn_pilot.hpp"

// モータPWM出力Pinのアサイン
// Motor PWM Pin
const int pwmFrontLeft  = 5;
const int pwmFrontRight = 42;
const int pwmRearLeft   = 10;
const int pwmRearRight  = 41;

// モータPWM周波数
// Motor PWM Frequency
const int freq = 150000;

// PWM分解能
// PWM Resolution
const int resolution = 8;

// モータチャンネルのアサイン
// Motor Channel
const int FrontLeft_motor  = 0;
const int FrontRight_motor = 1;
const int RearLeft_motor   = 2;
const int RearRight_motor  = 3;

// 制御周期
// Control period
float Control_period = 0.0025f;  // 400Hz

// PID Gain
// Rate control PID gain
const float Roll_rate_kp  = 0.65f;
const float Roll_rate_ti  = 0.7f;
const float Roll_rate_td  = 0.01;
const float Roll_rate_eta = 0.125f;

const float Pitch_rate_kp  = 0.95f;
const float Pitch_rate_ti  = 0.7f;
const float Pitch_rate_td  = 0.025f;
const float Pitch_rate_eta = 0.125f;

const float Yaw_rate_kp  = 3.0f;
const float Yaw_rate_ti  = 0.8f;
const float Yaw_rate_td  = 0.01f;
const float Yaw_rate_eta = 0.125f;

// Angle control PID gain
const float Rall_angle_kp  = 5.0f;  // 8.0
const float Rall_angle_ti  = 4.0f;
const float Rall_angle_td  = 0.04f;
const float Rall_angle_eta = 0.125f;

const float Pitch_angle_kp  = 5.0f;  // 8.0
const float Pitch_angle_ti  = 4.0f;
const float Pitch_angle_td  = 0.04f;
const float Pitch_angle_eta = 0.125f;

// Altitude control PID gain
// All PID gains are the maker's (m5stack/M5StampFly), by choice. Tuned height gains that flew smoother on this drone
// (fw 0.4-0.9.1): alt_kp 0.8 (0.38 sank and took 2 s to recover) and z_dot_ti 3.0 (0.95 bobbed +-0.15 m every ~3.2 s).
const float alt_kp     = 0.38f;
const float alt_ti     = 10.0f;  // 200.0//soso 10.0
const float alt_td     = 0.5f;   // 0.5//soso 0.5
const float alt_eta    = 0.125f;
const float alt_period = 0.0333;

#define YAW_TURN_RATE     (90.0f * PI / 180.0f)  // rad/s at full turn button
#define YAW_HOLD_KP       2.0f                   // 10 deg off -> turns back at 20 deg/s
#define YAW_HOLD_MAX_RATE (60.0f * PI / 180.0f)

const float z_dot_kp  = 0.08f;
const float z_dot_ti  = 0.95f;
const float z_dot_td  = 0.08f;  // 0.15//1.0//soso 0.08
const float z_dot_eta = 0.125f;

const float Duty_bias_up   = 1.581f;  // Altitude Control parameter　Itolab 1.589 M5Stack 1.581
const float Duty_bias_down = 1.578f;  // Auto landing  parameter Itolab 1.578 M5Stack 1.578

// Times
volatile float Elapsed_time     = 0.0f;
volatile float Old_Elapsed_time = 0.0f;
volatile float Interval_time    = 0.0f;
volatile uint16_t Loop_max_us   = 0;  // black box: slowest loop body since its last sample
volatile uint32_t S_time = 0, E_time = 0, D_time = 0, Dt_time = 0;

// Counter
uint8_t AngleControlCounter   = 0;
uint16_t RateControlCounter   = 0;
uint16_t OffsetCounter        = 0;
uint16_t Auto_takeoff_counter = 0;

// Motor Duty
volatile float FrontRight_motor_duty = 0.0f;
volatile float FrontLeft_motor_duty  = 0.0f;
volatile float RearRight_motor_duty  = 0.0f;
volatile float RearLeft_motor_duty   = 0.0f;

// 制御目標
// PID Control reference
// 角速度目標値
// Rate reference
volatile float Roll_rate_reference = 0.0f, Pitch_rate_reference = 0.0f, Yaw_rate_reference = 0.0f;
// 角度目標値
// Angle reference
volatile float Roll_angle_reference = 0.0f, Pitch_angle_reference = 0.0f, Yaw_angle_reference = 0.0f;
// 舵角指令値
// Commanad
// スロットル指令値
// Throttle
volatile float Thrust_command = 0.0f, Thrust_command2 = 0.0f;
// 角速度指令値
// Rate command
volatile float Roll_rate_command = 0.0f, Pitch_rate_command = 0.0f, Yaw_rate_command = 0.0f;
// 角度指令値
// Angle comannd
volatile float Roll_angle_command = 0.0f, Pitch_angle_command = 0.0f, Yaw_angle_command = 0.0f;

// Offset
volatile float Roll_angle_offset = 0.0f, Pitch_angle_offset = 0.0f, Yaw_angle_offset = 0.0f;
volatile float Elevator_center = 0.0f, Aileron_center = 0.0f, Rudder_center = 0.0f;

// Machine state & flag
float Timevalue          = 0.0f;
volatile uint8_t Mode    = INIT_MODE;
volatile uint8_t OldMode = INIT_MODE;
uint8_t Control_mode     = ANGLECONTROL;
// volatile uint8_t LockMode=0;
float Motor_on_duty_threshold         = 0.1f;
float Angle_control_on_duty_threshold = 0.5f;
int8_t BtnA_counter                   = 0;
uint8_t BtnA_on_flag                  = 0;
uint8_t BtnA_off_flag                 = 1;
volatile uint8_t Loop_flag            = 0;
// volatile uint8_t Angle_control_flag = 0;
uint8_t Stick_return_flag     = 0;
uint8_t Throttle_control_mode = 0;
uint8_t Landing_state         = 0;
uint8_t OladRange0flag        = 0;

// for flip
float FliRoll_rate_time          = 2.0;
uint8_t Flip_flag                = 0;
uint16_t Flip_counter            = 0;
float Flip_time                  = 2.0;
volatile uint8_t Ahrs_reset_flag = 0;
float T_flip;

// PID object and etc.
PID p_pid;
PID q_pid;
PID r_pid;
PID phi_pid;
PID theta_pid;
PID psi_pid;
// PID alt;
PID alt_pid;
PID z_dot_pid;
Filter Thrust_filtered;
Filter Duty_fr;
Filter Duty_fl;
Filter Duty_rr;
Filter Duty_rl;

volatile float Thrust0 = 0.0;
uint8_t Alt_flag       = 0;

// 速度目標Z
float Z_dot_ref = 0.0f;
#define LOST_THRUST    0.97f  // share of hover thrust while landing without a floor reading (it also fades, auto_landing())
#define LIMIT_SINK_MPS 0.15f  // gentle sink back inside the limits
#define PILOT_VZ_MPS 0.4f  // climb/sink speed at full up/down button; raise for snappier

// 高度目標
const float Alt_ref0   = 0.5f;
volatile float Alt_ref = Alt_ref0;

uint8_t ahrs_reset_flag      = 0;
uint8_t last_ahrs_reset_flag = 0;

// Function declaration
void init_pwm();
void control_init();
void variable_init(void);
void get_command(void);
void angle_control(void);
void rate_control(void);
void output_data(void);
void output_sensor_raw_data(void);
void motor_stop(void);
volatile int8_t Motor_test = -1;     // motor under bench test (0 FR, 1 FL, 2 RR, 3 RL, 4 all), -1 none
volatile float Motor_test_duty = 0;
uint8_t judge_mode_change(void);
uint8_t get_arming_button(void);
uint8_t get_flip_button(void);
void reset_rate_control(void);
void reset_angle_control(void);
uint8_t auto_landing(void);
float get_trim_duty(float voltage);
void flip(void);
float get_rate_ref(float x);

// 割り込み関数
// Intrupt function
hw_timer_t* timer = NULL;
void IRAM_ATTR onTimer() {
    Loop_flag = 1;
}

// Initialize Multi copter
void init_copter(void) {
    // Initialize Mode
    Mode = INIT_MODE;

    // Initialaze LED function
    led_init();
    esp_led(0x110000, 1);
    onboard_led1(WHITE, 1);
    onboard_led2(WHITE, 1);
    led_show();
    led_show();
    led_show();

    // Initialize Serial communication
    USBSerial.begin(115200);
    delay(1500);
    USBSerial.printf("Start StampFly!\r\n");

    // Initialize PWM
    init_pwm();
    sensor_init();
    USBSerial.printf("Finish sensor init!\r\n");

    // PID GAIN and etc. Init
    control_init();

    // Initilize Radio control
    rc_init();

    // WiFi CLI: black box download and firmware updates (only if src/secrets.h exists)
    wifi_cli_init();

    // Flight recorder, after BLE and WiFi have taken their memory
    blackbox_init();

    // Pilot network: flies when chosen in the app, otherwise only recorded
    nn_pilot_init();

    // 割り込み設定
    // Initialize intrupt
    timer = timerBegin(0, 80, true);
    timerAttachInterrupt(timer, &onTimer, true);
    timerAlarmWrite(timer, 2500, true);
    timerAlarmEnable(timer);

    // init button G0
    init_button();

    setup_pwm_buzzer();

    USBSerial.printf("Finish StampFly init!\r\n");
    USBSerial.printf("Enjoy Flight!\r\n");
    start_tone();
}

// Main loop
void loop_400Hz(void) {
    static uint8_t led = 1;
    float sense_time;
    // 割り込みにより400Hzで以降のコードが実行
    while (Loop_flag == 0);
    Loop_flag = 0;

    E_time           = micros();
    Old_Elapsed_time = Elapsed_time;
    Elapsed_time     = 1e-6 * (E_time - S_time);
    Interval_time    = Elapsed_time - Old_Elapsed_time;
    Timevalue += 0.0025f;

    // Read Sensor Value
    sense_time       = sensor_read();
    uint32_t cs_time = micros();

    // Mission requests (BLE) and failsafes
    mission_update();
    blackbox_sample();

    // LED Drive
    led_drive();
    // if (Interval_time>0.006)USBSerial.printf("%9.6f\n\r", Interval_time);
    // USBSerial.printf("Mode=%d OverG=%d\n\r", Mode, OverG_flag);
    // Begin Mode select
    if (Mode == INIT_MODE) {
        motor_stop();
        Elevator_center    = 0.0f;
        Aileron_center     = 0.0f;
        Rudder_center      = 0.0f;
        Roll_angle_offset  = 0.0f;
        Pitch_angle_offset = 0.0f;
        Yaw_angle_offset   = 0.0f;
        sensor_reset_offset();
        Mode = AVERAGE_MODE;
        return;
    } else if (Mode == AVERAGE_MODE) {
        motor_stop();
        // Gyro offset Estimate
        if (OffsetCounter < AVERAGENUM) {
            sensor_calc_offset_avarage();
            OffsetCounter++;
            return;
        }
        // Mode change
        Mode   = PARKING_MODE;
        S_time = micros();
        return;
    } else if (Mode == FLIGHT_MODE) {
        Control_period = Interval_time;

        // Judge Mode change
        if (judge_mode_change() == 1) Mode = AUTO_LANDING_MODE;
        if (rc_isconnected() == 0) Mode = AUTO_LANDING_MODE;
        // if (Range0flag == 20) Mode = AUTO_LANDING_MODE;
        if (OverG_flag == 1) Mode = PARKING_MODE;
        // No ahrs_reset() here (stock): it says "level now", wrong when it starts from a tilted surface

        // Get command
        get_command();

        // Angle Control
        angle_control();

        // Rate Control
        rate_control();
    } else if (Mode == FLIP_MODE) {
        flip();
    } else if (Mode == PARKING_MODE) {
        // Judge Mode change
        if (judge_mode_change() == 1) {
            for (int i = 0; i < 20; i++) {
                ahrs_reset();
            }
            Mode = FLIGHT_MODE;
        }
        if (last_ahrs_reset_flag != ahrs_reset_flag) {
            if (ahrs_reset_flag == 1) {
                buzzer_sound(4000, 200);
                ahrs_reset();
            }
            last_ahrs_reset_flag = ahrs_reset_flag;
        }

        // Parking
        motor_stop();
        if (Motor_test >= 0) {  // bench test (WiFi CLI `motors`, `thrust`): one motor, or 4 = all four
            const float d = Motor_test_duty;
            if (Motor_test == 0 || Motor_test == 4) set_duty_fr(d);
            if (Motor_test == 1 || Motor_test == 4) set_duty_fl(d);
            if (Motor_test == 2 || Motor_test == 4) set_duty_rr(d);
            if (Motor_test == 3 || Motor_test == 4) set_duty_rl(d);
        }
        OverG_flag = 0;
        Thrust0    = 0.0;
        Alt_flag   = 0;
        // flip reset
        Roll_rate_reference  = 0;
        Ahrs_reset_flag      = 0;
        Flip_counter         = 0;
        Flip_flag            = 0;
        Range0flag           = 0;
        Alt_ref              = Alt_ref0;
        Stick_return_flag    = 0;
        Landing_state        = 0;
        Auto_takeoff_counter = 0;
        Thrust_filtered.reset();
        EstimatedAltitude.reset();
        Duty_fr.reset();
        Duty_fl.reset();
        Duty_rr.reset();
        Duty_rl.reset();
        // if(Mode != OldMode)ahrs_reset();
    } else if (Mode == AUTO_LANDING_MODE) {
        if (auto_landing() == 1) Mode = PARKING_MODE;
        if (judge_mode_change() == 1) Mode = PARKING_MODE;

        // Angle Control
        angle_control();

        // Rate Control
        rate_control();
    }

    //// Telemetry: sent over BLE by rc.cpp, the stock ESP-NOW telemetry is off
    // telemetry_fast();
    // telemetry();

    uint32_t ce_time = micros();
    Dt_time          = ce_time - cs_time;
    // Slowest loop body since the black box last sampled (over 2500 us = a lost timer tick)
    const uint32_t body = ce_time - E_time;
    if (body > Loop_max_us) Loop_max_us = body > 65535 ? 65535 : body;
    OldMode          = Mode;  // Memory now mode
    // End of Loop_400Hz function
}

void flip(void) {
    float domega;
    float flip_delay;
    uint16_t flip_step;

    Control_period = Interval_time;
    Led_color      = FLIPCOLOR;

    // Judge Mode change
    if (judge_mode_change() == 1) Mode = AUTO_LANDING_MODE;
    if (rc_isconnected() == 0) Mode = AUTO_LANDING_MODE;
    if (OverG_flag == 1) Mode = PARKING_MODE;

    // Flip parameter set
    Flip_time            = 0.4;
    Pitch_rate_reference = 0.0;
    domega               = 0.00217f * 8.0 * PI / Flip_time / Flip_time;  // 25->22->23->225->222->221->220
    flip_delay           = 180;
    flip_step            = (uint16_t)(Flip_time / 0.0025f);
    T_flip               = get_trim_duty(Voltage) * BATTERY_VOLTAGE;

    // Flip Sequence
    if (Flip_counter < flip_delay)  // 一時的な上昇
    {
        Flip_flag = 1;
        // Roll_rate_reference = 0.0f;
        if (Voltage > 3.8)
            Thrust_command = T_flip + 0.17 * BATTERY_VOLTAGE;
        else
            Thrust_command = T_flip + 0.15 * BATTERY_VOLTAGE;
        // Angle Control
        Roll_angle_command  = 0.0;
        Pitch_angle_command = 0.0;
        angle_control();
        // Rate Control
        Yaw_rate_command = 0.0;
        rate_control();
        Flip_counter++;
    } else if (Flip_counter < (flip_step / 4 + flip_delay))  // 宙返り開始(0deg-90deg)
    {
        Flip_flag      = 2;
        Thrust_command = T_flip * 0.3f;  // 1.05//0.4
        // Rate Control
        Roll_rate_reference = Roll_rate_reference + domega;
        Pitch_rate_command  = 0.0;
        Yaw_rate_command    = 0.0;
        rate_control();
        Flip_counter++;
    } else if (Flip_counter < (2 * flip_step / 4 + flip_delay))  // 宙返り(90deg-180deg)
    {
        Flip_flag      = 3;
        Thrust_command = T_flip * 0.15f;  // 1.0//0.2
        // Rate Control
        Roll_rate_reference = Roll_rate_reference + domega;
        Pitch_rate_command  = 0.0f;
        Yaw_rate_command    = 0.0f;
        rate_control();
        Flip_counter++;
    } else if (Flip_counter < (3 * flip_step / 4 + flip_delay))  // 宙返り(180deg-270deg)
    {
        Flip_flag      = 4;
        Thrust_command = T_flip * 0.15f;  // 1.0//0.2
        // Rate Control
        Roll_rate_reference = Roll_rate_reference - domega;
        Pitch_rate_command  = 0.0f;
        Yaw_rate_command    = 0.0f;
        rate_control();
        Flip_counter++;
    } else if (Flip_counter < (flip_step + flip_delay))  // 宙返り(270deg-360deg)
    {
        Flip_flag      = 5;
        Thrust_command = T_flip * 1.0f;
        // Rate Control
        Roll_rate_reference = Roll_rate_reference - domega;
        Pitch_rate_command  = 0.0f;
        Yaw_rate_command    = 0.0f;
        rate_control();
        Flip_counter++;
    } else if (Flip_counter < (flip_step + flip_delay + 10))  // 元に戻す準備
    {
        Flip_flag = 6;
        if (Ahrs_reset_flag == 0) {
            Ahrs_reset_flag = 1;
            ahrs_reset();
        }
        Thrust_command = T_flip + 0.18f * BATTERY_VOLTAGE;
        // Rate Control
        Roll_rate_reference = 0.0f;
        Pitch_rate_command  = 0.0f;
        Yaw_rate_command    = 0.0f;
        rate_control();

        // Angle PID Reset
        phi_pid.reset();
        theta_pid.reset();

        Flip_counter++;
    } else if (Flip_counter < (flip_step + flip_delay + 200))  // 連続Flipの抑制
    {
        Flip_flag = 0;
        // Get command
        get_command();
        // Angle Control
        angle_control();
        // Rate Control
        rate_control();
        Flip_counter++;
    } else {
        // Return to Flight Mode
        Flip_flag       = 0;
        Ahrs_reset_flag = 0;
        Flip_counter    = 0;
        Mode            = FLIGHT_MODE;
    }
}

uint8_t judge_mode_change(void) {
    // Ariming Button が押されて離されたかを確認
    uint8_t state;
    static uint8_t chatter = 0;
    state                  = 0;
    if (chatter == 0) {
        if (get_arming_button() == 1) {
            chatter = 1;
        }
    } else {
        if (get_arming_button() == 0) {
            chatter++;
            if (chatter > 40) {
                chatter = 0;
                state   = 1;
            }
        }
    }
    return state;
}

///////////////////////////////////////////////////////////////////
//  PID control gain setting
//
//  Sets the gain of PID control.
//
//  Function usage
//  PID.set_parameter(PGAIN, IGAIN, DGAIN, TC, STEP)
//
//  PGAIN: PID Proportional Gain
//  IGAIN: PID Integral Gain
//   *The larger the value of integral gain, the smaller the effect of integral control.
//  DGAIN: PID Differential Gain
//  TC:    Time constant for Differential control filter
//  STEP:  Control period
//
//  Example
//  Set roll rate control PID gain
//  p_pid.set_parameter(2.5, 10.0, 0.45, 0.01, 0.001);

void control_init(void) {
    // Rate control
    p_pid.set_parameter(Roll_rate_kp, Roll_rate_ti, Roll_rate_td, Roll_rate_eta,
                        Control_period);  // Roll rate control gain
    q_pid.set_parameter(Pitch_rate_kp, Pitch_rate_ti, Pitch_rate_td, Pitch_rate_eta,
                        Control_period);  // Pitch rate control gain
    r_pid.set_parameter(Yaw_rate_kp, Yaw_rate_ti, Yaw_rate_td, Yaw_rate_eta, Control_period);  // Yaw rate control gain

    // Angle control
    phi_pid.set_parameter(Rall_angle_kp, Rall_angle_ti, Rall_angle_td, Rall_angle_eta,
                          Control_period);  // Roll angle control gain
    theta_pid.set_parameter(Pitch_angle_kp, Pitch_angle_ti, Pitch_angle_td, Pitch_angle_eta,
                            Control_period);  // Pitch angle control gain

    // Altitude control
    alt_pid.set_parameter(alt_kp, alt_ti, alt_td, alt_eta, alt_period);
    z_dot_pid.set_parameter(z_dot_kp, z_dot_ti, z_dot_td, alt_eta, alt_period);

    Duty_fl.set_parameter(0.003, Control_period);
    Duty_fr.set_parameter(0.003, Control_period);
    Duty_rl.set_parameter(0.003, Control_period);
    Duty_rr.set_parameter(0.003, Control_period);

    Thrust_filtered.set_parameter(0.01, Control_period);
}
///////////////////////////////////////////////////////////////////

float get_trim_duty(float voltage) {
    return -0.2448f * voltage + 1.5892f;
}

// Hover thrust. get_trim_duty() is the maker's model; this drone hovers on 97% of it (learned in flight,
// black box flights 8-19 and v2 1-4, always 97-99%). Without it every takeoff ramped to too much thrust
// and overshot 0.4 -> 0.63 m. Lower it if takeoffs overshoot, raise it if they sag.
#define HOVER_SCALE 0.97f

float hover_duty(float voltage) {
    return get_trim_duty(voltage) * HOVER_SCALE;
}

float get_rate_ref(float x) {
    float ref;
    float h;
    if (x < -1.0f) x = -1.0f;
    if (x > 1.0f) x = 1.0f;
    if (x >= 0.0f) {
        h   = x * (x * x * x * x * x * RATE_EXPO + x * (1 - RATE_EXPO));
        ref = PI / 180.0f * ((RATE_MAX - RATE_RATE) * h + RATE_RATE * x);
    } else {
        x   = -x;
        h   = x * (x * x * x * x * x * RATE_EXPO + x * (1 - RATE_EXPO));
        ref = -PI / 180.0f * ((RATE_MAX - RATE_RATE) * h + RATE_RATE * x);
    }
    return ref;
}

void get_command(void) {
    static uint16_t stick_count = 0;
    static float auto_throttle  = 0.0f;
    static float old_alt        = 0.0;
    float th, thlo;
    float throttle_limit = 0.7;
    float thrust_max;

    Control_mode = Stick[CONTROLMODE];
    if ((uint8_t)Stick[ALTCONTROLMODE] == AUTO_ALT)
        Throttle_control_mode = 1;
    else if ((uint8_t)Stick[ALTCONTROLMODE] == MANUAL_ALT)
        Throttle_control_mode = 0;
    else
        Throttle_control_mode = 0;

    // Thrust control
    thlo = Stick[THROTTLE];
    // thlo = thlo/throttle_limit;

    if (Throttle_control_mode == 0) {
        // Manual Throttle
        if (thlo < 0.0) thlo = 0.0;
        if (thlo > 1.0f) thlo = 1.0f;
        if ((-0.2 < thlo) && (thlo < 0.2)) thlo = 0.0f;  // 不感帯
        th = (4.13e-3 + 3.3f * thlo - 5.44f * thlo * thlo + 3.13f * thlo * thlo * thlo) * BATTERY_VOLTAGE;
        Thrust_command = Thrust_filtered.update(th, Interval_time);
    } else if (Throttle_control_mode == 1) {
        // Auto Throttle Altitude Control
        Alt_flag = 1;
        if (Auto_takeoff_counter < 500) {
            Thrust0 = (float)Auto_takeoff_counter / 1000.0;
            if (Thrust0 > hover_duty(3.8)) Thrust0 = hover_duty(3.8);
            Auto_takeoff_counter++;
        } else if (Auto_takeoff_counter < 1000) {
            Thrust0 = (float)Auto_takeoff_counter / 1000.0;
            if (Thrust0 > hover_duty(Voltage)) Thrust0 = hover_duty(Voltage);
            Auto_takeoff_counter++;
        } else
            Thrust0 = hover_duty(Voltage);

        // Get Altitude ref
        if ((-0.2 < thlo) && (thlo < 0.2)) thlo = 0.0f;  // 不感帯
        Alt_ref = Alt_ref + thlo * 0.001;
        if (Alt_ref > ALT_REF_MAX) Alt_ref = ALT_REF_MAX;
        if (Alt_ref < ALT_REF_MIN) Alt_ref = ALT_REF_MIN;
        if ((Range0flag > OladRange0flag) || (Range0flag == RNAGE0FLAG_MAX)) {
            Thrust0        = Thrust0 - 0.02;
            OladRange0flag = Range0flag;
        }
        Thrust_command = Thrust0 * BATTERY_VOLTAGE;
    }

    if (Control_mode == ANGLECONTROL) {
        Roll_angle_command = 0.4 * (Stick[AILERON] + Test_roll);  // Test_*: test flight steps (mission.cpp), 0 otherwise
        if (Roll_angle_command < -1.0f) Roll_angle_command = -1.0f;
        if (Roll_angle_command > 1.0f) Roll_angle_command = 1.0f;
        Pitch_angle_command = 0.4 * (Stick[ELEVATOR] + Test_pitch);
        if (Pitch_angle_command < -1.0f) Pitch_angle_command = -1.0f;
        if (Pitch_angle_command > 1.0f) Pitch_angle_command = 1.0f;
    } else if (Control_mode == RATECONTROL) {
        Roll_rate_reference  = get_rate_ref(Stick[AILERON]);
        Pitch_rate_reference = get_rate_ref(Stick[ELEVATOR]);
        // USBSerial.printf("%9.6f\n\r", Pitch_rate_reference*180.0f/PI);
    }

    Yaw_angle_command = Stick[RUDDER] + Test_yaw;
    if (Yaw_angle_command < -1.0f) Yaw_angle_command = -1.0f;
    if (Yaw_angle_command > 1.0f) Yaw_angle_command = 1.0f;
    // Yaw control: heading hold. The turn buttons (Stick[RUDDER]) turn at YAW_TURN_RATE; released, the nose
    // locks on where it points and a bump gets turned back. Stock only damped the turn rate, so the nose
    // wandered +-10 deg (black box flight 12). Gyro-only heading: drifts a few deg per minute.
    static float yaw_hold = 0.0f;
    if (Yaw_angle_command != 0.0f || Thrust_command / BATTERY_VOLTAGE < Motor_on_duty_threshold) {
        yaw_hold           = Yaw_angle;
        Yaw_rate_reference = YAW_TURN_RATE * Yaw_angle_command;
    } else {
        float yaw_err = yaw_hold - Yaw_angle;
        while (yaw_err > PI) yaw_err -= 2.0f * PI;
        while (yaw_err < -PI) yaw_err += 2.0f * PI;
        Yaw_rate_reference = constrain(YAW_HOLD_KP * yaw_err, -YAW_HOLD_MAX_RATE, YAW_HOLD_MAX_RATE);
    }

    // flip button check
    if (Flip_flag == 0 /*&& Throttle_control_mode == 0*/) {
        Flip_flag = get_flip_button();
        if (Flip_flag == 1) Mode = FLIP_MODE;
    }
}

#if 0
float get_trim_duty(float voltage) {
    return -0.2448f * voltage + 1.5892f;
}

void get_command(void) {
    static uint16_t stick_count = 0;
    static float auto_throttle  = 0.0f;
    static float old_alt        = 0.0;
    float th, thlo;
    float throttle_limit = 0.7;
    float thrust_max;

    Control_mode = Stick[CONTROLMODE];
    if ((uint8_t)Stick[ALTCONTROLMODE] == AUTO_ALT)
        Throttle_control_mode = 1;
    else if ((uint8_t)Stick[ALTCONTROLMODE] == MANUAL_ALT)
        Throttle_control_mode = 0;
    else
        Throttle_control_mode = 0;

    // Thrust control
    thlo = Stick[THROTTLE];
    // thlo = thlo/throttle_limit;

    if (Throttle_control_mode == 0) {
        // Manual Throttle
        if (thlo < 0.0) thlo = 0.0;
        if (thlo > 1.0f) thlo = 1.0f;
        if ((-0.2 < thlo) && (thlo < 0.2)) thlo = 0.0f;  // 不感帯
        // Throttle curve conversion　スロットルカーブ補正
        th             = (4.13e-3 + 3.3f * thlo - 5.44f * thlo * thlo + 3.13f * thlo * thlo * thlo) * BATTERY_VOLTAGE;
        Thrust_command = Thrust_filtered.update(th, Interval_time);
    } else if (Throttle_control_mode == 1) {
        // Auto Throttle Altitude Control
        Alt_flag = 1;
        if (Auto_takeoff_counter < 500) {
            Thrust0 = (float)Auto_takeoff_counter / 1000.0;
            if (Thrust0 > get_trim_duty(3.8)) Thrust0 = get_trim_duty(3.8);
            Auto_takeoff_counter++;
        } else if (Auto_takeoff_counter < 1000) {
            Thrust0 = (float)Auto_takeoff_counter / 1000.0;
            if (Thrust0 > get_trim_duty(Voltage)) Thrust0 = get_trim_duty(Voltage);
            Auto_takeoff_counter++;
        } else
            Thrust0 = get_trim_duty(Voltage);

        // Get Altitude ref
        if ((-0.2 < thlo) && (thlo < 0.2)) thlo = 0.0f;  // 不感帯
        Alt_ref = Alt_ref + thlo * 0.001;
        if (Alt_ref > ALT_REF_MAX) Alt_ref = ALT_REF_MAX;
        if (Alt_ref < ALT_REF_MIN) Alt_ref = ALT_REF_MIN;
        if ((Range0flag > OladRange0flag) || (Range0flag == RNAGE0FLAG_MAX)) {
            Thrust0        = Thrust0 - 0.02;
            OladRange0flag = Range0flag;
        }
        Thrust_command = Thrust0 * BATTERY_VOLTAGE;
    }

    Roll_angle_command = 0.4 * Stick[AILERON];
    if (Roll_angle_command < -1.0f) Roll_angle_command = -1.0f;
    if (Roll_angle_command > 1.0f) Roll_angle_command = 1.0f;
    Pitch_angle_command = 0.4 * Stick[ELEVATOR];
    if (Pitch_angle_command < -1.0f) Pitch_angle_command = -1.0f;
    if (Pitch_angle_command > 1.0f) Pitch_angle_command = 1.0f;

    Yaw_angle_command = Stick[RUDDER];
    if (Yaw_angle_command < -1.0f) Yaw_angle_command = -1.0f;
    if (Yaw_angle_command > 1.0f) Yaw_angle_command = 1.0f;
    // Yaw control
    Yaw_rate_reference = 2.0f * PI * (Yaw_angle_command - Rudder_center);

    if (Control_mode == RATECONTROL) {
        Roll_rate_reference  = 240 * PI / 180 * Roll_angle_command;
        Pitch_rate_reference = 240 * PI / 180 * Pitch_angle_command;
    }

    // flip button check
    if (Flip_flag == 0 /*&& Throttle_control_mode == 0*/) {
        Flip_flag = get_flip_button();
        if (Flip_flag == 1) Mode = FLIP_MODE;
    }
}
#endif

uint8_t auto_landing(void) {
    // Auto Landing
    uint8_t flag;
    static float auto_throttle;
    static uint16_t counter = 0;
    static float old_alt[10];
    float thrust_max;

    Alt_flag = 0;
    if (Landing_state == 0) {
        Landing_state = 1;
        counter       = 0;
        for (uint8_t i = 0; i < 10; i++) old_alt[i] = Altitude2;
        Thrust0 = hover_duty(Voltage);
    }
    if (old_alt[9] >= Altitude2)  // もし降下しなかったら、スロットル更に下げる
    {
        Thrust0 = Thrust0 * 0.9999;
    }
    // The ToF's distance only counts while it is reading (fw 0.6.1 cut the motors at ~3 m on a frozen 16 mm)
    const bool tof_ok  = tof_fresh(300);
    static bool was_ok = true;
    if (tof_ok && !was_ok) Thrust0 = hover_duty(Voltage);  // the floor is back: full thrust to brake with, not the faded one
    was_ok = tof_ok;
    if (tof_ok && Clearance < 0.15)  // 地面効果で降りなかった場合対策 (Clearance: also lands on top of a bed)
    {
        Thrust0 = Thrust0 * 0.999;
    }
    // Without the ToF: the slow thrust decay above keeps it sinking; touchdown when the thrust is well below hover
    // The network was trained to fly down to 5 cm (rl_pilot.CUT_M); the PID cuts at 10 and drops
    if ((tof_ok && Clearance < (Nn_active ? 0.05f : 0.1f)) || (!tof_ok && Thrust0 < 0.6f * hover_duty(Voltage))) {
        flag          = 1;
        Landing_state = 0;
    } else
        flag = 0;

    for (int i = 1; i < 10; i++) old_alt[i] = old_alt[i - 1];
    old_alt[0] = Altitude2;

    // Thrust_command = Thrust_filtered.update(auto_throttle*BATTERY_VOLTAGE, Interval_time);

    // Get RPY command
    Roll_angle_command = 0.4 * Stick[AILERON];
    if (Roll_angle_command < -1.0f) Roll_angle_command = -1.0f;
    if (Roll_angle_command > 1.0f) Roll_angle_command = 1.0f;
    Pitch_angle_command = 0.4 * Stick[ELEVATOR];
    if (Pitch_angle_command < -1.0f) Pitch_angle_command = -1.0f;
    if (Pitch_angle_command > 1.0f) Pitch_angle_command = 1.0f;

    Yaw_angle_command = Stick[RUDDER];
    if (Yaw_angle_command < -1.0f) Yaw_angle_command = -1.0f;
    if (Yaw_angle_command > 1.0f) Yaw_angle_command = 1.0f;
    // Yaw control
    Yaw_rate_reference = YAW_TURN_RATE * (Yaw_angle_command - Rudder_center);  // as in flight (stock: 360 deg/s)

    if (Control_mode == RATECONTROL) {
        Roll_rate_reference  = get_rate_ref(Stick[AILERON]);
        Pitch_rate_reference = get_rate_ref(Stick[ELEVATOR]);
    }

    // USBSerial.printf("thro=%9.6f Alt=%9.6f state=%d flag=%d\r\n",auto_throttle, Altitude2, Landing_state, flag);
    return flag;
}

void rate_control(void) {
    float p_rate, q_rate, r_rate;
    float p_ref, q_ref, r_ref;
    float p_err, q_err, r_err, z_dot_err;

    // Rate Control. The pilot network drives the motors from the first loop of the take-off to the motor cut.
    // It runs here, after the PID chain has set this loop's tilt targets and before the motors are written: in the loop it
    // was trained for (until 0.10.x it ran after the motors, every 2nd loop).
    nn_pilot_update();
    const bool nn_drive = Nn_active && (Mode == FLIGHT_MODE || Mode == AUTO_LANDING_MODE);
    if (!nn_drive && (Thrust_command / BATTERY_VOLTAGE < Motor_on_duty_threshold) && (Flip_flag == 0)) {
        reset_rate_control();
    } else {
        // Control angle velocity
        p_rate = Roll_rate;
        q_rate = Pitch_rate;
        r_rate = Yaw_rate;

        // Get reference
        p_ref = Roll_rate_reference;
        q_ref = Pitch_rate_reference;
        r_ref = Yaw_rate_reference;

        // Error
        p_err = p_ref - p_rate;
        q_err = q_ref - q_rate;
        r_err = r_ref - r_rate;

        // Rate Control PID
        Roll_rate_command  = p_pid.update(p_err, Interval_time);
        Pitch_rate_command = q_pid.update(q_err, Interval_time);
        Yaw_rate_command   = r_pid.update(r_err, Interval_time);

        // Altutude Control
        if (Alt_flag == 1 && Flip_flag == 0) {
            z_dot_err      = Z_dot_ref - Alt_velocity;
            Thrust_command = Thrust_filtered.update(
                (Thrust0 + z_dot_pid.update(z_dot_err, Interval_time)) * BATTERY_VOLTAGE, Interval_time);
            if (Thrust_command / BATTERY_VOLTAGE > Thrust0 * 1.15f) Thrust_command = BATTERY_VOLTAGE * Thrust0 * 1.15f;
            if (Thrust_command / BATTERY_VOLTAGE < Thrust0 * 0.85f) Thrust_command = BATTERY_VOLTAGE * Thrust0 * 0.85f;
            Thrust_command += Test_step * Thrust0 * BATTERY_VOLTAGE;  // thrust test steps (mission.cpp), 0 otherwise

        } else if (Mode == AUTO_LANDING_MODE) {
            // No floor reading: the climb speed is frozen too (v10 flight 8), so no loop on it, just less than hover
            const bool lost = !tof_fresh(300);
            if (lost) z_dot_pid.reset();
            z_dot_err      = lost ? 0.0f : -0.15f - Alt_velocity;
            Thrust_command = Thrust_filtered.update(
                (Thrust0 + z_dot_pid.update(z_dot_err, Interval_time)) * BATTERY_VOLTAGE, Interval_time);
            // Same clamp as in flight: a jump in the height reading made a huge velocity
            // spike and cut all four motors mid-air (black box flights 10 and 11, 2026-12-15)
            if (Thrust_command / BATTERY_VOLTAGE > Thrust0 * 1.15f) Thrust_command = BATTERY_VOLTAGE * Thrust0 * 1.15f;
            if (Thrust_command / BATTERY_VOLTAGE < Thrust0 * 0.85f) Thrust_command = BATTERY_VOLTAGE * Thrust0 * 0.85f;
            if (lost) Thrust_command = BATTERY_VOLTAGE * Thrust0 * LOST_THRUST;
        }

        // Motor Control
        // 正規化Duty. The PID chain above always runs; while the pilot network is in control (nn_pilot.cpp) its
        // duties go to the motors instead, through the same filter and limits.
        float d[4];
        if (nn_drive) {
            nn_pilot_duty(d);
        } else {
            d[0] = (Thrust_command + (-Roll_rate_command + Pitch_rate_command + Yaw_rate_command) * 0.25f) / BATTERY_VOLTAGE;
            d[1] = (Thrust_command + (Roll_rate_command + Pitch_rate_command - Yaw_rate_command) * 0.25f) / BATTERY_VOLTAGE;
            d[2] = (Thrust_command + (-Roll_rate_command - Pitch_rate_command - Yaw_rate_command) * 0.25f) / BATTERY_VOLTAGE;
            d[3] = (Thrust_command + (Roll_rate_command - Pitch_rate_command + Yaw_rate_command) * 0.25f) / BATTERY_VOLTAGE;
        }
        FrontRight_motor_duty = Duty_fr.update(d[0], Interval_time);
        FrontLeft_motor_duty  = Duty_fl.update(d[1], Interval_time);
        RearRight_motor_duty  = Duty_rr.update(d[2], Interval_time);
        RearLeft_motor_duty   = Duty_rl.update(d[3], Interval_time);

        const float minimum_duty = 0.0f;
        const float maximum_duty = 0.95f;

        if (FrontRight_motor_duty < minimum_duty) FrontRight_motor_duty = minimum_duty;
        if (FrontRight_motor_duty > maximum_duty) FrontRight_motor_duty = maximum_duty;

        if (FrontLeft_motor_duty < minimum_duty) FrontLeft_motor_duty = minimum_duty;
        if (FrontLeft_motor_duty > maximum_duty) FrontLeft_motor_duty = maximum_duty;

        if (RearRight_motor_duty < minimum_duty) RearRight_motor_duty = minimum_duty;
        if (RearRight_motor_duty > maximum_duty) RearRight_motor_duty = maximum_duty;

        if (RearLeft_motor_duty < minimum_duty) RearLeft_motor_duty = minimum_duty;
        if (RearLeft_motor_duty > maximum_duty) RearLeft_motor_duty = maximum_duty;

        // Duty set
        if (OverG_flag == 0) {
            set_duty_fr(FrontRight_motor_duty);
            set_duty_fl(FrontLeft_motor_duty);
            set_duty_rr(RearRight_motor_duty);
            set_duty_rl(RearLeft_motor_duty);
        } else {
            FrontRight_motor_duty = 0.0;
            FrontLeft_motor_duty  = 0.0;
            RearRight_motor_duty  = 0.0;
            RearLeft_motor_duty   = 0.0;
            motor_stop();
            // OverG_flag=0;
            Mode = PARKING_MODE;
        }
    }
}

void reset_rate_control(void) {
    motor_stop();
    FrontRight_motor_duty = 0.0;
    FrontLeft_motor_duty  = 0.0;
    RearRight_motor_duty  = 0.0;
    RearLeft_motor_duty   = 0.0;
    Duty_fr.reset();
    Duty_fl.reset();
    Duty_rr.reset();
    Duty_rl.reset();
    p_pid.reset();
    q_pid.reset();
    r_pid.reset();
    alt_pid.reset();
    z_dot_pid.reset();
    Roll_rate_reference  = 0.0f;
    Pitch_rate_reference = 0.0f;
    Yaw_rate_reference   = 0.0f;
    Rudder_center        = Yaw_angle_command;
    // angle control value reset
    Roll_rate_reference  = 0.0f;
    Pitch_rate_reference = 0.0f;
    phi_pid.reset();
    theta_pid.reset();
    phi_pid.set_error(Roll_angle_reference);
    theta_pid.set_error(Pitch_angle_reference);
    Flip_flag          = 0;
    Flip_counter       = 0;
    Roll_angle_offset  = 0;
    Pitch_angle_offset = 0;
}

// The PID takes over from the pilot network to land (nn_pilot.cpp, stop()). It kept running without driving the motors,
// so its integrals wound up all flight: in the sim a takeover after 30 s crashed 27 of 252 drones, 0 with this reset.
// Not the height loops: clearing those too made it jump up ~0.35 m.
void reset_attitude_pids(void) {
    phi_pid.reset();
    theta_pid.reset();
    p_pid.reset();
    q_pid.reset();
    r_pid.reset();
}

// The climb-speed loop too, as the landing uses it: v10 flight 4 held 0.3 m above the PID's target, the loop wound
// to "down", and the landing started on the 85% thrust floor (motors 164 -> 138) and fell at 0.9 m/s. Cleared, it starts
// on hover_duty(), which matched the real hover there (161 vs 161).
void reset_climb_pid(void) {
    z_dot_pid.reset();
}

void reset_angle_control(void) {
    Roll_rate_reference  = 0.0f;
    Pitch_rate_reference = 0.0f;
    phi_pid.reset();
    theta_pid.reset();
    // Alt_ref_filter.reset();
    phi_pid.set_error(Roll_angle_reference);
    theta_pid.set_error(Pitch_angle_reference);
    Flip_flag    = 0;
    Flip_counter = 0;
    /////////////////////////////////////
    // 以下の処理で、角度制御が有効になった時に
    // 急激な目標値が発生して機体が不安定になるのを防止する
    Aileron_center     = Roll_angle_command;
    Elevator_center    = Pitch_angle_command;
    Roll_angle_offset  = 0;
    Pitch_angle_offset = 0;
    /////////////////////////////////////
}

void angle_control(void) {
    float phi_err, theta_err, alt_err;
    static uint8_t cnt   = 0;
    static float timeval = 0.0f;
    // flip
    uint16_t flip_delay = 150;
    uint16_t flip_step;
    float domega;

    // PID Control
    if (Thrust_command / BATTERY_VOLTAGE < Motor_on_duty_threshold) {
        // Initialize
        reset_angle_control();
    } else {
        // Altitude Control PID
        // Still on the ground during the takeoff thrust ramp: keep the height loops empty. Otherwise they
        // pile up "too low" for ~2 s and the hop shoots to twice its height (black box flights 6-8: 0.4 -> 0.85 m).
        if (Auto_takeoff_counter < 1000 && Clearance < 0.10f) {
            alt_pid.reset();
            z_dot_pid.reset();
        }
        alt_err = Alt_ref - Altitude2;
        if (Alt_flag >= 1) Z_dot_ref = alt_pid.update(alt_err, Interval_time);
        // Up/down buttons set the climb speed directly (the old way moved a target that the slow height loop
        // chased: ~0.15 m/s and late). On release it brakes to a stop and holds there.
        static uint8_t state        = 0;  // 0 hold, 1 pilot, 2 braking
        static uint16_t brake_loops = 0;
        if (Mode != FLIGHT_MODE) state = 0;
        if (Mode == FLIGHT_MODE) {
            const float z                = Stick_input[2];  // -1..1 from the app
            if (fabsf(z) >= 0.2f) {
                state     = 1;
                Z_dot_ref = PILOT_VZ_MPS * z;
                if (z > 0 && Altitude2 >= ALT_REF_CAP) Z_dot_ref = 0.0f;
            } else if (state == 1) {
                state       = 2;
                brake_loops = 0;
            }
            if (state == 2) {
                Z_dot_ref = 0.0f;
                if (fabsf(Alt_velocity) < 0.05f || ++brake_loops > 400) state = 0;  // stopped, or 1 s
            }
            if (state != 0) {
                Alt_ref = Altitude2;
                alt_pid.reset();
            }
            // Limits: above the ceiling, too far from what is below for the ToF, or the ToF lost it
            // (v3 flight 4 ended 1.5 m over the floor with no reading): sink gently, no landing.
            // Too close to what is below (and the pilot is not taking it down): no further sinking.
            // Once back inside, it holds where it is. These also bound a wrong surface catch.
            // (Targets only move toward safety: the takeoff hop starts under CLEARANCE_MIN_M and keeps its 0.6 m.)
            if (Altitude2 > CEILING_M || Clearance > CLEARANCE_MAX_M || RawRange == 0) {
                if (Z_dot_ref > -LIMIT_SINK_MPS) Z_dot_ref = -LIMIT_SINK_MPS;
                if (Alt_ref > Altitude2) Alt_ref = Altitude2;
            } else if (Clearance < CLEARANCE_MIN_M && z > -0.2f) {
                if (Z_dot_ref < LIMIT_SINK_MPS) Z_dot_ref = LIMIT_SINK_MPS;
                if (Alt_ref < Altitude2) Alt_ref = Altitude2;
            }
        }

        if (Control_mode == ANGLECONTROL) {
            // Angle Control
            // Led_color = RED;
            // Get Roll and Pitch angle ref
            Roll_angle_reference  = 0.5f * PI * (Roll_angle_command - Aileron_center);
            Pitch_angle_reference = 0.5f * PI * (Pitch_angle_command - Elevator_center);
            if (Roll_angle_reference > (30.0f * PI / 180.0f)) Roll_angle_reference = 30.0f * PI / 180.0f;
            if (Roll_angle_reference < -(30.0f * PI / 180.0f)) Roll_angle_reference = -30.0f * PI / 180.0f;
            if (Pitch_angle_reference > (30.0f * PI / 180.0f)) Pitch_angle_reference = 30.0f * PI / 180.0f;
            if (Pitch_angle_reference < -(30.0f * PI / 180.0f)) Pitch_angle_reference = -30.0f * PI / 180.0f;

            // Error
            phi_err   = Roll_angle_reference - (Roll_angle - Roll_angle_offset);
            theta_err = Pitch_angle_reference - (Pitch_angle - Pitch_angle_offset);

            // Angle Control PID
            Roll_rate_reference  = phi_pid.update(phi_err, Interval_time);
            Pitch_rate_reference = theta_pid.update(theta_err, Interval_time);
        }
    }
}

void set_duty_fr(float duty) {
    ledcWrite(FrontRight_motor, (uint32_t)(255 * duty));
}
void set_duty_fl(float duty) {
    ledcWrite(FrontLeft_motor, (uint32_t)(255 * duty));
}
void set_duty_rr(float duty) {
    ledcWrite(RearRight_motor, (uint32_t)(255 * duty));
}
void set_duty_rl(float duty) {
    ledcWrite(RearLeft_motor, (uint32_t)(255 * duty));
}

void init_pwm(void) {
    ledcSetup(FrontLeft_motor, freq, resolution);
    ledcSetup(FrontRight_motor, freq, resolution);
    ledcSetup(RearLeft_motor, freq, resolution);
    ledcSetup(RearRight_motor, freq, resolution);
    ledcAttachPin(pwmFrontLeft, FrontLeft_motor);
    ledcAttachPin(pwmFrontRight, FrontRight_motor);
    ledcAttachPin(pwmRearLeft, RearLeft_motor);
    ledcAttachPin(pwmRearRight, RearRight_motor);
}

uint8_t get_arming_button(void) {
    static int8_t chatta = 0;
    static uint8_t state = 0;
    if ((int)Stick[BUTTON_ARM] == 1) {
        chatta++;
        if (chatta > 10) {
            chatta = 10;
            state  = 1;
        }
    } else {
        chatta--;
        if (chatta < -10) {
            chatta = -10;
            state  = 0;
        }
    }
    return state;
}

uint8_t get_flip_button(void) {
    static int8_t chatta = 0;
    uint8_t state;

    state = 0;
    if ((int)Stick[BUTTON_FLIP] == 1) {
        chatta++;
        if (chatta > 10) {
            chatta = 0;
            state  = 1;
        }
    } else {
        chatta = 0;
        state  = 0;
    }
    return state;
}

void motor_stop(void) {
    set_duty_fr(0.0);
    set_duty_fl(0.0);
    set_duty_rr(0.0);
    set_duty_rl(0.0);
}