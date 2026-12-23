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

#ifndef TOF_HPP
#define TOF_HPP

#include <stdint.h>
#include <vl53lx_api.h>
#include <vl53lx_platform.h>

#define INT_BOTTOM   6
#define XSHUT_BOTTOM 7
#define INT_FRONT    8
#define XSHUT_FRONT  9
#define USER_A       0

void tof_init(void);

// Readings come from the I2C task on core 0 (sensor.cpp): one read takes ~5 ms (the driver fetches the histogram
// and processes it), which stopped the 400 Hz loop for 5-11 ms each time (fw 0.11.9 test flights: 11 ms every
// 150 ms, roll wobble at the same 6.7 Hz). The loop takes the newest reading when its seq changes.
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
extern TaskHandle_t Tof_task;
extern VL53LX_DEV ToF_front, ToF_bottom;
extern volatile uint32_t Tof_bottom_seq, Tof_front_seq;  // count of readings so far
extern volatile int16_t Tof_bottom_mm, Tof_front_mm;    // the newest reading
extern volatile uint32_t Tof_bottom_us;                  // micros() when it was read
extern volatile uint32_t Tof_status_n[18];
extern volatile uint32_t Tof_rearms, Tof_isr_n, Tof_slow_n, Tof_zero_n;  // re-starts after 150 ms silent, interrupts, bottom reads > 3 ms, bottom readings 0
extern "C" volatile uint32_t Vl53lx_i2c_fails;           // failed ToF I2C transactions (vl53lx_platform.c)
int16_t tof_range_get(VL53LX_DEV dev);
void tof_test_ranging(VL53LX_DEV dev);
int16_t tof_bottom_get_range();
int16_t tof_front_get_range();

#endif