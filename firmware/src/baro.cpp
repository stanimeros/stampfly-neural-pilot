// BMP280 barometer: pressure in normal mode, x16 oversampling, IIR filter x4 (~26 Hz). Compensation formulas from the BMP280 datasheet, section 8.2 (integer version).
#include "baro.hpp"
#include <Arduino.h>
#include <Wire.h>

volatile float Baro_pa = 0.0f;
volatile float Baro_c  = 0.0f;

static uint8_t Addr = 0;
static uint16_t dig_T1, dig_P1;
static int16_t dig_T2, dig_T3, dig_P2, dig_P3, dig_P4, dig_P5, dig_P6, dig_P7, dig_P8, dig_P9;

static bool read_regs(uint8_t reg, uint8_t *buf, uint8_t n) {
    Wire1.beginTransmission(Addr);
    Wire1.write(reg);
    if (Wire1.endTransmission(false) != 0) return false;
    if (Wire1.requestFrom(Addr, n) != n) return false;
    for (uint8_t i = 0; i < n; i++) buf[i] = Wire1.read();
    return true;
}

static bool write_reg(uint8_t reg, uint8_t v) {
    Wire1.beginTransmission(Addr);
    Wire1.write(reg);
    Wire1.write(v);
    return Wire1.endTransmission() == 0;
}

bool baro_init(void) {
    const uint8_t candidates[] = {0x76, 0x77};
    for (uint8_t a : candidates) {
        Addr       = a;
        uint8_t id = 0;
        if (read_regs(0xD0, &id, 1) && id == 0x58) break;
        Addr = 0;
    }
    if (!Addr) return false;
    uint8_t c[24];
    if (!read_regs(0x88, c, 24)) return (Addr = 0), false;
    auto u16 = [&](int i) { return (uint16_t)(c[i] | (c[i + 1] << 8)); };
    dig_T1 = u16(0);
    dig_T2 = (int16_t)u16(2);
    dig_T3 = (int16_t)u16(4);
    dig_P1 = u16(6);
    dig_P2 = (int16_t)u16(8);
    dig_P3 = (int16_t)u16(10);
    dig_P4 = (int16_t)u16(12);
    dig_P5 = (int16_t)u16(14);
    dig_P6 = (int16_t)u16(16);
    dig_P7 = (int16_t)u16(18);
    dig_P8 = (int16_t)u16(20);
    dig_P9 = (int16_t)u16(22);
    write_reg(0xF5, 0x08);  // standby 0.5 ms, IIR filter x4 (x16 lagged ~0.6 s)
    write_reg(0xF4, 0x57);  // temperature x2, pressure x16, normal mode
    return true;
}

bool baro_ok(void) { return Addr != 0; }

void baro_update(void) {
    static uint8_t div = 0;
    if (!Addr || ++div < 16) return;
    div = 0;
    uint8_t d[6];
    if (!read_regs(0xF7, d, 6)) return;
    const int32_t adc_p = ((int32_t)d[0] << 12) | ((int32_t)d[1] << 4) | (d[2] >> 4);
    const int32_t adc_t = ((int32_t)d[3] << 12) | ((int32_t)d[4] << 4) | (d[5] >> 4);

    int32_t v1      = ((((adc_t >> 3) - ((int32_t)dig_T1 << 1))) * ((int32_t)dig_T2)) >> 11;
    int32_t v2      = (((((adc_t >> 4) - ((int32_t)dig_T1)) * ((adc_t >> 4) - ((int32_t)dig_T1))) >> 12) * ((int32_t)dig_T3)) >> 14;
    const int32_t t_fine = v1 + v2;
    Baro_c          = ((t_fine * 5 + 128) >> 8) / 100.0f;

    int64_t p1 = ((int64_t)t_fine) - 128000;
    int64_t p2 = p1 * p1 * (int64_t)dig_P6;
    p2         = p2 + ((p1 * (int64_t)dig_P5) << 17);
    p2         = p2 + (((int64_t)dig_P4) << 35);
    p1         = ((p1 * p1 * (int64_t)dig_P3) >> 8) + ((p1 * (int64_t)dig_P2) << 12);
    p1         = (((((int64_t)1) << 47) + p1)) * ((int64_t)dig_P1) >> 33;
    if (p1 == 0) return;
    int64_t p = 1048576 - adc_p;
    p         = (((p << 31) - p2) * 3125) / p1;
    p1        = (((int64_t)dig_P9) * (p >> 13) * (p >> 13)) >> 25;
    p2        = (((int64_t)dig_P8) * p) >> 19;
    p         = ((p + p1 + p2) >> 8) + (((int64_t)dig_P7) << 4);
    Baro_pa   = (float)p / 256.0f;
}
