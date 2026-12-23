// BMP280 barometer on the shared I2C bus (Wire1). Confirms falls seen by the bottom ToF (sensor.cpp).
#pragma once
#include <stdint.h>

bool baro_init(void);   // true if a BMP280 answered (0x76 or 0x77)
bool baro_ok(void);     // found at boot
void baro_read(void);   // one reading; the I2C task (sensor.cpp) calls it at 25 Hz
extern volatile float Baro_pa;  // pressure, Pa (0 = no barometer)
extern volatile float Baro_c;   // its temperature, deg C
