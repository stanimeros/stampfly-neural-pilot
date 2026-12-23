// Black box flight recorder. See blackbox.cpp.
#ifndef BLACKBOX_HPP
#define BLACKBOX_HPP

#include <stdbool.h>

class Print;

void blackbox_init(void);
void blackbox_sample(void);               // call from the 400 Hz loop; records every 4th call (100 Hz)
void blackbox_event(const char *line);    // log line ("W|text"), kept with the flight
bool blackbox_busy(void);                 // true while a flight is being written to flash or sent
bool blackbox_command(const char *line, Print &out);  // WiFi CLI: bb, bb get <seq>, mem, flow [reset]; false if unknown

#endif
