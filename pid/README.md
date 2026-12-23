# Firmware PID in Python

`firmware_pid.py`: the drone's PID chain (firmware/src/flight_control.cpp and pid.cpp) ported 1:1 and vectorised. It is
the baseline pilot in the simulator (`sim/`): the network (`nn/`) starts as a copy of it and has to beat it. Change it only
together with the firmware, and check with `.venv/bin/python -m sim.check_flights` that it still flies like the real drone.
