"""The firmware's edge check (firmware/src/surface.hpp, compiled here) on the real flights, next to the simulator's copy.

    .venv/bin/python -m sim.check_surface            # every flight in logs/blackbox/v11

For each flight: the edges it finds, where its height ends, where the firmware that flew ended (0 = right if it landed on the floor
it took off from), and the most the two versions differ. The log has ~75 of the 330 accelerometer values a second.
"""
import ctypes
import pathlib
import subprocess
import tempfile

import numpy as np
import pandas as pd

from sim.firmware_surface import G, LATE_S, Surface

ROOT = pathlib.Path(__file__).resolve().parent.parent
HZ = 330
GLUE = """#include "surface.hpp"
extern "C" {
void *make() { return new Surface; }
void reset(void *s, float raw) { ((Surface *)s)->reset(raw); }
void push(void *s, float a, float dt) { ((Surface *)s)->push(a, dt); }
void read(void *s, float raw, float *out) { Surface *c = (Surface *)s; c->read(raw); out[0] = c->off; out[1] = c->height(); out[2] = c->caught; out[3] = c->follow; }
}"""


def compiled():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "glue.cpp").write_text(GLUE)
    subprocess.run(["c++", "-std=c++11", "-O2", "-Wall", "-shared", "-fPIC", f"-I{ROOT / 'firmware/src'}", str(d / "glue.cpp"), "-o", str(d / "s.so")], check=True)
    lib = ctypes.CDLL(str(d / "s.so"))
    lib.make.restype = ctypes.c_void_p
    lib.reset.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.push.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.read.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
    return lib


def flight(path):
    """The log's last take-off to its landing, and the accelerometer's reading while parked before it."""
    d = pd.read_csv(path)
    st = d.index[(d["mode"] == "FLY") & (d["mode"].shift() != "FLY")][-1]
    parked = d.loc[:st - 1].tail(80).az
    a = d.loc[st:]
    return a[a["mode"].isin(["FLY", "LAND"])].reset_index(drop=True), parked.mean() if len(parked) > 20 else -1.0


def replay(lib, a, g0):
    c, out = ctypes.c_void_p(lib.make()), (ctypes.c_float * 4)()
    p, one = Surface(1), np.array([True])
    p.late[:] = round(LATE_S * HZ)
    first = a.below_mm[0] / 1000
    lib.reset(c, first)
    p.reset(one, first)
    up = -(a.az.values - g0) * np.cos(np.radians(a.roll.values)) * np.cos(np.radians(a.pitch.values)) * G
    t, below = a.t.values, a.below_mm.values / 1000
    rows, edges, last, since, i, start = [], [], None, 0.0, 0, None
    for now in np.arange(t[0], t[-1], 1 / HZ):
        while i + 1 < len(t) and t[i + 1] <= now:
            i += 1
        lib.push(c, up[i], 1 / HZ)
        p.push(up[i:i + 1], 1 / HZ)
        since += 1 / HZ
        if below[i] != last or since > 0.075:  # a new reading
            before = out[0]
            lib.read(c, below[i], out)
            p.read(one, below[i:i + 1])
            last, since = below[i], 0.0
            if out[2]:
                start = (now, before)
            if start and out[3] == 0:
                edges.append((start[0], out[0] - start[1]))
                start = None
            rows.append((now, below[i], out[1], out[0], p.h[0], p.off[0]))
    return np.array(rows), edges


if __name__ == "__main__":
    lib = compiled()
    for path in sorted((ROOT / "logs/blackbox/v11").glob("flight-????.csv")):
        a, g0 = flight(path)
        r, edges = replay(lib, a, g0)
        print(f"{path.stem}: ends {r[-1, 3]:+.2f} m (flown firmware {a.alt.iloc[-1] - a.below_mm.iloc[-1] / 1000:+.2f}), "
              f"differs from the sim's by {np.abs(r[:, 2:4] - r[:, 4:6]).max() * 1000:.1f} mm; edges: "
              + (", ".join(f"{t:.1f} s {x:+.2f}" for t, x in edges) or "none"))
