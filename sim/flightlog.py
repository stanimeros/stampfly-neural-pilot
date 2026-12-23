"""Load StampFly black box flights (logs/blackbox/vN/) as tidy arrays in SI units.

The recorder runs at ~21 Hz (400 Hz / 16 with timer jitter), with occasional gaps while WiFi/BLE are busy.
Everything here works on the FLY segments only, split at gaps so derivatives never cross one.
"""
import glob
import pathlib

import numpy as np
import pandas as pd

LOG_DIR = pathlib.Path(__file__).resolve().parents[1] / "logs" / "blackbox"
G = 9.81
MOTORS = ["m_fr", "m_fl", "m_rr", "m_rl"]
GAP_S = 0.08  # longer than this between samples starts a new segment


def flight_files(pattern="v*/flight-*.csv"):
    return [f for f in sorted(glob.glob(str(LOG_DIR / pattern))) if not f.endswith(("-events.csv", "-fast.csv"))]


def load(path):
    """One flight as a DataFrame with SI columns added (rad, rad/s, m/s^2, duty 0..1)."""
    d = pd.read_csv(path)
    d["flight"] = f"{pathlib.Path(path).parent.name}/{pathlib.Path(path).stem}"
    for c in ["roll", "pitch", "yaw"]:
        d[c + "_rad"] = np.radians(d[c])
    for c in ["p", "q", "r"]:
        d[c + "_rad"] = np.radians(d[c])
    for c in MOTORS:
        d[c + "_d"] = d[c] / 255.0
    d["duty"] = d[[c + "_d" for c in MOTORS]].mean(axis=1)
    # Body z points down: at rest az = -1 g. Thrust per unit mass along body up, in m/s^2:
    d["thrust_acc"] = -d["az"] * G
    return d


def segments(d, modes=("FLY",), min_len=20):
    """Contiguous runs of `modes` with no sample gap; each a DataFrame with a 'seg' id."""
    fly = d[d["mode"].isin(modes)]
    if fly.empty:
        return []
    t = fly["t"].to_numpy()
    breaks = np.flatnonzero(np.diff(t) > GAP_S) + 1
    idx = np.split(np.arange(len(fly)), breaks)
    return [fly.iloc[i].reset_index(drop=True) for i in idx if len(i) >= min_len]
