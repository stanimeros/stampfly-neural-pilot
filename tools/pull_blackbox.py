#!/usr/bin/env python3
"""Pull StampFly black box flights over WiFi into logs/blackbox/ and decode them to CSV.

The drone must be on, parked, and on the same WiFi as the Mac (src/secrets.h); this talks to its WiFi CLI (TCP port 23). It keeps the last
~20 minutes of flights in flash, so this works any time later, e.g. after flying outdoors without WiFi.
Files go to logs/blackbox/vN/flight-NNNN.*, one folder per record format (the drone restarts its flight
numbers when the format changes). A flight already pulled (same bytes) is skipped; a different flight under a
number already taken (e.g. after the drone's flash was wiped) is kept as flight-NNNN-b, -c, ... Never overwrites.
Standard library only.

    python3 tools/pull_blackbox.py                 # from stampfly.local
    python3 tools/pull_blackbox.py --host 192.168.1.42
    python3 tools/pull_blackbox.py --decode FILE   # re-decode a saved .bin

Per flight: .bin (raw), .csv (samples, 100 Hz since fw 0.11.9, really ~80; 25 Hz before), -events.txt (log lines), and
-fast.csv for flights from older firmware that had a fast burst at 200 Hz (rates, angles, motors, sticks).
Columns that need a word: baro_alt_m is the height change since the first sample from pressure alone; below_mm / front_mm
are the raw ToF readings; nn_t, nn_r, nn_p, nn_y the pilot network's thrust and roll/pitch/yaw push (-1..1), nn_ok its boot
self-test, nn_us its run time, nn_on whether it was flying; loop_max_us the slowest loop since the previous sample; vz the climb
speed the PID uses; flow_vx / flow_vy the speed over the floor (forward, right, m/s) from the floor sensor, flow_dx .. flow_pitch
its raw counts and the turn over the same time (rad), flow_q the texture. Reads the current format only (v11, fw 0.11.9+: 100 Hz, really ~80); older flights were decoded when they were pulled.
Format: firmware/src/blackbox.cpp.
"""
import argparse
import csv
import pathlib
import socket
import struct
import sys
import zlib

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "logs" / "blackbox"
HEADER = struct.Struct("<IHHHHIIII16s16sI")
DATA_AT = 256  # the packed samples start here
SAMPLE = struct.Struct("<IBBhhhhhhhhHBBBBbbbbhhhHhHHbbbbHHhhhhhhhBB")
FAST_HDR = struct.Struct("<HHIII")  # header spare bytes: fast burst sample size, nominal Hz, count, t0 ms, t1 ms (0 before fw 0.4.4)
FAST_OLD = struct.Struct("<hhhhhBBBBbbbB")  # p q r (deg/s*10), roll pitch (deg*100), 4 motors, sticks x y r (*100), mode
FAST = struct.Struct("<hhhhhBBBBbbbBhHHb")  # fw 0.11.9+: and az (g*1000), below_mm, vbat_mv, step (*100)
FAST_COLUMNS = ["t", "mode", "p", "q", "r", "roll", "pitch", "m_fr", "m_fl", "m_rr", "m_rl", "stick_x", "stick_y", "stick_r",
                "az", "below_mm", "vbat", "step"]
MAGIC = 0x42424653
BLOCK, BLOCK_HDR, BLOCK_MAGIC = 1024, struct.Struct("<HHHHI"), 0xB10C
WIDTHS = [struct.calcsize("<" + c) for c in SAMPLE.format[1:]]  # bytes of each field
MODES = {0: "INIT", 1: "CAL", 2: "FLY", 3: "PARK", 4: "LOG", 5: "LAND", 6: "FLIP"}
COLUMNS = ["t", "mode", "link", "undervolt", "roll", "pitch", "yaw", "p", "q", "r", "alt", "alt_ref", "vbat",
           "m_fr", "m_fl", "m_rr", "m_rl", "stick_x", "stick_y", "stick_z", "stick_r",
           "ax", "ay", "az", "baro_pa", "baro_c", "baro_alt_m", "below_mm", "front_mm", "nn_t", "nn_r", "nn_p", "nn_y",
           "nn_ok", "nn_us", "loop_max_us", "nn_on", "vz",
           "flow_dx", "flow_dy", "flow_roll", "flow_pitch", "flow_vx", "flow_vy", "flow_q", "flow_n", "flow_good", "hold"]


class Cli:
    """The drone's WiFi CLI (firmware/src/wifi_cli.cpp): one command per line; text answers end with "end"."""

    def __init__(self, host: str, port: int = 23, timeout: float = 10):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.buf = b""

    def line(self) -> str:
        while b"\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("the drone closed the connection")
            self.buf += chunk
        out, self.buf = self.buf.split(b"\n", 1)
        return out.decode(errors="replace")

    def exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("the drone closed the connection")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send(self, command: str) -> None:
        self.sock.sendall(command.encode() + b"\n")

    def run(self, command: str) -> list[str]:
        """Lines of a text answer; raises on "error: ..."."""
        self.send(command)
        lines = []
        while (line := self.line()) != "end":
            if line.startswith("error:"):
                raise RuntimeError(line)
            lines.append(line)
        return lines

    def get(self, seq: int) -> bytes:
        self.send(f"bb get {seq}")
        head = self.line()
        if not head.startswith("BB "):
            raise RuntimeError(head)
        return self.exact(int(head.split()[1]))


def unpack(data: bytes) -> tuple[list, int]:
    """Samples from the packed blocks (firmware/src/bb_codec.hpp), and how many blocks were damaged."""
    out, bad = [], 0
    for at in range(0, len(data), BLOCK):
        b = data[at:at + BLOCK]
        magic, n, used, _, crc = BLOCK_HDR.unpack_from(b)
        if magic != BLOCK_MAGIC or used > BLOCK or zlib.crc32(b[BLOCK_HDR.size:used]) != crc:
            bad += 1
            continue
        pos = BLOCK_HDR.size + SAMPLE.size
        cur = list(SAMPLE.unpack_from(b, BLOCK_HDR.size))
        out.append(tuple(cur))
        for _ in range(n - 1):
            mask, nib = int.from_bytes(b[pos:pos + (len(WIDTHS) + 7) // 8], "little"), 2 * (pos + (len(WIDTHS) + 7) // 8)
            cur[0] += 12  # BB_T_STEP (40 before format v11)
            for k, w in enumerate(WIDTHS):
                if not mask >> k & 1:
                    continue
                u = shift = 0
                while True:
                    g = b[nib // 2] >> (4 * (nib & 1)) & 15
                    nib += 1
                    u |= (g & 7) << shift
                    shift += 3
                    if g < 8:
                        break
                v = (cur[k] + (u >> 1 ^ -(u & 1))) & ((1 << 8 * w) - 1)
                cur[k] = v - (1 << 8 * w) if SAMPLE.format[1 + k].islower() and v >> (8 * w - 1) else v
            out.append(tuple(cur))
            pos = (nib + 1) // 2
    return out, bad


def decode(raw: bytes, stem: pathlib.Path) -> str:
    magic, version, sample_size, rate, flags, seq, n, ev_len, t0, fw, spare, data_len = HEADER.unpack_from(raw)
    fast_size, fast_rate, fast_n, fast_t0, fast_t1 = FAST_HDR.unpack_from(spare)
    fast_dt = (fast_t1 - fast_t0) / 1000 / (fast_n - 1) if fast_n > 1 else 0.0
    if magic != MAGIC or version != 11 or sample_size != SAMPLE.size:
        raise ValueError(f"{stem}: not a current black box record (version {version})")
    samples, bad = unpack(raw[DATA_AT:DATA_AT + data_len])
    with stem.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        p0 = None
        for sample in samples:
            (t, mode, fl, roll, pitch, yaw, p, q, r, alt, ref, mv, fr, fl_, rr, rl, sx, sy, sz, sr,
             ax, ay, az, baro, baro_c, below_mm, front_mm, *nn, nn_us, loop_us, vz,
             fdx, fdy, fr_, fp_, fvx, fvy, fq, fn) = sample
            pa = 80000 + baro / 2 if baro else None
            p0 = p0 or pa
            w.writerow([f"{(t - t0) / 1000:.3f}", MODES.get(mode, mode), fl & 1, (fl >> 1) & 1,
                        roll / 100, pitch / 100, yaw / 100, p / 10, q / 10, r / 10, alt / 1000, ref / 1000,
                        mv / 1000, fr, fl_, rr, rl, sx / 100, sy / 100, sz / 100, sr / 100,
                        ax / 1000, ay / 1000, az / 1000, pa or "", baro_c / 100,
                        f"{44330 * (1 - (pa / p0) ** 0.1903):.3f}" if pa else "", below_mm, front_mm,
                        *[x / 100 for x in nn], (fl >> 2) & 1, nn_us, loop_us, (fl >> 3) & 1, vz / 1000,
                        fdx, fdy, fr_ / 10000, fp_ / 10000, fvx / 1000, fvy / 1000, fq, fn & 127, fn >> 7, (fl >> 4) & 1])
    events = raw[DATA_AT + data_len:][:ev_len].decode("utf-8", "replace")
    # Event lines carry the drone's millis(); make them relative to the first sample like the CSV
    lines = []
    for line in events.splitlines():
        ms, _, text = line.partition(" ")
        lines.append(f"{(int(ms) - t0) / 1000:8.2f}  {text}" if ms.isdigit() else line)
    stem.with_name(stem.name + "-events.txt").write_text("\n".join(lines) + "\n")
    fast = ""
    fmt = {FAST.size: FAST, FAST_OLD.size: FAST_OLD}.get(fast_size) if fast_n else None
    if fmt:
        base = DATA_AT + data_len + ev_len
        with stem.with_name(stem.name + "-fast.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FAST_COLUMNS[:14 if fmt is FAST_OLD else None])
            for i in range(fast_n):
                p_, q_, r_, roll, pitch, fr, fl_, rr, rl, sx, sy, sr, mode, *more = fmt.unpack_from(raw, base + i * fmt.size)
                extra = [more[0] / 1000, more[1], more[2] / 1000, more[3] / 100] if more else []
                w.writerow([f"{(fast_t0 - t0) / 1000 + i * fast_dt:.4f}", MODES.get(mode, mode), p_ / 10, q_ / 10,
                            r_ / 10, roll / 100, pitch / 100, fr, fl_, rr, rl, sx / 100, sy / 100, sr / 100, *extra])
        fast = f", fast burst {fast_n * fast_dt:.1f} s at {1 / fast_dt:.0f} Hz"
    cut = "".join(text for bit, text in ((1, ", a gap: flash was too slow"), (2, ", end missing: storage full"),
                                         (4, ", power lost: no log lines")) if flags & bit)
    cut += f", {bad} damaged blocks skipped" if bad else ""
    secs = (samples[-1][0] - samples[0][0]) / 1000 if len(samples) > 1 else 0.0  # real time: the loop is slower than nominal
    real_hz = (len(samples) - 1) / secs if secs else 0.0
    return f"flight {seq}: {secs:.0f} s at {real_hz:.0f} Hz ({rate} nominal), fw {fw.rstrip(b'\0').decode()}{cut}{fast}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="stampfly.local", help="the drone, or its IP address")
    parser.add_argument("--decode", type=pathlib.Path, help="decode a saved .bin instead of downloading")
    args = parser.parse_args()

    if args.decode:
        print(decode(args.decode.read_bytes(), args.decode.with_suffix("")))
        return

    try:
        cli = Cli(args.host)
        fw = cli.run("version")[0]
        flights = [dict(zip(("seq", "samples", "events", "bytes"), map(int, line.split()[1:]))) for line in cli.run("bb")]
    except (OSError, RuntimeError) as e:
        sys.exit(f"cannot reach the drone at {args.host}: {e}\n(on, parked, same WiFi?)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"drone {fw}, {len(flights)} flights stored")
    for fl in sorted(flights, key=lambda f: f["seq"]):
        cli.sock.settimeout(60)
        raw = cli.get(fl["seq"])
        if len(raw) != fl["bytes"]:
            print(f"flight {fl['seq']}: short download ({len(raw)} of {fl['bytes']} bytes), skipped")
            continue
        version = HEADER.unpack_from(raw)[1]
        folder = OUT_DIR / f"v{version}"
        folder.mkdir(exist_ok=True)
        stem, suffix = None, ""
        for suffix in [""] + [f"-{c}" for c in "bcdefghijklmnopqrstuvwxyz"]:
            stem = folder / f"flight-{fl['seq']:04d}{suffix}"
            if not stem.with_suffix(".bin").exists() or stem.with_suffix(".bin").read_bytes() == raw:
                break
        if stem.with_suffix(".bin").exists():
            continue  # already pulled
        stem.with_suffix(".bin").write_bytes(raw)
        print(decode(raw, stem), "->", stem.with_suffix(".csv").relative_to(OUT_DIR.parent.parent))


if __name__ == "__main__":
    main()
