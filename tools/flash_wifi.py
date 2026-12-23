#!/usr/bin/env python3
"""Update the StampFly firmware over its WiFi CLI (firmware 0.11.3 and later; parked, same WiFi).

Sends `ota <bytes>` on TCP port 23, then the image. The drone checks it and restarts into it; anything wrong
leaves the old firmware running. Then waits for the restart and prints the new `version`. Standard library only.

    pio run -e ota -t upload                                  # builds, then runs this
    python3 tools/flash_wifi.py                               # firmware/.pio/build/esp32-s3-devkitc-1/firmware.bin
    python3 tools/flash_wifi.py --host 192.168.1.42 --bin other.bin
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pull_blackbox import Cli  # noqa: E402

DEFAULT_BIN = pathlib.Path(__file__).resolve().parent.parent / "firmware/.pio/build/esp32-s3-devkitc-1/firmware.bin"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="stampfly.local", help="the drone, or its IP address")
    parser.add_argument("--bin", type=pathlib.Path, default=DEFAULT_BIN)
    args = parser.parse_args()
    image = args.bin.read_bytes()
    try:
        cli = Cli(args.host, timeout=30)  # the image takes ~11 s to send over WiFi
        print(f"drone {cli.run('version')[0]}: sending {len(image)} bytes ({args.bin.name})...")
        cli.send(f"ota {len(image)}")
        answer = cli.line()
        if answer != "OTA READY":
            sys.exit(answer)
        cli.sock.sendall(image)
        cli.sock.settimeout(60)  # the image check takes a few seconds
        reply = cli.line()
    except (OSError, RuntimeError) as e:
        sys.exit(f"drone at {args.host}: {e}\n(on, parked, same WiFi?)")
    print(reply)
    if not reply.startswith("ok"):
        sys.exit(1)
    for _ in range(30):  # the restart and the WiFi join
        time.sleep(2)
        try:
            print("now running", Cli(args.host, timeout=5).run("version")[0])
            return
        except (OSError, RuntimeError):
            continue
    sys.exit("no answer after the restart: check it over USB")


if __name__ == "__main__":
    main()
