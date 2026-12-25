# RoboLink protocol

How every device in this repo (drone, Matrix, arm, camera, ...) talks to the phone app (`app/`). A new device only has to implement this; the app finds it, reads what it can do, and draws its controls. A device can also get a hand-made screen in the app (`app/lib/devices/registry.dart`); without one it gets the generic screen built from its manifest.

```
device  <--BLE-->  iPhone app        (control and live telemetry)
device  --WiFi-->  Mac                (firmware updates, StampFly black box: tools/pull_blackbox.py)
```

## BLE GATT

One service, four characteristics. UUID base `6e0fXXXX-7a1c-4b2e-9c3d-52a1f0e4b7d1`.

| Characteristic | UUID | Properties | Content |
|---|---|---|---|
| Service | `6e0f0000-…` | advertised | The app scans for this |
| INFO | `6e0f0001-…` | read | Manifest, JSON (below) |
| CMD | `6e0f0002-…` | write, write without response | Commands, UTF-8 text (below) |
| TELEM | `6e0f0003-…` | notify | Telemetry, about 10 Hz: `key=value;key=value` |
| LOG | `6e0f0004-…` | notify | Events: `L\|text`, L = `I` info, `W` warning, `E` error |

Advertised name: `<Type>-<last 4 hex of MAC>`, e.g. `StampFly-1A2B`.

## Manifest (INFO)

```json
{
  "v": 1, "type": "stampfly", "name": "StampFly", "fw": "0.1.0",
  "heartbeat_ms": 50, "failsafe_ms": 500,
  "telemetry": [{"k": "alt", "label": "Altitude", "unit": "m", "min": 0, "max": 1.5}],
  "controls":  [{"id": "kill", "label": "Kill", "kind": "tap|hold", "style": "primary|warn|danger"}],
  "params":    [{"k": "alt", "label": "Height", "unit": "m", "min": 0.15, "max": 1.0, "step": 0.05, "val": 0.3}]
}
```

- **Keep the manifest under 512 bytes**: that is the BLE limit for one value, and longer ones end up empty. `telemetry`, `controls` and `params` are optional.
- `heartbeat_ms`: how often the app must send `hb`. Omit or `0` if the device needs no heartbeat.
- `failsafe_ms`: after this long without any command, the device goes to its safe state (the drone auto-lands).
- `kind: hold`: the app requires a press-and-hold, for destructive controls.
- `sticks: true`: the device takes manual stick input (`s:` command).

## Commands (CMD)

| Text | Meaning |
|---|---|
| `hb` | Heartbeat. Any command also counts as one |
| `c:<id>` | Run control `<id>` from the manifest, e.g. `c:land` |
| `s:<x>,<y>,<z>[,<r>]` | Manual sticks, each -1..1: x right, y forward, z up, r turn right (optional, 0 if missing). Only if the manifest has `"sticks": true`. Sent instead of `hb`, so it is also the heartbeat |
| `t:<kind>,<amount>,<ms>,<cycles>` | StampFly 0.11.20+: one part of a test flight, while flying. Kinds: `rest`, `climb`, `go` (metres forward), `home`, and the steps `thrust`, `roll`, `pitch`, `turn`, `roll_swing`, `pitch_swing`. Telemetry `test`: 1 = a part runs, 0 = none, -1 = stopped for this flight. The plans: `app/lib/core/test_flights.dart` |
| `p:<key>=<value>` | Set param, e.g. `p:alt=0.4`. StampFly: `p:nn=1` the network flies, `p:nn=0` the PID (only while parked; PID at power-on; telemetry `nn` shows the current one) |
