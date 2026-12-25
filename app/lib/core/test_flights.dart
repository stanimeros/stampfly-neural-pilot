// Test flights the drone flies by itself. To change or add one, change this file only: no new firmware (fw 0.11.20+).
// The drone knows the kinds of parts (firmware/src/mission.cpp, "Test flights") and keeps their exact timing.
import 'robolink_device.dart';

class TestPart {
  /// Steps back and forth: [amount], each phase [ms] long, [cycles] times.
  const TestPart.steps(this.kind, this.amount, this.ms, this.cycles) : minAlt = 0;
  const TestPart.rest(this.ms) : kind = 'rest', amount = 0, cycles = 0, minAlt = 0;

  /// Up, let go at [amount] metres (it stops ~0.1 m higher).
  const TestPart.climb(this.amount) : kind = 'climb', ms = 4000, cycles = 0, minAlt = 0;

  /// Forward (below 0: back) by [amount] metres. Lower than [minAlt] metres it lands instead.
  const TestPart.go(this.amount, {this.minAlt = 0}) : kind = 'go', ms = 8000, cycles = 0;

  /// Back to where the first go started.
  const TestPart.home() : kind = 'home', amount = 0, ms = 10000, cycles = 0, minAlt = 0;

  final String kind;
  final double amount, minAlt;
  final int ms, cycles;

  bool get endsByItself => kind == 'climb' || kind == 'go' || kind == 'home';
  int get duration => cycles > 0 ? 4 * cycles * ms : ms;
  String get command => 't:$kind,$amount,$ms,$cycles';
}

class TestFlight {
  const TestFlight(this.name, this.setup, this.parts);
  final String name;

  /// Shown before it starts: how to place the drone.
  final List<String> setup;
  final List<TestPart> parts;
}

// Both can be flown by the PID and by the network, to compare them.

/// Thrust, tilt and turn steps. Flown by the PID it is what the simulator is fitted on (sim/check_test_flight.py has the same
/// numbers).
const stepsTest = TestFlight('Steps test', [
  'Open floor, 1 m free all around',
  'Bright light, full battery',
  'Takes about 45 s: hops, tilts and turns, lands',
], [
  TestPart.rest(3000),
  TestPart.steps('thrust', 0.10, 300, 6),
  TestPart.rest(1000),
  TestPart.steps('roll', 0.16, 300, 4),
  TestPart.rest(1000),
  TestPart.steps('pitch', 0.16, 300, 4),
  TestPart.rest(1000),
  TestPart.steps('turn', 0.5, 500, 3),
  TestPart.rest(1000),
  TestPart.steps('roll_swing', 0.24, 600, 2),
  TestPart.rest(1000),
  TestPart.steps('pitch_swing', 0.24, 600, 2),
  TestPart.rest(2000),
]);

/// Start on the floor, pointing at a bed whose edge is 1 m ahead.
const bedTest = TestFlight('Bed test', [
  'On the floor, pointing at the bed, its edge 1 m ahead',
  '1 m free behind and on both sides',
  'Bright light, full battery',
  'Takes about 40 s: over the bed, back, lands',
], [
  TestPart.rest(8000),
  TestPart.climb(0.90),
  TestPart.rest(3000),
  TestPart.go(1.6, minAlt: 0.8),
  TestPart.rest(5000),
  TestPart.home(),
  TestPart.rest(4000),
]);

bool _running = false;

/// Hop, the parts one after the other, land. Stops when the pilot takes over, lands or kills, or the link is lost; if it
/// just stops sending, the drone lands by itself after 15 s.
Future<void> runTest(RoboLinkDevice d, TestFlight test) async {
  if (_running) return;
  _running = true;
  try {
    await d.control('takeoff');
    // Calibration (~4 s), spin-up and climb: settled 5 s into the flight
    if (!await _until(() => _flying(d) && (d.num('ft') ?? 0) >= 5, 20000)) return;
    for (final p in test.parts) {
      if (!_flying(d)) return;
      if ((d.num('alt') ?? 0) < p.minAlt) break;
      await d.testPart(p.command);
      final sent = DateTime.now();
      int passed() => DateTime.now().difference(sent).inMilliseconds;
      // Telemetry comes 10 times a second: give it time to show that this part has started
      final done = await _until(
        () => !_flying(d) || passed() >= p.duration + 100 || (p.endsByItself && passed() > 500 && d.telemetry['test'] == '0'),
        p.duration + 1000,
      );
      if (!done || !_flying(d)) return;
    }
    await d.control('land');
  } finally {
    _running = false;
  }
}

/// Flying, and the test not stopped by the drone (test=-1: the pilot took over, or something is in the way).
bool _flying(RoboLinkDevice d) =>
    d.state == LinkState.connected && d.live && d.telemetry['mode'] == 'FLY' && d.telemetry['test'] != '-1';

Future<bool> _until(bool Function() ok, int ms) async {
  final end = DateTime.now().add(Duration(milliseconds: ms));
  while (!ok()) {
    if (DateTime.now().isAfter(end)) return false;
    await Future<void>.delayed(const Duration(milliseconds: 20));
  }
  return true;
}
