// A fake drone for testing the UI without hardware (works in the iOS Simulator).
// Mirrors the firmware's mission logic (firmware/src/mission.cpp):
// CAL -> PARK; takeoff -> FLY, climb to 0.60 m, hover 15 s -> LAND -> PARK; kill -> PARK at once.
// Any stick input turns the hop timer off; up/down moves the target height.
// A wall stands 1.5 m ahead of the takeoff spot, to try the obstacle stop (forward blocked under 0.40 m).
import 'dart:async';
import 'dart:math' as math;

import 'protocol.dart';
import 'robolink_device.dart';

class SimulatedDrone extends RoboLinkDevice {
  SimulatedDrone() : super(name: 'SIM-Drone');

  static const _climbS = 3.0, _hoverS = 15.0, _rate = 0.15;

  Timer? _loop;
  final _rnd = math.Random();
  String _mode = 'CAL';
  double _alt = 0.02, _ref = 0.60, _bat = 4.10, _yaw = 0, _modeTime = 0, _flightTime = 0;
  bool _manual = false, _blocked = false, _nn = false;
  double _pos = 0; // metres forward from takeoff

  double get _frontMm => (1.5 - _pos) * 1000;

  @override
  Future<void> connect() async {
    setState(LinkState.connecting);
    await Future<void>.delayed(const Duration(milliseconds: 600));
    manifest = const Manifest(type: 'stampfly', name: 'Drone (sim)', firmware: 'sim', heartbeatMs: 0, sticks: true, controls: {'roll'});
    setState(LinkState.connected);
    appEvent('connected to simulator');
    _loop = Timer.periodic(const Duration(milliseconds: 100), (_) => _step(0.1));
  }

  void _setMode(String m) {
    _log('I', 'mode $_mode -> $m');
    _mode = m;
    _modeTime = 0;
  }

  void _log(String level, String text) =>
      receiveEvent(DeviceEvent.parse('$level|$text'.codeUnits));

  void _step(double dt) {
    _modeTime += dt;
    switch (_mode) {
      case 'CAL':
        if (_modeTime > 2) _setMode('PARK');
      case 'PREP': // calibration before a hop, about 3.5 s
        if (_modeTime > 3.5) {
          _log('I', 'calibrated: level trim roll 0.4, pitch -0.7 deg');
          _log('I', 'takeoff: hop to 0.60 m, hover 15 s');
          _flightTime = 0;
          _ref = 0.60;
          _manual = false;
          _pos = 0;
          _blocked = false;
          _setMode('FLY');
        }
      case 'FLY':
        _flightTime += dt;
        if (!_manual && (stickX != 0 || stickY != 0 || stickZ != 0)) {
          _manual = true;
          _log('I', 'manual control: hop timer off');
        }
        _ref = (_ref + stickZ * 0.14 * dt).clamp(0.15, 1.0);
        final near = _frontMm < (_blocked ? 500 : 400);
        if (near != _blocked) {
          _blocked = near;
          _log(near ? 'W' : 'I', near ? 'obstacle ahead ${(_frontMm / 1000).toStringAsFixed(2)} m: forward blocked' : 'path ahead clear');
        }
        var forward = stickY;
        if (near && forward > 0) forward = 0;
        if (near && _frontMm < 250) forward = -0.3;
        _pos += forward * 0.15 * dt;
        _alt += (_ref - _alt) * 0.08;
        _bat -= 0.002;
        if (!_manual && _flightTime > _climbS + _hoverS) {
          _log('W', 'auto land: hop complete');
          _setMode('LAND');
        }
      case 'LAND':
        _flightTime += dt;
        _alt = math.max(0.02, _alt - _rate * dt);
        if (_alt < 0.1) _setMode('PARK');
      default:
        _alt = math.max(0.02, _alt - 1.0 * dt); // falls if killed mid-air
        _flightTime = 0;
    }
    final airborne = _mode == 'FLY' || _mode == 'LAND';
    double noise(double a) => (_rnd.nextDouble() - 0.5) * 2 * a;
    _yaw += airborne ? noise(0.5) : 0;
    receiveTelemetry({
      'mode': _mode,
      'alt': (_alt + noise(airborne ? 0.01 : 0.002)).toStringAsFixed(3),
      'ref': _ref.toStringAsFixed(2),
      'bat': _bat.toStringAsFixed(2),
      'roll': ((_mode == 'FLY' ? stickX * 5 : 0) + noise(airborne ? 1 : 0.2)).toStringAsFixed(1),
      'pitch': ((_mode == 'FLY' ? stickY * 5 : 0) + noise(airborne ? 1 : 0.2)).toStringAsFixed(1),
      'yaw': _yaw.toStringAsFixed(1),
      'front': airborne ? _frontMm.toStringAsFixed(0) : '9999',
      'ft': _flightTime.toStringAsFixed(1),
      'link': '1',
      'nn': _nn ? '1' : '0',
    });
  }

  @override
  Future<void> send(String text) async {
    switch (text) {
      case 'p:nn=0' || 'p:nn=1' when _mode == 'PARK':
        _nn = text.endsWith('1');
        _log('I', 'pilot: ${_nn ? 'network' : 'PID'}');
      case 'c:takeoff' when _mode == 'PARK':
        _log('I', 'calibrating before takeoff: keep it flat and still');
        _setMode('PREP');
      case 'c:kill' || 'c:land' when _mode == 'PREP':
        _log('W', 'takeoff cancelled');
        _setMode('PARK');
      case 'c:land' when _mode == 'FLY':
        _log('W', 'auto land: land command');
        _setMode('LAND');
      case 'c:roll' when _mode == 'FLY':
        _log('I', 'roll: done');
      case 'c:kill':
        if (_mode == 'PARK' && _modeTime < 0.5) return; // repeats of the same kill
        _log('E', 'KILL: kill command');
        _setMode('PARK');
    }
  }

  @override
  Future<void> close() async {
    _loop?.cancel();
    setState(LinkState.disconnected);
  }
}
