// A RoboLink device as the UI sees it: state, manifest, live telemetry, events, controls.
// BleDevice talks to real hardware; SimulatedDrone (sim_drone.dart) fakes one for UI testing.
import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:universal_ble/universal_ble.dart';

import 'protocol.dart';

enum LinkState { connecting, connected, reconnecting, disconnected }

abstract class RoboLinkDevice extends ChangeNotifier {
  RoboLinkDevice({required this.name});

  final String name;

  LinkState state = LinkState.connecting;
  Manifest? manifest;
  Map<String, String> telemetry = const {};
  DateTime? lastTelemetry;
  final List<DeviceEvent> events = [];

  bool _disposed = false;

  /// Telemetry is fresh if it arrived in the last second.
  bool get live => lastTelemetry != null && DateTime.now().difference(lastTelemetry!) < const Duration(seconds: 1);

  double? num(String key) => double.tryParse(telemetry[key] ?? '');

  Future<void> connect();
  Future<void> close();

  /// Manual sticks, each -1..1: x right, y forward, z up, r turn right. Sent with every heartbeat.
  double stickX = 0, stickY = 0, stickZ = 0, stickR = 0;

  void setSticks({double? x, double? y, double? z, double? r}) {
    stickX = (x ?? stickX).clamp(-1, 1);
    stickY = (y ?? stickY).clamp(-1, 1);
    stickZ = (z ?? stickZ).clamp(-1, 1);
    stickR = (r ?? stickR).clamp(-1, 1);
  }

  /// What the heartbeat carries: the sticks if the device takes them, else a plain `hb`.
  @protected
  String get heartbeatText => manifest?.sticks == true
      ? 's:${stickX.toStringAsFixed(2)},${stickY.toStringAsFixed(2)},${stickZ.toStringAsFixed(2)},${stickR.toStringAsFixed(2)}'
      : 'hb';

  /// Send a raw command (see the protocol doc).
  @protected
  Future<void> send(String text);

  /// Run a control from the manifest. Kill is sent three times: it is idempotent and must get through.
  Future<void> control(String id) async {
    for (var i = 0; i < (id == 'kill' ? 3 : 1); i++) {
      await send('c:$id');
    }
  }

  /// One part of a test flight (test_flights.dart).
  Future<void> testPart(String command) => send(command);

  /// Set a parameter. The device confirms it in its telemetry or with an event.
  Future<void> setParam(String key, Object value) => send('p:$key=$value');

  @protected
  void receiveTelemetry(Map<String, String> data) {
    telemetry = data;
    lastTelemetry = DateTime.now();
    notifyListeners();
  }

  @protected
  void receiveEvent(DeviceEvent e) {
    events.insert(0, e);
    if (events.length > 50) events.removeLast();
    notifyListeners();
  }

  /// An event from the app itself, not from the device.
  @protected
  void appEvent(String text) {
    events.insert(0, DeviceEvent(DateTime.now(), LogLevel.info, text));
    if (events.length > 50) events.removeLast();
    notifyListeners();
  }

  @protected
  void setState(LinkState s) {
    state = s;
    notifyListeners();
  }

  @override
  void notifyListeners() {
    if (!_disposed) super.notifyListeners();
  }

  @override
  void dispose() {
    _disposed = true;
    super.dispose();
  }
}

/// A real device over BLE. Reconnects by itself and sends the heartbeat the device asks for.
class BleRoboLinkDevice extends RoboLinkDevice {
  BleRoboLinkDevice({required this.id, required super.name});

  final String id;

  Timer? _heartbeat;
  Timer? _reconnect;
  StreamSubscription<bool>? _connectionSub;
  final List<StreamSubscription<Uint8List>> _valueSubs = [];
  bool _closed = false;

  @override
  Future<void> connect() async {
    _closed = false;
    _connectionSub = UniversalBle.connectionStream(id).listen((connected) {
      if (connected || _closed) return;
      appEvent('link lost');
      _scheduleReconnect();
    });
    await _open();
  }

  Future<void> _open() async {
    try {
      setState(manifest == null ? LinkState.connecting : LinkState.reconnecting);
      await UniversalBle.connect(id, timeout: const Duration(seconds: 10));
      await UniversalBle.discoverServices(id);
      // Android starts at 20-byte packets: messages arrived cut ("mode PARK -> INIT (") and the 22-byte stick
      // command did not fit. iOS negotiates a big size by itself. 247 is the most the ESP32 (NimBLE) accepts.
      try {
        await UniversalBle.requestMtu(id, 247);
      } catch (_) {}
      manifest =Manifest.parse(await UniversalBle.read(id, RoboLinkUuids.service, RoboLinkUuids.info));

      _valueSubs.add(UniversalBle.characteristicValueStream(id, RoboLinkUuids.telem)
          .listen((b) => receiveTelemetry(parseTelemetry(b))));
      _valueSubs.add(UniversalBle.characteristicValueStream(id, RoboLinkUuids.log)
          .listen((b) => receiveEvent(DeviceEvent.parse(b))));
      await UniversalBle.subscribeNotifications(id, RoboLinkUuids.service, RoboLinkUuids.telem);
      await UniversalBle.subscribeNotifications(id, RoboLinkUuids.service, RoboLinkUuids.log);

      final hb = manifest!.heartbeatMs;
      if (hb > 0) _heartbeat = Timer.periodic(Duration(milliseconds: hb), (_) => _write(heartbeatText, queue: 'hb'));

      setState(LinkState.connected);
      appEvent('connected (${manifest!.name} fw ${manifest!.firmware})');
    } catch (e) {
      appEvent('connect failed: ${e.toString().split('\n').first}');
      try {
        await UniversalBle.disconnect(id); // start the next attempt from a clean link
      } catch (_) {}
      _scheduleReconnect();
    }
  }

  void _scheduleReconnect() {
    if (_closed) return;
    _heartbeat?.cancel();
    for (final s in _valueSubs) {
      s.cancel();
    }
    _valueSubs.clear();
    setState(LinkState.reconnecting);
    _reconnect?.cancel();
    _reconnect = Timer(const Duration(seconds: 2), _open);
  }

  @override
  Future<void> send(String text) => _write(text);

  Future<void> _write(String text, {String queue = 'cmd'}) async {
    if (state != LinkState.connected) return;
    try {
      await UniversalBle.write(
        id,
        RoboLinkUuids.service,
        RoboLinkUuids.cmd,
        Uint8List.fromList(utf8.encode(text)),
        withoutResponse: true,
        queueId: queue,
      );
    } catch (e) {
      debugPrint('write $text failed: $e');
    }
  }

  @override
  Future<void> close() async {
    _closed = true;
    _heartbeat?.cancel();
    _reconnect?.cancel();
    await _connectionSub?.cancel();
    for (final s in _valueSubs) {
      await s.cancel();
    }
    _valueSubs.clear();
    appEvent('disconnected by app');
    try {
      await UniversalBle.disconnect(id);
    } catch (_) {}
    setState(LinkState.disconnected);
  }
}
