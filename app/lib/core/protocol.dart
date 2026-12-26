// RoboLink protocol model. See docs/robolink-protocol.md at the repo root.
import 'dart:convert';

class RoboLinkUuids {
  static const service = '6e0f0000-7a1c-4b2e-9c3d-52a1f0e4b7d1';
  static const info = '6e0f0001-7a1c-4b2e-9c3d-52a1f0e4b7d1';
  static const cmd = '6e0f0002-7a1c-4b2e-9c3d-52a1f0e4b7d1';
  static const telem = '6e0f0003-7a1c-4b2e-9c3d-52a1f0e4b7d1';
  static const log = '6e0f0004-7a1c-4b2e-9c3d-52a1f0e4b7d1';
}

/// The parts of the device manifest the app uses.
class Manifest {
  final String type;
  final String name;
  final String firmware;
  final int heartbeatMs;

  /// The device takes manual stick input (`s:x,y,z`).
  final bool sticks;

  /// Ids of the commands it knows (`c:id`).
  final Set<String> controls;

  const Manifest({
    required this.type,
    required this.name,
    required this.firmware,
    required this.heartbeatMs,
    this.sticks = false,
    this.controls = const {},
  });

  factory Manifest.parse(List<int> bytes) {
    final j = jsonDecode(utf8.decode(bytes)) as Map<String, dynamic>;
    return Manifest(
      type: j['type'] as String? ?? 'unknown',
      name: j['name'] as String? ?? 'Device',
      firmware: j['fw'] as String? ?? '?',
      heartbeatMs: (j['heartbeat_ms'] as num?)?.toInt() ?? 0,
      sticks: j['sticks'] == true,
      controls: {for (final c in j['controls'] as List? ?? const []) '${c['id']}'},
    );
  }
}

/// `key=value;key=value` -> map of strings.
Map<String, String> parseTelemetry(List<int> bytes) {
  final out = <String, String>{};
  for (final pair in utf8.decode(bytes, allowMalformed: true).split(';')) {
    final eq = pair.indexOf('=');
    if (eq > 0) out[pair.substring(0, eq)] = pair.substring(eq + 1);
  }
  return out;
}

enum LogLevel { info, warning, error }

class DeviceEvent {
  final DateTime time;
  final LogLevel level;
  final String text;

  const DeviceEvent(this.time, this.level, this.text);

  /// `L|text`
  factory DeviceEvent.parse(List<int> bytes) {
    final s = utf8.decode(bytes, allowMalformed: true);
    final level = s.startsWith('E|')
        ? LogLevel.error
        : s.startsWith('W|')
            ? LogLevel.warning
            : LogLevel.info;
    return DeviceEvent(DateTime.now(), level, s.length > 2 && s[1] == '|' ? s.substring(2) : s);
  }

  String get levelCode => switch (level) { LogLevel.error => 'E', LogLevel.warning => 'W', LogLevel.info => 'I' };
}
