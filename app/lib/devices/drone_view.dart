// Controller for drones, in landscape: status + numbers across the top; drag pad | hop / land / kill | turn, up/down.
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../core/robolink_device.dart';
import '../core/test_flights.dart';
import '../ui/theme.dart';
import '../ui/widgets.dart';
import 'common.dart';

class DroneView extends StatefulWidget {
  const DroneView({super.key, required this.device});
  final RoboLinkDevice device;

  @override
  State<DroneView> createState() => _DroneViewState();
}

class _DroneViewState extends State<DroneView> {
  // Flying is landscape, like a game controller: drag pad under the left thumb, turn and up/down under the right.
  // The rest of the app stays portrait (main.dart).
  @override
  void initState() {
    super.initState();
    SystemChrome.setPreferredOrientations([DeviceOrientation.landscapeLeft, DeviceOrientation.landscapeRight]);
  }

  @override
  void dispose() {
    SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final d = widget.device;
    final connected = d.state == LinkState.connected && d.live;
    final mode = d.telemetry['mode'] ?? '';
    final killed =
        d.events.firstOrNull?.text.startsWith('KILL') == true &&
        DateTime.now().difference(d.events.first.time) < const Duration(seconds: 3);
    // Hop spins up for about 2.5 s before it leaves the ground
    final takingOff = mode == 'FLY' && (d.num('alt') ?? 0) < 0.1 && (d.num('ft') ?? 0) < 4;
    final (status, color) = takingOff ? ('Taking off', Hud.cyan) : _status(mode, killed, connected);
    final flying = connected && mode == 'FLY';
    // While landing, tilt and turn still steer (the drone ignores up/down then): fw 0.5.2+
    final steering = connected && (mode == 'FLY' || mode == 'LAND' || mode == 'FLIP');

    final nn = d.telemetry['nn']; // null: firmware before 0.9.2, no switch
    final test = d.telemetry['test']; // null: firmware before 0.11.9, no test flights; '1' while a part of one runs

    // Top bar, full width: back to the device list, status, the numbers, then the menu
    final topBar = HudPanel(
      accent: color,
      padding: const EdgeInsets.fromLTRB(4, 8, 18, 8),
      child: Row(
        children: [
          // Back to the device list
          IconButton(onPressed: () => Navigator.of(context).pop(), icon: const Icon(Icons.arrow_back, color: Hud.text)),
          const SizedBox(width: 8),
          SizedBox(
            width: 170,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Container(width: 8, height: 8, decoration: BoxDecoration(color: color, shape: BoxShape.circle)),
                    const SizedBox(width: 8),
                    Text((test == '1' && mode == 'FLY' ? 'Testing' : status).toUpperCase(), style: Hud.value(size: 18, color: color).copyWith(letterSpacing: 1.5)),
                  ],
                ),
                if (mode == 'FLY' || mode == 'LAND')
                  Padding(
                    padding: const EdgeInsets.only(left: 16),
                    child: Text('${d.num('ft')?.toStringAsFixed(1) ?? '0.0'} s', style: Hud.label()),
                  ),
              ],
            ),
          ),
          Expanded(
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceAround,
              children: [
                Readout(label: 'Altitude', value: d.num('alt')?.toStringAsFixed(2) ?? '—', unit: 'm'),
                Readout(label: 'Target', value: d.num('ref')?.toStringAsFixed(2) ?? '—', unit: 'm'),
                Readout(label: 'Battery', value: d.num('bat')?.toStringAsFixed(2) ?? '—', unit: 'V'),
                _front(d.num('front')),
                if ((d.num('fq') ?? -1) >= 0)
                  Flexible(
                    child: FittedBox(fit: BoxFit.scaleDown, child: _moving(d.num('vx') ?? 0, d.num('vy') ?? 0, d.num('fq')!, d.telemetry['hold'] == '1')),
                  ),
              ],
            ),
          ),
          // Test flights (planned in test_flights.dart): the drone hops, flies them and lands by itself.
          // Any stick or turn/up/down press takes over; Land and Kill work as always.
          if (test != null)
            PopupMenuButton<TestFlight>(
              icon: const Icon(Icons.more_vert, color: Hud.text),
              tooltip: 'More',
              onSelected: (t) => _confirmTest(t, nn == '1' ? 'Network' : 'PID'),
              itemBuilder: (_) => [
                for (final (t, icon) in [(stepsTest, Icons.science), (bedTest, Icons.bed)])
                  PopupMenuItem(
                    value: t,
                    enabled: connected && mode == 'PARK',
                    child: Row(
                      children: [
                        Icon(icon, color: Hud.green),
                        const SizedBox(width: 12),
                        Text(t.name),
                      ],
                    ),
                  ),
              ],
            ),
        ],
      ),
    );
    final buttons = Column(
      children: [
        if (nn != null) ...[
          PilotSwitch(
            network: nn == '1',
            onChanged: connected && mode == 'PARK' ? (on) => d.setParam('nn', on ? 1 : 0) : null,
          ),
          const SizedBox(height: 8),
        ],
        Row(
          children: [
            Expanded(
              child: GlowButton(
                label: 'Hop',
                icon: Icons.flight_takeoff,
                color: Hud.cyan,
                height: 48,
                onPressed: connected && mode == 'PARK' ? () => d.control('takeoff') : null,
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: GlowButton(
                label: 'Land',
                icon: Icons.flight_land,
                color: Hud.amber,
                height: 48,
                onPressed: flying ? () => d.control('land') : null,
              ),
            ),
          ],
        ),
        // Barrel roll (fw 0.12.0+), PID only. The drone refuses it, and says why, when too low or the battery is not fresh
        if (d.manifest?.controls.contains('roll') == true) ...[
          const SizedBox(height: 8),
          GlowButton(
            label: 'Roll',
            icon: Icons.sync,
            color: Hud.violet,
            height: 48,
            onPressed: flying && nn != '1' ? () => d.control('roll') : null,
          ),
        ],
        const SizedBox(height: 8),
        HoldButton(
          label: 'Kill',
          color: Hud.red,
          height: 48,
          onConfirmed: d.state == LinkState.connected ? () => d.control('kill') : null,
        ),
      ],
    );
    Widget pair(IconData a, IconData b, bool enabled, void Function(double) set) => Column(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        PressButton(icon: a, enabled: enabled, onChanged: (on) => set(on ? 1 : 0)),
        const SizedBox(height: 12),
        PressButton(icon: b, enabled: enabled, onChanged: (on) => set(on ? -1 : 0)),
      ],
    );

    return LayoutBuilder(
      // While the phone is still turning the screen is briefly portrait: draw nothing instead of an overflow
      builder: (context, box) => box.maxWidth < box.maxHeight
          ? const SizedBox.shrink()
          : Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                topBar,
                const SizedBox(height: 6),
                // Latest message, full width so it is not cut off
                EventTicker(device: d),
                const SizedBox(height: 6),
                Expanded(
                  child: Row(
                    children: [
                      // Left thumb: drag pad
                      Center(
                        child: DragPad(
                          size: 170,
                          enabled: steering,
                          onChanged: (x, y) => d.setSticks(x: x, y: y),
                        ),
                      ),
                      const SizedBox(width: 24),
                      // Middle: hop / land / kill
                      Expanded(
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [buttons],
                        ),
                      ),
                      const SizedBox(width: 24),
                      // Right thumb: turn (top right, bottom left), up/down moves the target height
                      pair(Icons.rotate_right, Icons.rotate_left, steering, (v) => d.setSticks(r: v)),
                      const SizedBox(width: 12),
                      pair(Icons.keyboard_arrow_up, Icons.keyboard_arrow_down, flying, (v) => d.setSticks(z: v)),
                    ],
                  ),
                ),
              ],
            ),
    );
  }

  /// How to set the test up, then Start.
  Future<void> _confirmTest(TestFlight test, String pilot) async {
    final start = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        scrollable: true, // landscape: little height
        title: Text('${test.name} · $pilot'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            for (final line in [...test.setup, 'Touch any control to take over'])
              Padding(padding: const EdgeInsets.symmetric(vertical: 3), child: Text('•  $line')),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.of(context).pop(false), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.of(context).pop(true), child: const Text('Start')),
        ],
      ),
    );
    if (start == true && mounted) await runTest(widget.device, test);
  }

  /// Speed over the floor from the floor sensor (fw 0.9.9+), arrows as seen from behind the drone.
  /// Floor 0 = it sees nothing (too dark, too plain, too close): no speed then, and no position hold.
  Widget _moving(double vx, double vy, double quality, bool holding) {
    final forward = '${vx < 0 ? '↓' : '↑'}${vx.abs().toStringAsFixed(2)}';
    final side = '${vy < 0 ? '←' : '→'}${vy.abs().toStringAsFixed(2)}';
    return Readout(
      label: '${holding ? 'Holding' : 'Moving'} · floor ${quality.toStringAsFixed(0)}',
      value: '$forward $side',
      unit: 'm/s',
      color: holding ? Hud.green : Hud.text,
    );
  }

  /// Front distance; 9999 or anything past 2 m means nothing in range.
  Widget _front(double? mm) {
    if (mm == null || mm <= 0 || mm >= 2000) return const Readout(label: 'Front', value: 'Clear');
    final color = mm < 400 ? Hud.red : (mm < 800 ? Hud.amber : Hud.text);
    return Readout(label: 'Front', value: (mm / 1000).toStringAsFixed(2), unit: 'm', color: color);
  }

  (String, Color) _status(String mode, bool killed, bool connected) {
    if (!connected) return ('No link', Hud.dim);
    if (killed) return ('Killed', Hud.red);
    return switch (mode) {
      'PARK' => ('Ready', Hud.green),
      'FLY' => ('Flying', Hud.cyan),
      'LAND' => ('Landing', Hud.amber),
      'FLIP' => ('Rolling', Hud.violet),
      'CAL' || 'INIT' => ('Calibrating', Hud.violet),
      'PREP' => ('Preparing', Hud.violet), // calibrating on the ground before a hop
      _ => (mode, Hud.text),
    };
  }
}
