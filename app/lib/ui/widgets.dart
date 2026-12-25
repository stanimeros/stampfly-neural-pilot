// Shared HUD widgets: background grid, panels, buttons, readouts.

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'theme.dart';

/// Plain background with a light square grid.
class HudBackground extends StatelessWidget {
  const HudBackground({super.key, required this.child});
  final Widget child;

  @override
  Widget build(BuildContext context) => CustomPaint(painter: _GridPainter(), child: child);
}

class _GridPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawRect(Offset.zero & size, Paint()..color = Hud.bg);
    final grid = Paint()
      ..color = Colors.white.withValues(alpha: 0.04)
      ..strokeWidth = 1;
    const step = 28.0;
    for (var x = 0.0; x < size.width; x += step) {
      canvas.drawLine(Offset(x, 0), Offset(x, size.height), grid);
    }
    for (var y = 0.0; y < size.height; y += step) {
      canvas.drawLine(Offset(0, y), Offset(size.width, y), grid);
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}

/// Flat rounded card.
class HudPanel extends StatelessWidget {
  const HudPanel({super.key, required this.child, this.padding = const EdgeInsets.all(14), this.accent = Hud.cyan});
  final Widget child;
  final EdgeInsets padding;
  final Color accent; // kept for callers; the card itself stays neutral

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: Hud.bgRaised,
        border: Border.all(color: Hud.line),
        borderRadius: BorderRadius.circular(16),
      ),
      child: child,
    );
  }
}

/// Small label over a big value.
class Readout extends StatelessWidget {
  const Readout({super.key, required this.label, required this.value, this.unit, this.color = Hud.text});
  final String label;
  final String value;
  final String? unit;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(label, style: Hud.label().copyWith(fontSize: 10)),
        const SizedBox(height: 2),
        Row(
          crossAxisAlignment: CrossAxisAlignment.baseline,
          textBaseline: TextBaseline.alphabetic,
          children: [
            Text(value, style: Hud.value(size: 15, color: color)),
            if (unit != null) ...[
              const SizedBox(width: 3),
              Text(unit!, style: Hud.label().copyWith(fontSize: 10)),
            ],
          ],
        ),
      ],
    );
  }
}

/// Flat tonal button.
class GlowButton extends StatefulWidget {
  const GlowButton({
    super.key,
    required this.label,
    required this.color,
    required this.onPressed,
    this.icon,
    this.height = 64,
  });
  final String label;
  final Color color;
  final VoidCallback? onPressed;
  final IconData? icon;
  final double height;

  @override
  State<GlowButton> createState() => _GlowButtonState();
}

class _GlowButtonState extends State<GlowButton> {
  bool _down = false;

  @override
  Widget build(BuildContext context) {
    final enabled = widget.onPressed != null;
    final c = enabled ? widget.color : Hud.dim;
    return GestureDetector(
      onTapDown: enabled ? (_) => setState(() => _down = true) : null,
      onTapCancel: () => setState(() => _down = false),
      onTapUp: enabled
          ? (_) {
              setState(() => _down = false);
              HapticFeedback.mediumImpact();
              widget.onPressed!();
            }
          : null,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 120),
        height: widget.height,
        decoration: BoxDecoration(
          color: c.withValues(alpha: !enabled ? 0.06 : (_down ? 0.3 : 0.16)),
          borderRadius: BorderRadius.circular(14),
        ),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            if (widget.icon != null) ...[Icon(widget.icon, color: c, size: 20), const SizedBox(width: 8)],
            Text(widget.label, style: TextStyle(color: c, fontSize: 16, fontWeight: FontWeight.w600)),
          ],
        ),
      ),
    );
  }
}

/// PID | Network: who flies the next take-off. Shows what the drone reports, not what was tapped.
class PilotSwitch extends StatelessWidget {
  const PilotSwitch({super.key, required this.network, required this.onChanged});
  final bool network;
  final ValueChanged<bool>? onChanged; // null: locked (flying)

  @override
  Widget build(BuildContext context) {
    Widget side(String label, bool value, Color color) {
      final selected = network == value;
      return Expanded(
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: onChanged == null || selected
              ? null
              : () {
                  HapticFeedback.selectionClick();
                  onChanged!(value);
                },
          child: Container(
            alignment: Alignment.center,
            decoration: BoxDecoration(
              color: selected ? color.withValues(alpha: 0.16) : null,
              borderRadius: BorderRadius.circular(12),
            ),
            child: Text(
              label,
              style: TextStyle(color: selected ? color : Hud.dim, fontSize: 14, fontWeight: FontWeight.w600),
            ),
          ),
        ),
      );
    }

    return Container(
      height: 40,
      decoration: BoxDecoration(
        color: Hud.bgRaised,
        border: Border.all(color: Hud.line),
        borderRadius: BorderRadius.circular(13),
      ),
      child: Row(children: [side('PID', false, Hud.green), side('Network', true, Hud.violet)]),
    );
  }
}

/// Full-width button that fires only after being held for [hold]. A fill sweeps across while holding.
class HoldButton extends StatefulWidget {
  const HoldButton({
    super.key,
    required this.label,
    required this.color,
    required this.onConfirmed,
    this.hold = const Duration(milliseconds: 500),
    this.height = 64,
  });
  final String label;
  final Color color;
  final VoidCallback? onConfirmed;
  final Duration hold;
  final double height;

  @override
  State<HoldButton> createState() => _HoldButtonState();
}

class _HoldButtonState extends State<HoldButton> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: widget.hold)
    ..addStatusListener((s) {
      if (s == AnimationStatus.completed) {
        HapticFeedback.heavyImpact();
        widget.onConfirmed?.call();
        _c.value = 0;
      }
    });

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final enabled = widget.onConfirmed != null;
    final c = enabled ? widget.color : Hud.dim;
    return GestureDetector(
      onTapDown: enabled
          ? (_) {
              HapticFeedback.selectionClick();
              _c.forward(from: 0);
            }
          : null,
      onTapUp: (_) => _c.reverse(),
      onTapCancel: () => _c.reverse(),
      child: AnimatedBuilder(
        animation: _c,
        builder: (context, _) {
          final p = _c.value;
          return Container(
            height: widget.height,
            clipBehavior: Clip.antiAlias,
            decoration: BoxDecoration(
              color: c.withValues(alpha: enabled ? 0.16 : 0.06),
              borderRadius: BorderRadius.circular(14),
            ),
            child: Stack(
              children: [
                FractionallySizedBox(
                  widthFactor: p,
                  heightFactor: 1,
                  child: ColoredBox(color: c.withValues(alpha: 0.4)),
                ),
                Center(
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(Icons.power_settings_new, color: c, size: 20),
                      const SizedBox(width: 8),
                      Text(widget.label, style: TextStyle(color: c, fontSize: 16, fontWeight: FontWeight.w600)),
                      const SizedBox(width: 8),
                      Text('hold', style: Hud.label(c.withValues(alpha: 0.7))),
                    ],
                  ),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}

/// Round drag pad. Reports the knob offset as x (right) and y (forward = up on screen), each -1..1.
/// Springs back to the centre and reports (0, 0) on release.
class DragPad extends StatefulWidget {
  const DragPad({super.key, required this.onChanged, this.enabled = true, this.size = 190});
  final void Function(double x, double y) onChanged;
  final bool enabled;
  final double size;

  @override
  State<DragPad> createState() => _DragPadState();
}

class _DragPadState extends State<DragPad> {
  Offset _knob = Offset.zero; // -1..1 in both axes, screen coordinates

  void _update(Offset local) {
    final r = widget.size / 2;
    var v = (local - Offset(r, r)) / r;
    if (v.distance > 1) v = v / v.distance;
    setState(() => _knob = v);
    widget.onChanged(v.dx, -v.dy);
  }

  void _release() {
    setState(() => _knob = Offset.zero);
    widget.onChanged(0, 0);
  }

  @override
  void didUpdateWidget(DragPad old) {
    super.didUpdateWidget(old);
    if (!widget.enabled && _knob != Offset.zero) {
      _knob = Offset.zero; // build follows, no setState needed
      widget.onChanged(0, 0);
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.enabled ? Hud.cyan : Hud.dim;
    return GestureDetector(
      onPanStart: widget.enabled
          ? (d) {
              HapticFeedback.selectionClick();
              _update(d.localPosition);
            }
          : null,
      onPanUpdate: widget.enabled ? (d) => _update(d.localPosition) : null,
      onPanEnd: (_) => _release(),
      onPanCancel: _release,
      child: CustomPaint(
        size: Size.square(widget.size),
        painter: _PadPainter(_knob, c),
      ),
    );
  }
}

class _PadPainter extends CustomPainter {
  _PadPainter(this.knob, this.color);
  final Offset knob;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero);
    final r = size.shortestSide / 2;
    canvas.drawCircle(c, r, Paint()..color = Hud.bgRaised);
    canvas.drawCircle(
      c,
      r - 0.5,
      Paint()
        ..color = Hud.line
        ..style = PaintingStyle.stroke,
    );
    canvas.drawCircle(c, 4, Paint()..color = color.withValues(alpha: 0.3));
    canvas.drawCircle(c + knob * (r - 30), 26, Paint()..color = color.withValues(alpha: 0.85));
  }

  @override
  bool shouldRepaint(covariant _PadPainter old) => old.knob != knob || old.color != color;
}

/// Button that is "on" only while pressed (for climb / descend).
class PressButton extends StatefulWidget {
  const PressButton({super.key, required this.icon, required this.onChanged, this.enabled = true});
  final IconData icon;
  final ValueChanged<bool> onChanged;
  final bool enabled;

  @override
  State<PressButton> createState() => _PressButtonState();
}

class _PressButtonState extends State<PressButton> {
  bool _down = false;

  void _set(bool v) {
    if (_down == v) return;
    if (v) HapticFeedback.selectionClick();
    setState(() => _down = v);
    widget.onChanged(v);
  }

  @override
  void didUpdateWidget(PressButton old) {
    super.didUpdateWidget(old);
    if (!widget.enabled && _down) {
      _down = false; // build follows, no setState needed
      widget.onChanged(false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.enabled ? Hud.cyan : Hud.dim;
    return Listener(
      onPointerDown: widget.enabled ? (_) => _set(true) : null,
      onPointerUp: (_) => _set(false),
      onPointerCancel: (_) => _set(false),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 100),
        width: 72,
        height: 84,
        decoration: BoxDecoration(
          color: _down ? c.withValues(alpha: 0.3) : Hud.bgRaised,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: Hud.line),
        ),
        child: Icon(widget.icon, color: c, size: 32),
      ),
    );
  }
}

/// Radar sweep with a caption. Used while scanning and while connecting.
class RadarLoader extends StatefulWidget {
  const RadarLoader({super.key, required this.label, this.color = Hud.cyan, this.size = 140});
  final String label;
  final Color color;
  final double size;

  @override
  State<RadarLoader> createState() => _RadarLoaderState();
}

class _RadarLoaderState extends State<RadarLoader> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 1800))
    ..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        RepaintBoundary(
          child: CustomPaint(
            size: Size.square(widget.size),
            painter: _RadarPainter(_c, widget.color),
          ),
        ),
        const SizedBox(height: 20),
        FadeTransition(
          opacity: Tween(begin: 0.4, end: 1.0).animate(CurvedAnimation(parent: _c, curve: const _Pulse())),
          child: Text(widget.label.toUpperCase(), style: Hud.label(widget.color).copyWith(letterSpacing: 2)),
        ),
      ],
    );
  }
}

/// 0 → 1 → 0 over one cycle.
class _Pulse extends Curve {
  const _Pulse();
  @override
  double transformInternal(double t) => 1 - (2 * t - 1).abs();
}

class _RadarPainter extends CustomPainter {
  _RadarPainter(this.anim, this.color) : super(repaint: anim);
  final Animation<double> anim;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero);
    final r = size.shortestSide / 2;
    final t = anim.value;
    final stroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;

    // Static rings and crosshair
    for (final f in [1.0, 0.66, 0.33]) {
      canvas.drawCircle(c, r * f, stroke..color = color.withValues(alpha: 0.18));
    }
    canvas.drawLine(c.translate(-r, 0), c.translate(r, 0), stroke..color = color.withValues(alpha: 0.12));
    canvas.drawLine(c.translate(0, -r), c.translate(0, r), stroke);

    // Expanding ping
    canvas.drawCircle(c, r * t, stroke..color = color.withValues(alpha: 0.5 * (1 - t))..strokeWidth = 2);

    // Rotating sweep with a fading tail
    final angle = 2 * 3.141592653589793 * t;
    final rect = Rect.fromCircle(center: c, radius: r);
    canvas.drawCircle(
      c,
      r,
      Paint()
        ..shader = SweepGradient(
          colors: [color.withValues(alpha: 0), color.withValues(alpha: 0.35)],
          stops: const [0.75, 1.0],
          transform: GradientRotation(angle - 3.141592653589793 / 2),
        ).createShader(rect),
    );
    final tip = c + Offset.fromDirection(angle - 3.141592653589793 / 2, r);
    canvas.drawLine(c, tip, Paint()..color = color..strokeWidth = 2..strokeCap = StrokeCap.round);
    canvas.drawCircle(c, 3, Paint()..color = color);
  }

  @override
  bool shouldRepaint(covariant _RadarPainter old) => old.color != color;
}

/// Page route that fades in with a slight zoom.
class HudRoute<T> extends PageRouteBuilder<T> {
  HudRoute({required WidgetBuilder builder})
      : super(
          transitionDuration: const Duration(milliseconds: 350),
          reverseTransitionDuration: const Duration(milliseconds: 250),
          pageBuilder: (context, _, _) => builder(context),
          transitionsBuilder: (context, anim, _, child) {
            final a = CurvedAnimation(parent: anim, curve: Curves.easeOutCubic, reverseCurve: Curves.easeInCubic);
            return FadeTransition(
              opacity: a,
              child: ScaleTransition(scale: Tween(begin: 0.96, end: 1.0).animate(a), child: child),
            );
          },
        );
}
