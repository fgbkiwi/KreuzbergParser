#!/usr/bin/env python3
"""Minimal GTK splash window for KreuzbergParser (.deb / Linux desktop).

Run with system Python (``/usr/bin/python3`` + ``python3-gi``), not the
bundled venv — the venv may lack PyGObject.

Usage:
    python3 splash.py --image /path/to/kiwi_down.gif [--title KreuzbergParser]
                      [--message "Iniciando…"] [--ready-file /tmp/ready]

Exits when the ready-file appears, on SIGTERM/SIGINT, or when the window
is closed.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys


# Same display width as the Windows early splash (utils/early_splash.py).
_DISPLAY_WIDTH = 440


def _add_image(box, image_path, GLib, Gtk, GdkPixbuf) -> None:
    """Pack the splash image into ``box``, animating GIFs frame by frame.

    GdkPixbuf cannot scale a PixbufAnimation directly, so each frame is
    scaled as it is shown.
    """
    anim = GdkPixbuf.PixbufAnimation.new_from_file(image_path)
    src_w, src_h = anim.get_width(), anim.get_height()
    scale = min(1.0, _DISPLAY_WIDTH / src_w) if src_w > 0 else 1.0
    disp_w = max(1, int(src_w * scale))
    disp_h = max(1, int(src_h * scale))

    def _scaled(pixbuf):
        if scale == 1.0:
            return pixbuf
        return pixbuf.scale_simple(disp_w, disp_h, GdkPixbuf.InterpType.BILINEAR)

    if anim.is_static_image():
        image = Gtk.Image.new_from_pixbuf(_scaled(anim.get_static_image()))
        box.pack_start(image, False, False, 0)
        return

    frames = anim.get_iter(None)
    image = Gtk.Image.new_from_pixbuf(_scaled(frames.get_pixbuf()))
    box.pack_start(image, False, False, 0)

    def _next_frame() -> bool:
        frames.advance(None)
        image.set_from_pixbuf(_scaled(frames.get_pixbuf()))
        delay = frames.get_delay_time()
        if delay >= 0:
            GLib.timeout_add(max(20, delay), _next_frame)
        return False

    delay = frames.get_delay_time()
    if delay >= 0:
        GLib.timeout_add(max(20, delay), _next_frame)


def main() -> int:
    parser = argparse.ArgumentParser(description="KreuzbergParser startup splash")
    parser.add_argument("--image", required=True, help="Path to splash image (animated GIF or PNG)")
    parser.add_argument("--title", default="KreuzbergParser")
    parser.add_argument("--message", default="Iniciando…")
    parser.add_argument(
        "--ready-file",
        default="",
        help="Exit when this path exists (created by the main process)",
    )
    args = parser.parse_args()

    try:
        import gi

        gi.require_version("Gtk", "3.0")
        gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import GLib, Gtk, GdkPixbuf  # type: ignore
    except Exception as exc:
        sys.stderr.write(f"splash: GTK unavailable: {exc}\n")
        return 1

    image_path = os.path.abspath(args.image)
    if not os.path.isfile(image_path):
        sys.stderr.write(f"splash: image not found: {image_path}\n")
        return 1

    win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
    win.set_title(args.title)
    win.set_decorated(False)
    win.set_resizable(False)
    win.set_keep_above(True)
    win.set_position(Gtk.WindowPosition.CENTER)
    win.set_border_width(24)

    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
    win.add(box)

    try:
        _add_image(box, image_path, GLib, Gtk, GdkPixbuf)
    except Exception:
        # Still show text if the image fails to load.
        pass

    label = Gtk.Label(label=args.message)
    label.set_justify(Gtk.Justification.CENTER)
    box.pack_start(label, False, False, 0)

    win.connect("delete-event", Gtk.main_quit)
    win.show_all()

    ready = (args.ready_file or "").strip()

    def _poll_ready() -> bool:
        if ready and os.path.exists(ready):
            Gtk.main_quit()
            return False
        return True

    if ready:
        GLib.timeout_add(100, _poll_ready)

    def _on_signal(_signum, _frame) -> None:
        GLib.idle_add(Gtk.main_quit)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        Gtk.main()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
