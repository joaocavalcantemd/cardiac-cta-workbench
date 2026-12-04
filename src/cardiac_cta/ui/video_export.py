"""Save the 4D cine as a video (MP4 / H.264 or AVI / Motion-JPEG): one view or all four quadrants.

Frames are taken from the screen rendering, so the video shows exactly what the views show (masks, crosshair,
window / level, zoom). The 3D view is read from its OpenGL render window. Patient identifiers are not drawn in the
views, so none end up in the video. Encoding uses the ffmpeg executable bundled with imageio-ffmpeg; the video is
written only to the file the user chooses.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QSpinBox,
    QWidget,
)

from cardiac_cta.logging_config import get_logger

log = get_logger(__name__)

MIN_SECONDS = 6.0  # short cycles are repeated so the video lasts at least this long


def _physical(w: QWidget) -> tuple[float, int, int]:
    dpr = w.devicePixelRatioF() or 1.0
    return dpr, round(w.width() * dpr), round(w.height() * dpr)


def grab_widget(w: QWidget) -> QImage:
    """Screen image of a view in physical pixels (full resolution with Windows display scaling).

    The 3D view is read from its render window, because grab() cannot see OpenGL."""
    snap = getattr(w, "snapshot", None)
    img = snap() if callable(snap) else None
    if img is None:
        img = w.grab().toImage()
    img.setDevicePixelRatio(1.0)  # otherwise QPainter draws it 1/dpr too small
    _dpr, pw, ph = _physical(w)
    if (img.width(), img.height()) != (pw, ph):
        img = img.scaled(pw, ph, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    return img


def grab_quadrants(host: QWidget, widgets: list[QWidget]) -> QImage:
    dpr, pw, ph = _physical(host)
    out = QImage(pw, ph, QImage.Format_RGB32)
    out.fill(QColor(0, 0, 0))
    p = QPainter(out)
    for w in widgets:
        if not w.isVisible():
            continue
        img = grab_widget(w)
        tl = w.mapTo(host, QPoint(0, 0))
        p.drawImage(QPoint(round(tl.x() * dpr), round(tl.y() * dpr)), img)
    p.end()
    return out


def is_blank(img: QImage) -> bool:
    """True when a captured frame has no image content (all one dark colour)."""
    small = img.scaled(64, 64).convertToFormat(QImage.Format_Grayscale8)
    arr = np.frombuffer(small.constBits(), np.uint8, count=small.bytesPerLine() * 64).reshape(64, -1)[:, :64]
    return int(arr.max()) - int(arr.min()) < 8


def settle(ms: int = 400) -> None:
    """Let deferred repaints and the 3D rendering finish (e.g. right after the cine replaced the volume)."""
    import time as _t

    end = _t.monotonic() + ms / 1000
    while _t.monotonic() < end:
        QApplication.processEvents()
        _t.sleep(0.02)


def qimage_rgb(img: QImage, size: tuple[int, int]) -> bytes:
    """RGB24 bytes of ``img`` at exactly ``size`` (even width / height for the encoder)."""
    img = img.convertToFormat(QImage.Format_RGB888)
    if (img.width(), img.height()) != size:
        img = img.scaled(size[0], size[1], Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8, count=img.bytesPerLine() * img.height()).reshape(img.height(), img.bytesPerLine())
    return np.ascontiguousarray(arr[:, : size[0] * 3]).tobytes()


def encoder(path: Path, size: tuple[int, int], fps: float):
    import imageio_ffmpeg

    if path.suffix.lower() == ".avi":
        kw = dict(codec="mjpeg", pix_fmt_out="yuvj420p", output_params=["-q:v", "2"])
    else:
        kw = dict(codec="libx264", pix_fmt_out="yuv420p", quality=8, output_params=["-movflags", "+faststart"])
    gen = imageio_ffmpeg.write_frames(str(path), size, fps=fps, pix_fmt_in="rgb24", macro_block_size=2,
                                      ffmpeg_log_level="error", **kw)
    gen.send(None)
    return gen


def export_cine_video(panel, path: Path, grab, fps: float, parent: QWidget | None = None,
                      cycles: int | None = None) -> int:
    """Step through the cine frames (``panel`` is the 4D panel), grab each with ``grab()`` and encode.

    Returns the number of frames written."""
    cine = panel.cine
    n = len(cine.frames)
    cycles = cycles or max(1, math.ceil(MIN_SECONDS * fps / n))
    total = n * cycles
    was_playing = panel.cine_timer.isActive()
    panel.stop_cine()
    start = panel._cine_pos
    panel.show_cine_frame(0)
    first = None
    for wait in (300, 800, 1500):  # the first frame after a page switch / new cine can still be unpainted
        settle(wait)
        first = grab()
        if not is_blank(first):
            break
    else:
        panel.show_cine_frame(start)
        raise RuntimeError("The views could not be captured (the image came out blank). Make sure the Viewer page "
                           "is shown with the views visible, then try again.")
    size = (first.width() // 2 * 2, first.height() // 2 * 2)
    prog = QProgressDialog("Writing video…", "Cancel", 0, total, parent)
    prog.setWindowModality(Qt.WindowModal)
    prog.setMinimumDuration(300)
    gen = encoder(path, size, fps)
    written = 0
    try:
        for k in range(total):
            if prog.wasCanceled():
                break
            if k:
                panel.show_cine_frame(k % n)
                QApplication.processEvents()
                img = grab()
            else:
                img = first
            gen.send(qimage_rgb(img, size))
            written += 1
            prog.setValue(k + 1)
    finally:
        gen.close()
        prog.close()
        panel.show_cine_frame(start)
        if was_playing:
            panel._start_playing()
    if written < total:
        Path(path).unlink(missing_ok=True)
        return 0
    log.info("Cine video written: %d frames, %dx%d, %.1f fps", written, size[0], size[1], fps)
    return written


VIEW_CHOICES = (("All 4 views together", "all"), ("Axial", "axial"), ("Sagittal", "sagittal"),
                ("Coronal", "coronal"), ("3D", "3d"))


class VideoDialog(QDialog):
    """What to record (one view or all four), format, speed and length."""

    def __init__(self, parent, fps: int) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save cine video")
        form = QFormLayout(self)
        self.view = QComboBox()
        for text, key in VIEW_CHOICES:
            self.view.addItem(text, key)
        form.addRow("Record:", self.view)
        self.fmt = QComboBox()
        self.fmt.addItem("MP4 (H.264)", ".mp4")
        self.fmt.addItem("AVI (Motion-JPEG)", ".avi")
        form.addRow("Format:", self.fmt)
        self.fps = QSpinBox()
        self.fps.setRange(1, 30)
        self.fps.setValue(fps)
        self.fps.setSuffix(" phases / s")
        form.addRow("Speed:", self.fps)
        self.loops = QSpinBox()
        self.loops.setRange(0, 20)
        self.loops.setValue(0)
        self.loops.setSpecialValueText(f"automatic (at least {MIN_SECONDS:g} s)")
        self.loops.setSuffix(" cardiac cycles")
        form.addRow("Length:", self.loops)
        note = QLabel("<small>The video shows the views as on screen (masks, crosshair, zoom). "
                      "No patient identifiers are drawn in the views.</small>")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


def save_video_dialog(host, which: str | None = None) -> None:
    """Top-bar *Save video…*: choose the view(s), format, speed and length, then the file."""
    panel = host.fourd
    if len(panel._cine_items()) < 2:
        QMessageBox.information(host, "Save video", "A video needs a segmented multiphase series: open it in the 4D tab "
                                                    "(Open as 4D) first.")
        return
    dlg = VideoDialog(host, panel.fps_spin.value())
    if which:
        dlg.view.setCurrentIndex(max(0, dlg.view.findData(which)))
    if dlg.exec() != QDialog.Accepted:
        return
    which = dlg.view.currentData()
    ext = dlg.fmt.currentData()
    fps = float(dlg.fps.value())
    loops = dlg.loops.value()
    label = {"all": "all four views", "3d": "3D view"}.get(which, f"{which} view")
    start = str(Path(str(host.settings.value("video_dir", str(Path.home())))) / f"cine_{which}{ext}")
    path, _ = QFileDialog.getSaveFileName(host, f"Save cine video of the {label}", start,
                                          "MP4 video (*.mp4)" if ext == ".mp4" else "AVI video (*.avi)")
    if not path:
        return
    path = Path(path)
    if path.suffix.lower() != ext:
        path = path.with_suffix(ext)
    host.settings.setValue("video_dir", str(path.parent))

    def run():
        if which == "all":
            widgets = [*host.views.values(), host.view3d]
            grab = lambda: grab_quadrants(host.view_grid_host, widgets)  # noqa: E731
        else:
            w = host.view3d if which == "3d" else host.views[which]
            grab = lambda: grab_widget(w)  # noqa: E731
        try:
            n = export_cine_video(panel, path, grab, fps, host, cycles=loops or None)
        except Exception as exc:  # noqa: BLE001
            log.exception("Video export failed")
            QMessageBox.critical(host, "Save video", f"The video could not be written:\n{exc}")
            return
        if n:
            host._status(f"Saved {label} video ({n} frames, {fps:g} fps): {path}", busy=False)

    panel.ensure_cine(run)
