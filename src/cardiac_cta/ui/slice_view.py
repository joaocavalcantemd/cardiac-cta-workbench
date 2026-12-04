"""One MPR view drawn with QPainter, supporting double-oblique planes.

Every screen pixel is mapped to an LPS patient coordinate on the view's
plane (through the shared crosshair point, orientation from the shared
basis) and the CT is sampled there with trilinear interpolation (labels with
nearest neighbour). In the initial orientation this is exactly the axial,
coronal and sagittal plane of the volume.

Mouse
  left drag up/down ...... scroll through slices (drag on the image, away from the crosshair)
  left click ............. move the crosshair to that point (all views follow)
  drag the crosshair ..... grab the centre or a line to move the crosshair
  drag a round handle .... rotate the crosshair; the other two planes rotate
                           about this view's normal (this view does not rotate)
  right drag ............. window (horizontal) / level (vertical)
  hold the wheel button
  down and drag .......... zoom all three views together, about the crosshair (drag up = zoom in)
  Ctrl+left drag ......... pan (Ctrl+wheel-button drag also pans)
  wheel roll, Up / Down .. scroll along the plane normal
  landmark edit mode ..... drag points; Shift+click adds to the selected landmark
Keys: R resets zoom/pan, O resets the crosshair orientation.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget
from scipy import ndimage

from cardiac_cta.geometry.coords import lps_to_ras
from cardiac_cta.geometry.mpr import apply_window
from cardiac_cta.labels import BY_CODE, lut_rgba
from cardiac_cta.landmarks.model import STATUS_PROPOSED, STATUS_VALIDATED
from cardiac_cta.ui.viewer_state import PLANES, ViewerState

ZOOM_PX_PER_E = 150.0  # wheel-button drag: 150 px up multiplies the zoom by e (about 2.7x)

PLANE_COLORS = {"axial": QColor(255, 215, 0), "coronal": QColor(80, 200, 120), "sagittal": QColor(80, 160, 255)}
LANDMARK_COLORS = {STATUS_PROPOSED: QColor(255, 170, 0), STATUS_VALIDATED: QColor(0, 230, 120)}
DEFAULT_LANDMARK_COLOR = QColor(255, 90, 220)
MAX_RENDER_PIXELS = 900  # longest side sampled; larger widgets are upscaled smoothly
HANDLE_RADIUS = 6
CLICK_SLOP_PX = 4  # movement below this is a click, not a drag
SCROLL_PX_PER_SLICE = 4  # vertical drag distance per slice
LINE_GRAB_PX = 6  # distance from a crosshair line that grabs it
HANDLE_FRACTION = 0.36  # handle distance from the crosshair centre, fraction of the shorter widget side


def direction_letters(vec: np.ndarray) -> str:
    """Anatomical label of an LPS direction, e.g. 'L', 'AS' for oblique directions."""
    names = (("L", "R"), ("P", "A"), ("S", "I"))
    comps = sorted(((abs(c), names[i][0] if c > 0 else names[i][1]) for i, c in enumerate(vec)), reverse=True)
    letters = [comps[0][1]] + [n for mag, n in comps[1:] if mag > 0.35]
    return "".join(letters)


class SliceView(QWidget):
    landmarkEdited = Signal()

    def __init__(self, plane: str, state: ViewerState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plane = plane
        self.state = state
        self.pan = QPointF(0, 0)
        self._drag_mode: str | None = None
        self._drag_start = QPointF()
        self._drag_wl = (0.0, 0.0)
        self._drag_pan = QPointF()
        self._drag_zoom = 1.0
        self._drag_point: tuple[object, int] | None = None
        self._rot_angle = 0.0
        self._scroll_done = 0
        self._lut = np.array(lut_rgba(255), dtype=np.uint8)
        self._buffer: np.ndarray | None = None
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        for sig in (
            state.cursorChanged,
            state.windowChanged,
            state.overlayChanged,
            state.landmarksChanged,
            state.orientationChanged,
        ):
            sig.connect(self.update)
        state.volumeChanged.connect(self.reset_view)
        state.zoomChanged.connect(self._zoom_changed)
        state.panReset.connect(self._pan_reset)

    # Plane geometry --------------------------------------------------------------------------
    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.state.basis(self.plane)

    def plane_origin(self) -> np.ndarray:
        """Projection of the volume centre onto this view's plane (stable under in-plane cursor moves)."""
        _, _, n = self.basis()
        c = self.state.volume_center()
        return c - float((c - self.state.cursor_lps) @ n) * n

    def _scale(self) -> float:
        """Widget pixels per millimetre."""
        u, v, _ = self.basis()
        lo, hi = self.state.volume_bounds()
        ext = hi - lo + self.state.grid.spacing
        ext_u = float(np.abs(u) @ ext)
        ext_v = float(np.abs(v) @ ext)
        fit = min(self.width() / max(ext_u, 1e-6), self.height() / max(ext_v, 1e-6))
        return fit * self.state.zoom

    def _screen_centre(self) -> QPointF:
        return QPointF(self.width() / 2 + self.pan.x(), self.height() / 2 + self.pan.y())

    def lps_to_widget(self, lps) -> QPointF:
        u, v, _ = self.basis()
        rel = np.asarray(lps, dtype=float) - self.plane_origin()
        s = self._scale()
        c = self._screen_centre()
        return QPointF(c.x() + float(rel @ u) * s, c.y() + float(rel @ v) * s)

    def widget_to_lps(self, pos: QPointF) -> np.ndarray:
        u, v, _ = self.basis()
        s = self._scale()
        c = self._screen_centre()
        a = (pos.x() - c.x()) / s
        b = (pos.y() - c.y()) / s
        return self.plane_origin() + a * u + b * v

    def distance_to_plane_mm(self, lps) -> float:
        _, _, n = self.basis()
        return float(abs((np.asarray(lps) - self.state.cursor_lps) @ n))

    # View control ----------------------------------------------------------------------------
    @property
    def zoom(self) -> float:
        return self.state.zoom

    def reset_view(self) -> None:
        """Zoom 1 and no pan in all three views (zoom is shared)."""
        self.state.reset_zoom_pan()

    def _pan_reset(self) -> None:
        self.pan = QPointF(0, 0)
        self.update()

    def _zoom_changed(self, old: float, new: float) -> None:
        """Keep the crosshair at the same screen position while the shared zoom changes."""
        if self.state.grid is None or old <= 0:
            self.update()
            return
        c = self._screen_centre()
        p_new = self.lps_to_widget(self.state.cursor_lps)  # already at the new zoom
        # position the crosshair had at the old zoom: centre + (p_new - centre) * old / new
        p_old = QPointF(c.x() + (p_new.x() - c.x()) * old / new, c.y() + (p_new.y() - c.y()) * old / new)
        self.pan = self.pan + (p_old - p_new)
        self.update()

    def scroll(self, steps: int) -> None:
        # Wheel up moves toward superior (axial), anterior (coronal) and patient left (sagittal).
        sign = {"axial": 1, "coronal": -1, "sagittal": -1}[self.plane]
        self.state.step_slice(self.plane, sign * steps)

    def slice_label(self) -> str:
        if self.state.is_standard(self.plane):
            axis = {"axial": 2, "coronal": 1, "sagittal": 0}[self.plane]
            idx = self.state.cursor_index()[axis]
            return f"{idx + 1}/{self.state.grid.size[axis]}"
        return "oblique"

    # Sampling --------------------------------------------------------------------------------
    def _sample_grid(self) -> tuple[np.ndarray, int, int]:
        """LPS coordinates of the render raster (h, w, 3) and its size."""
        w, h = max(self.width(), 1), max(self.height(), 1)
        f = max(1.0, max(w, h) / MAX_RENDER_PIXELS)
        rw, rh = int(math.ceil(w / f)), int(math.ceil(h / f))
        u, v, _ = self.basis()
        s = self._scale()
        c = self._screen_centre()
        xs = ((np.arange(rw) + 0.5) * (w / rw) - c.x()) / s
        ys = ((np.arange(rh) + 0.5) * (h / rh) - c.y()) / s
        o = self.plane_origin()
        pts = o[None, None, :] + xs[None, :, None] * u[None, None, :] + ys[:, None, None] * v[None, None, :]
        return pts, rw, rh

    def _indices(self, pts: np.ndarray) -> np.ndarray:
        cont = (pts - self.state.grid.origin) / self.state.grid.spacing  # (h, w, 3) as i, j, k
        return np.stack([cont[..., 2], cont[..., 1], cont[..., 0]])  # k, j, i for map_coordinates

    def render_image(self) -> QImage:
        pts, rw, rh = self._sample_grid()
        idx = self._indices(pts)
        hu = ndimage.map_coordinates(self.state.volume, idx, order=1, mode="constant", cval=-3024.0, prefilter=False)
        grey = apply_window(hu, self.state.window_center, self.state.window_width)
        outside = hu <= -3000
        rgba = np.empty((rh, rw, 4), dtype=np.uint8)
        rgba[..., 0] = grey
        rgba[..., 1] = grey
        rgba[..., 2] = grey
        rgba[..., 3] = 255
        rgba[outside, :3] = (8, 10, 14)
        labels = self.state.labels
        if labels is not None and self.state.visible_codes and (self.state.opacity > 0 or self.state.outline):
            lab = ndimage.map_coordinates(labels, idx, order=0, mode="constant", cval=0, prefilter=False).astype(np.uint8)
            visible = np.zeros(256, dtype=bool)
            visible[list(self.state.visible_codes)] = True
            mask = visible[lab]
            alpha = self.state.opacity
            if self.state.outline:
                eroded = ndimage.grey_erosion(lab, size=(3, 3))
                dilated = ndimage.grey_dilation(lab, size=(3, 3))
                mask &= (eroded != lab) | (dilated != lab)
                alpha = 1.0
            if mask.any():
                colors = self._lut[lab][..., :3].astype(np.float32)
                base = rgba[..., :3].astype(np.float32)
                blended = base * (1 - alpha) + colors * alpha
                rgba[..., :3][mask] = blended[mask].astype(np.uint8)
        self._buffer = np.ascontiguousarray(rgba)
        return QImage(self._buffer.data, rw, rh, 4 * rw, QImage.Format_RGBA8888)

    # Painting --------------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(8, 10, 14))
        if self.state.volume is None or self.state.grid is None:
            painter.setPen(QColor(150, 150, 160))
            painter.drawText(self.rect(), Qt.AlignCenter, f"{self.plane.capitalize()}\nNo series loaded")
            painter.end()
            return
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawImage(self.rect(), self.render_image())
        painter.setRenderHint(QPainter.Antialiasing, True)
        self._draw_crosshair(painter)
        self._draw_landmarks(painter)
        self._draw_annotations(painter)
        painter.end()

    def crosshair_lines(self) -> list[tuple[str, np.ndarray]]:
        """(other plane, unit screen direction) of each crosshair line in this view."""
        u, v, n = self.basis()
        out = []
        for q in PLANES:
            if q == self.plane:
                continue
            d = np.cross(n, self.state.normal(q))
            d2 = np.array([d @ u, d @ v])
            norm = np.linalg.norm(d2)
            if norm > 1e-6:
                out.append((q, d2 / norm))
        return out

    def handle_positions(self) -> list[tuple[str, QPointF]]:
        c = self.lps_to_widget(self.state.cursor_lps)
        r = HANDLE_FRACTION * min(self.width(), self.height())
        out = []
        for q, d in self.crosshair_lines():
            for sgn in (1, -1):
                out.append((q, QPointF(c.x() + sgn * d[0] * r, c.y() + sgn * d[1] * r)))
        return out

    def _draw_crosshair(self, painter: QPainter) -> None:
        c = self.lps_to_widget(self.state.cursor_lps)
        big = 4 * max(self.width(), self.height())
        gap = 14
        for q, d in self.crosshair_lines():
            pen = QPen(PLANE_COLORS[q], 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            dx, dy = d[0], d[1]
            painter.drawLine(QPointF(c.x() + dx * gap, c.y() + dy * gap), QPointF(c.x() + dx * big, c.y() + dy * big))
            painter.drawLine(QPointF(c.x() - dx * gap, c.y() - dy * gap), QPointF(c.x() - dx * big, c.y() - dy * big))
        for q, pos in self.handle_positions():
            painter.setPen(QPen(QColor(255, 255, 255), 1.5))
            painter.setBrush(PLANE_COLORS[q])
            painter.drawEllipse(pos, HANDLE_RADIUS, HANDLE_RADIUS)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(PLANE_COLORS[self.plane], 2))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def _near_mm(self) -> float:
        return max(1.5, 1.5 * self.state.slice_step_mm(self.plane))

    def _draw_landmarks(self, painter: QPainter) -> None:
        if not self.state.landmarks:
            return
        _, _, nv = self.basis()
        near = self._near_mm()
        font = QFont(self.font())
        font.setPointSizeF(8)
        painter.setFont(font)
        for lm in self.state.landmarks:
            color = LANDMARK_COLORS.get(lm.status, DEFAULT_LANDMARK_COLOR)
            active = lm is self.state.active_landmark
            plane = lm.plane()
            if plane is not None:
                # Intersection of the landmark plane with this view, limited to the annulus/ostium extent.
                nl = plane.normal
                q = plane.point - float((plane.point - self.state.cursor_lps) @ nv) * nv  # centroid projected
                m = nl - float(nl @ nv) * nv
                mm = float(m @ m)
                d = np.cross(nv, nl)
                if mm > 1e-6 and np.linalg.norm(d) > 1e-6:
                    m_hat = m / math.sqrt(mm)
                    t = -float(nl @ (q - plane.point)) / float(nl @ m_hat)
                    foot = q + t * m_hat
                    d /= np.linalg.norm(d)
                    dist = float(np.linalg.norm(foot - plane.point))
                    r = plane.radius * 1.1
                    if dist < r:
                        half = math.sqrt(r * r - dist * dist)
                        pen = QPen(color, 2.5 if active else 1.5, Qt.DashLine)
                        pen.setCosmetic(True)
                        painter.setPen(pen)
                        painter.drawLine(self.lps_to_widget(foot - half * d), self.lps_to_widget(foot + half * d))
            for idx, p in enumerate(lm.points_lps):
                dist = self.distance_to_plane_mm(p)
                if dist > max(near, 6.0):
                    continue
                pos = self.lps_to_widget(p)
                faded = dist > near
                col = QColor(color)
                if faded:
                    col.setAlpha(90)
                painter.setPen(QPen(col, 2 if active else 1))
                painter.setBrush(col if not faded else Qt.NoBrush)
                radius = 5 if active else 4
                painter.drawEllipse(pos, radius, radius)
                if active and not faded:
                    painter.drawText(pos + QPointF(6, -6), str(idx + 1))
            painter.setBrush(Qt.NoBrush)

    def _draw_annotations(self, painter: QPainter) -> None:
        st = self.state
        font = QFont(self.font())
        font.setPointSizeF(9)
        painter.setFont(font)
        painter.setPen(QColor(230, 230, 235))
        u, v, n = self.basis()
        ras = lps_to_ras(st.cursor_lps)
        lines_tl = [f"{self.plane.upper()}  {self.slice_label()}"]
        if st.is_standard(self.plane):
            coord = {"axial": ("z (S+)", 2), "coronal": ("y (A+)", 1), "sagittal": ("x (R+)", 0)}[self.plane]
            lines_tl.append(f"{coord[0]} = {ras[coord[1]]:.1f} mm")
        else:
            nr = lps_to_ras(n)
            lines_tl.append(f"normal RAS ({nr[0]:+.2f}, {nr[1]:+.2f}, {nr[2]:+.2f})")
        y = 16
        for line in lines_tl:
            painter.drawText(8, y, line)
            y += 15
        lines_bl = [f"W {st.window_width:.0f}  L {st.window_center:.0f}", f"zoom {self.zoom:.2f}x"]
        y = self.height() - 8 - 15 * (len(lines_bl) - 1)
        for line in lines_bl:
            painter.drawText(8, y, line)
            y += 15
        hu = st.value_at_cursor()
        code = st.label_at_cursor()
        lines_br = [f"RAS {ras[0]:.1f}, {ras[1]:.1f}, {ras[2]:.1f} mm"]
        if hu is not None:
            lines_br.append(f"{hu:.0f} HU" + (f"  {BY_CODE[code].key}" if code in BY_CODE else ""))
        y = self.height() - 8 - 15 * (len(lines_br) - 1)
        for line in lines_br:
            w = painter.fontMetrics().horizontalAdvance(line)
            painter.drawText(self.width() - w - 8, y, line)
            y += 15
        if st.grid is not None and not st.grid.exact:
            painter.setPen(QColor(255, 190, 80))
            painter.drawText(8, 48, "oblique acquisition: resampled for display")
        bold = QFont(self.font())
        bold.setPointSizeF(12)
        bold.setBold(True)
        painter.setFont(bold)
        painter.setPen(QColor(255, 210, 90))
        fm = painter.fontMetrics()
        cx, cy = self.width() / 2, self.height() / 2
        left, right, top, bottom = direction_letters(-u), direction_letters(u), direction_letters(-v), direction_letters(v)
        painter.drawText(QPointF(6, cy + fm.ascent() / 2), left)
        painter.drawText(QPointF(self.width() - fm.horizontalAdvance(right) - 6, cy + fm.ascent() / 2), right)
        painter.drawText(QPointF(cx - fm.horizontalAdvance(top) / 2, fm.ascent() + 34), top)
        painter.drawText(QPointF(cx - fm.horizontalAdvance(bottom) / 2, self.height() - 26), bottom)

    # Interaction -----------------------------------------------------------------------------
    def _handle_at(self, pos: QPointF) -> str | None:
        for q, hp in self.handle_positions():
            if math.hypot(hp.x() - pos.x(), hp.y() - pos.y()) <= HANDLE_RADIUS + 4:
                return q
        return None

    def _near_crosshair(self, pos: QPointF) -> bool:
        """True on the crosshair centre or within LINE_GRAB_PX of one of its lines."""
        c = self.lps_to_widget(self.state.cursor_lps)
        rx, ry = pos.x() - c.x(), pos.y() - c.y()
        if math.hypot(rx, ry) <= 14:
            return True
        for _q, d in self.crosshair_lines():
            if abs(rx * d[1] - ry * d[0]) <= LINE_GRAB_PX:
                return True
        return False

    def _pick_landmark_point(self, pos: QPointF):
        near = self._near_mm()
        best, best_d = None, 9.0
        candidates = [self.state.active_landmark] if self.state.active_landmark else self.state.landmarks
        for lm in candidates:
            for idx, p in enumerate(lm.points_lps):
                if self.distance_to_plane_mm(p) > near:
                    continue
                w = self.lps_to_widget(p)
                d = math.hypot(w.x() - pos.x(), w.y() - pos.y())
                if d < best_d:
                    best, best_d = (lm, idx), d
        return best

    def _angle_from_cursor(self, pos: QPointF) -> float:
        c = self.lps_to_widget(self.state.cursor_lps)
        return math.atan2(pos.y() - c.y(), pos.x() - c.x())

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.state.grid is None:
            return
        pos = event.position()
        self._drag_start = pos
        if event.button() == Qt.LeftButton and event.modifiers() & Qt.ControlModifier:
            self._drag_mode, self._drag_pan = "pan", QPointF(self.pan)
        elif event.button() == Qt.LeftButton:
            if self.state.edit_landmarks:
                picked = self._pick_landmark_point(pos)
                if picked is not None:
                    self._drag_mode, self._drag_point = "point", picked
                    self.state.active_landmark = picked[0]
                    self.state.landmarksChanged.emit()
                    return
                if event.modifiers() & Qt.ShiftModifier and self.state.active_landmark is not None:
                    lm = self.state.active_landmark
                    lm.points_lps.append(self.widget_to_lps(pos))
                    lm.mark_edited()
                    self.state.landmarksChanged.emit()
                    self.landmarkEdited.emit()
                    return
            if self._handle_at(pos) is not None:
                self._drag_mode = "rotate"
                self._rot_angle = self._angle_from_cursor(pos)
                self.setCursor(Qt.ClosedHandCursor)
                return
            if self._near_crosshair(pos):
                self._drag_mode = "cursor"
                self.state.set_cursor_lps(self.widget_to_lps(pos))
                return
            # Undecided until the mouse moves: a click moves the crosshair, a vertical drag scrolls.
            self._drag_mode = "press"
            self._scroll_done = 0
        elif event.button() == Qt.RightButton:
            self._drag_mode, self._drag_wl = "wl", (self.state.window_center, self.state.window_width)
        elif event.button() == Qt.MiddleButton and event.modifiers() & Qt.ControlModifier:
            self._drag_mode, self._drag_pan = "pan", QPointF(self.pan)
        elif event.button() == Qt.MiddleButton:
            # Hold the wheel button down and drag: zoom all three views (drag up = zoom in).
            self._drag_mode, self._drag_zoom = "zoom", self.state.zoom
            self.setCursor(Qt.SizeVerCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.state.grid is None:
            return
        pos = event.position()
        if self._drag_mode is None:
            self.setCursor(Qt.OpenHandCursor if self._handle_at(pos) else Qt.CrossCursor)
            return
        delta = pos - self._drag_start
        if self._drag_mode == "press" and math.hypot(delta.x(), delta.y()) > CLICK_SLOP_PX:
            self._drag_mode = "scroll"
            self.setCursor(Qt.SizeVerCursor)
        if self._drag_mode == "scroll":
            # Dragging up moves the same way as wheel-up; one slice per SCROLL_PX_PER_SLICE pixels.
            target = int(-delta.y() / SCROLL_PX_PER_SLICE)
            if target != self._scroll_done:
                self.scroll(target - self._scroll_done)
                self._scroll_done = target
        elif self._drag_mode == "cursor":
            self.state.set_cursor_lps(self.widget_to_lps(pos))
        elif self._drag_mode == "rotate":
            angle = self._angle_from_cursor(pos)
            step = math.atan2(math.sin(angle - self._rot_angle), math.cos(angle - self._rot_angle))
            if abs(step) > 1e-4:
                self.state.rotate_from(self.plane, step)
                self._rot_angle = angle
        elif self._drag_mode == "wl":
            c0, w0 = self._drag_wl
            self.state.set_window(c0 - delta.y() * 2.0, max(1.0, w0 + delta.x() * 4.0))
        elif self._drag_mode == "zoom":
            self.state.set_zoom(self._drag_zoom * math.exp(-delta.y() / ZOOM_PX_PER_E))
        elif self._drag_mode == "pan":
            self.pan = self._drag_pan + delta
            self.update()
        elif self._drag_mode == "point" and self._drag_point is not None:
            lm, idx = self._drag_point
            lm.points_lps[idx] = self.widget_to_lps(pos)
            lm.mark_edited()
            self.state.landmarksChanged.emit()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_mode == "press":
            self.state.set_cursor_lps(self.widget_to_lps(event.position()))
        if self._drag_mode in ("scroll", "zoom"):
            self.setCursor(Qt.CrossCursor)
        if self._drag_mode == "point":
            self.landmarkEdited.emit()
        if self._drag_mode == "rotate":
            self.setCursor(Qt.OpenHandCursor)
        self._drag_mode = None
        self._drag_point = None

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self.state.grid is None:
            return
        dy = event.angleDelta().y()
        steps = int(np.sign(dy)) if dy else 0
        if steps:
            self.scroll(steps)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key_Up, Qt.Key_PageUp):
            self.scroll(1 if key == Qt.Key_Up else 10)
        elif key in (Qt.Key_Down, Qt.Key_PageDown):
            self.scroll(-1 if key == Qt.Key_Down else -10)
        elif key == Qt.Key_R:
            self.reset_view()
        elif key == Qt.Key_O:
            self.state.reset_orientation()
        else:
            super().keyPressEvent(event)
