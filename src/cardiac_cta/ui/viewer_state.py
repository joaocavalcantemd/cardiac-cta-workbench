"""Shared state of the three MPR views.

Each view shows a plane through the crosshair point (``cursor_lps``) with its
own orthonormal display basis (u = screen right, v = screen down, n = u x v),
expressed in LPS patient coordinates. Initially the bases are the standard
axial, coronal and sagittal planes in radiological convention.

Rotating the crosshair in one view (double-oblique MPR) rotates the *other
two* planes about that view's normal; the view being manipulated keeps its
orientation, only its crosshair lines turn. The three planes stay mutually
orthogonal at all times.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal

from cardiac_cta.geometry.mpr import DisplayGrid
from cardiac_cta.landmarks.model import Landmark
from cardiac_cta.labels import STRUCTURES

WL_PRESETS = {
    "Cardiac CTA (W800 L300)": (300.0, 800.0),
    "Soft tissue (W400 L40)": (40.0, 400.0),
    "Calcium / stent (W1500 L450)": (450.0, 1500.0),
    "Lung (W1500 L-600)": (-600.0, 1500.0),
    "Bone (W2000 L500)": (500.0, 2000.0),
}

PLANES = ("axial", "coronal", "sagittal")

# (u, v) per plane in LPS; n = u x v.
STANDARD_BASES = {
    "axial": (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),  # right=patient left, down=posterior; n=+S
    "coronal": (np.array([1.0, 0, 0]), np.array([0, 0, -1.0])),  # right=patient left, down=inferior; n=+P
    "sagittal": (np.array([0, 1.0, 0]), np.array([0, 0, -1.0])),  # right=posterior, down=inferior; n=-L (=right)
}


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Right-handed rotation about a unit axis (Rodrigues)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


class ViewerState(QObject):
    cursorChanged = Signal()
    windowChanged = Signal()
    volumeChanged = Signal()
    overlayChanged = Signal()
    landmarksChanged = Signal()
    orientationChanged = Signal()
    zoomChanged = Signal(float, float)  # old, new (shared by the three MPR views)
    panReset = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.grid: DisplayGrid | None = None
        self.volume: np.ndarray | None = None  # [k, j, i] int16 on the identity-LPS display grid
        self.labels: np.ndarray | None = None  # [k, j, i] uint8 on the display grid
        self.cursor_lps = np.zeros(3)
        self.window_center, self.window_width = WL_PRESETS["Cardiac CTA (W800 L300)"]
        self.visible_codes: set[int] = {s.code for s in STRUCTURES}
        self.opacity = 0.45
        self.outline = False
        self.landmarks: list[Landmark] = []
        self.active_landmark: Landmark | None = None
        self.edit_landmarks = False
        self.zoom = 1.0
        self.bases: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.reset_orientation(emit=False)

    def reset_zoom_pan(self) -> None:
        self.set_zoom(1.0)
        self.panReset.emit()

    def set_zoom(self, zoom: float) -> None:
        zoom = float(np.clip(zoom, 0.25, 30.0))
        if abs(zoom - self.zoom) < 1e-9:
            return
        old, self.zoom = self.zoom, zoom
        self.zoomChanged.emit(old, zoom)

    # Volume ----------------------------------------------------------------------------------
    def set_volume(self, volume: np.ndarray, grid: DisplayGrid, owner: object = None) -> None:
        """``owner`` keeps alive the object whose memory ``volume`` views (e.g. a SimpleITK image)."""
        self._volume_owner = owner
        self.volume = volume
        self.grid = grid
        self.labels = None
        self.landmarks = []
        self.active_landmark = None
        self.cursor_lps = grid.center_lps()
        self.reset_orientation(emit=False)
        self.volumeChanged.emit()
        self.cursorChanged.emit()

    def clear(self) -> None:
        """No volume loaded (closing a study): views show their placeholder, memory is released."""
        self._volume_owner = None
        self.volume = None
        self.grid = None
        self.labels = None
        self.landmarks = []
        self.active_landmark = None
        self.cursor_lps = None
        self.volumeChanged.emit()
        self.overlayChanged.emit()

    def show_frame(self, volume: np.ndarray, labels: np.ndarray | None, grid: DisplayGrid | None = None) -> None:
        """Swap in one frame of a cine. The crosshair, rotation and landmarks are kept; only a repaint is triggered.

        Passing a new ``grid`` (first frame of a cine) also refits the views (``volumeChanged``)."""
        new_grid = grid is not None and grid is not self.grid
        self._volume_owner = None
        self.volume = volume
        self.labels = labels
        if new_grid:
            cursor = self.cursor_lps
            self.grid = grid
            self.cursor_lps = grid.clamp_lps(cursor) if cursor is not None else grid.center_lps()
            self.volumeChanged.emit()
            self.cursorChanged.emit()
        self.overlayChanged.emit()

    def set_labels(self, labels: np.ndarray | None) -> None:
        if labels is not None and self.volume is not None and labels.shape != self.volume.shape:
            raise ValueError("Label array does not match the display grid")
        self.labels = labels
        self.overlayChanged.emit()

    def volume_center(self) -> np.ndarray:
        return self.grid.center_lps() if self.grid is not None else np.zeros(3)

    def volume_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = self.grid.origin
        hi = self.grid.index_to_lps(np.array(self.grid.size) - 1)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    # Orientation -----------------------------------------------------------------------------
    def basis(self, plane: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, v = self.bases[plane]
        return u, v, np.cross(u, v)

    def normal(self, plane: str) -> np.ndarray:
        return self.basis(plane)[2]

    def is_standard(self, plane: str | None = None) -> bool:
        planes = PLANES if plane is None else (plane,)
        return all(
            np.allclose(self.bases[p][0], STANDARD_BASES[p][0], atol=1e-9)
            and np.allclose(self.bases[p][1], STANDARD_BASES[p][1], atol=1e-9)
            for p in planes
        )

    def reset_orientation(self, emit: bool = True) -> None:
        self.bases = {p: (u.copy(), v.copy()) for p, (u, v) in STANDARD_BASES.items()}
        if emit:
            self.orientationChanged.emit()

    def rotate_from(self, plane: str, angle: float) -> None:
        """Rotate the crosshair seen in ``plane`` by ``angle`` (radians, screen u toward v).

        The other two planes rotate about this view's normal through the crosshair point.
        """
        r = rotation_matrix(self.normal(plane), angle)
        for p in PLANES:
            if p == plane:
                continue
            u, v = self.bases[p]
            u, v = r @ u, r @ v
            # Re-orthonormalise to avoid drift after many small rotations.
            u /= np.linalg.norm(u)
            v -= (v @ u) * u
            v /= np.linalg.norm(v)
            self.bases[p] = (u, v)
        self.orientationChanged.emit()

    # Cursor ----------------------------------------------------------------------------------
    def set_cursor_lps(self, lps) -> None:
        if self.grid is None:
            return
        lo, hi = self.volume_bounds()
        p = np.clip(np.asarray(lps, dtype=float), lo, hi)
        if not np.allclose(p, self.cursor_lps):
            self.cursor_lps = p
            self.cursorChanged.emit()

    def cursor_index(self) -> tuple[int, int, int]:
        assert self.grid is not None
        return self.grid.lps_to_index(self.cursor_lps)

    def slice_step_mm(self, plane: str) -> float:
        """Spacing of one slice along the plane normal (voxel spacing projected on the normal)."""
        n = np.abs(self.normal(plane))
        return float(np.dot(n, self.grid.spacing) / max(np.sum(n), 1e-9))

    def step_slice(self, plane: str, steps: int) -> None:
        if self.grid is None:
            return
        n = self.normal(plane)
        if self.is_standard(plane):
            # Snap to voxel centres along the slice axis so that one step is exactly one slice.
            axis = int(np.argmax(np.abs(n)))
            cont = self.grid.lps_to_continuous_index(self.cursor_lps)
            cont[axis] = np.clip(round(cont[axis]) + steps * int(np.sign(n[axis])), 0, self.grid.size[axis] - 1)
            self.set_cursor_lps(self.grid.index_to_lps(cont))
            return
        self.set_cursor_lps(self.cursor_lps + n * self.slice_step_mm(plane) * steps)

    def value_at_cursor(self) -> float | None:
        if self.volume is None or self.grid is None:
            return None
        i, j, k = self.cursor_index()
        return float(self.volume[k, j, i])

    def label_at_cursor(self) -> int:
        if self.labels is None or self.grid is None:
            return 0
        i, j, k = self.cursor_index()
        return int(self.labels[k, j, i])

    # Window ----------------------------------------------------------------------------------
    def set_window(self, center: float, width: float) -> None:
        self.window_center = float(center)
        self.window_width = max(1.0, float(width))
        self.windowChanged.emit()

    # Overlay ---------------------------------------------------------------------------------
    def set_code_visible(self, code: int, visible: bool) -> None:
        (self.visible_codes.add if visible else self.visible_codes.discard)(code)
        self.overlayChanged.emit()

    def set_opacity(self, value: float) -> None:
        self.opacity = float(np.clip(value, 0.0, 1.0))
        self.overlayChanged.emit()

    def set_outline(self, outline: bool) -> None:
        self.outline = bool(outline)
        self.overlayChanged.emit()
