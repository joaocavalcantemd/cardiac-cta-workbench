"""3D view (VTK): CT volume rendering plus segmentation surfaces, for visual review of chamber delineation.

Surfaces are extracted from the label image on the identity-LPS display grid
with discrete flying edges and lightly smoothed for display only; volumes are
never computed from these surfaces. The VTK widget is created lazily so the
rest of the application works even where OpenGL is unavailable.
"""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QMenu, QSlider, QToolButton, QVBoxLayout, QWidget

from cardiac_cta.labels import BY_CODE
from cardiac_cta.logging_config import get_logger
from cardiac_cta.ui.viewer_state import ViewerState

log = get_logger("ui.view3d")


def label_surfaces(labels_kji: np.ndarray, origin, spacing, codes, smooth_iterations: int = 15, downsample: int = 1):
    """Return {code: vtkPolyData} surfaces in LPS millimetres."""
    import vtk
    from vtk.util import numpy_support

    lab = np.ascontiguousarray(labels_kji[::downsample, ::downsample, ::downsample]).astype(np.uint8)
    img = vtk.vtkImageData()
    img.SetDimensions(lab.shape[2], lab.shape[1], lab.shape[0])
    img.SetSpacing(*(float(s) * downsample for s in spacing))
    img.SetOrigin(*(float(o) for o in origin))
    img.GetPointData().SetScalars(numpy_support.numpy_to_vtk(lab.ravel(order="C"), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR))
    out = {}
    present = set(np.unique(lab).tolist())
    for code in codes:
        if code not in present:
            continue
        fe = vtk.vtkDiscreteFlyingEdges3D()
        fe.SetInputData(img)
        fe.SetValue(0, int(code))
        fe.ComputeNormalsOff()
        fe.Update()
        poly = fe.GetOutput()
        if smooth_iterations > 0 and poly.GetNumberOfPoints() > 0:
            sm = vtk.vtkWindowedSincPolyDataFilter()
            sm.SetInputData(poly)
            sm.SetNumberOfIterations(smooth_iterations)
            sm.SetPassBand(0.05)
            sm.NonManifoldSmoothingOn()
            sm.NormalizeCoordinatesOn()
            sm.Update()
            norms = vtk.vtkPolyDataNormals()
            norms.SetInputConnection(sm.GetOutputPort())
            norms.Update()
            poly = norms.GetOutput()
        out[code] = poly
    return out


VR_MAX_VOXELS = 24_000_000  # the CT is downsampled for volume rendering above this size (display only)


def vr_image(volume_kji: np.ndarray, origin, spacing, max_voxels: int = VR_MAX_VOXELS):
    """vtkImageData of the CT for volume rendering, downsampled by an integer factor if large."""
    import vtk
    from vtk.util import numpy_support

    f = 1
    while volume_kji[::f, ::f, ::f].size > max_voxels:
        f += 1
    arr = np.ascontiguousarray(volume_kji[::f, ::f, ::f]).astype(np.int16, copy=False)
    img = vtk.vtkImageData()
    img.SetDimensions(arr.shape[2], arr.shape[1], arr.shape[0])
    img.SetSpacing(*(float(s) * f for s in spacing))
    img.SetOrigin(*(float(o) for o in origin))
    img.GetPointData().SetScalars(numpy_support.numpy_to_vtk(arr.ravel(order="C"), deep=True, array_type=vtk.VTK_SHORT))
    return img, f


def cardiac_vr_property(threshold_hu: float):
    """Contrast-enhanced cardiac preset: opacity ramps up from the threshold (blood pool / myocardium / bone)."""
    import vtk

    t = float(threshold_hu)
    color = vtk.vtkColorTransferFunction()
    color.AddRGBPoint(-1000, 0, 0, 0)
    color.AddRGBPoint(t - 50, 0.55, 0.15, 0.10)
    color.AddRGBPoint(t + 100, 0.85, 0.30, 0.22)
    color.AddRGBPoint(t + 300, 1.0, 0.75, 0.55)
    color.AddRGBPoint(t + 700, 1.0, 1.0, 0.95)
    opacity = vtk.vtkPiecewiseFunction()
    opacity.AddPoint(-1000, 0.0)
    opacity.AddPoint(t - 50, 0.0)
    opacity.AddPoint(t + 60, 0.25)
    opacity.AddPoint(t + 300, 0.55)
    opacity.AddPoint(3000, 0.8)
    prop = vtk.vtkVolumeProperty()
    prop.SetColor(color)
    prop.SetScalarOpacity(opacity)
    prop.SetInterpolationTypeToLinear()
    prop.ShadeOn()
    prop.SetAmbient(0.25)
    prop.SetDiffuse(0.75)
    prop.SetSpecular(0.25)
    return prop


class View3D(QWidget):
    """Fourth quadrant. CT volume rendering appears when a series loads; segmentation surfaces when masks arrive."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.vtk_widget = None
        self.renderer = None
        self.cursor_actor = None
        self.volume_actor = None
        self.surface_actors: list = []
        self._camera_set = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        bar = QHBoxLayout()
        bar.setContentsMargins(2, 0, 2, 0)
        self.show_vr = QCheckBox("CT")
        self.show_vr.setToolTip("Show the CT volume rendering")
        self.show_vr.setChecked(True)
        self.show_vr.toggled.connect(self._visibility_changed)
        bar.addWidget(self.show_vr)
        self.show_surf = QCheckBox("Masks")
        self.show_surf.setToolTip("Show the segmentation surfaces")
        self.show_surf.setChecked(True)
        self.show_surf.toggled.connect(self._visibility_changed)
        bar.addWidget(self.show_surf)
        self.threshold = QSlider(Qt.Horizontal)
        self.threshold.setRange(-200, 800)
        self.threshold.setValue(150)
        self.threshold.setMaximumWidth(110)
        self.threshold.setMinimumWidth(40)
        self.threshold.setToolTip("Volume-rendering threshold (HU)")
        self.threshold.valueChanged.connect(self._threshold_changed)
        bar.addWidget(self.threshold)
        views = QToolButton()
        views.setText("View")
        views.setToolTip("Camera presets")
        views.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(views)
        for text, view in (("Anterior", "A"), ("Left", "L"), ("Posterior", "P"), ("Superior", "S")):
            menu.addAction(text, lambda v=view: self.set_camera(v))
        views.setMenu(menu)
        bar.addWidget(views)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.placeholder = QLabel("3D\nNo series loaded")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet("color:#9aa3ad; background:#08090c; padding:20px")
        self.placeholder.setMinimumSize(160, 160)
        lay.addWidget(self.placeholder, 1)
        self._vr_timer = QTimer(self, singleShot=True, interval=250)
        self._vr_timer.timeout.connect(self._apply_threshold)
        self.state.cursorChanged.connect(self._update_cursor)
        self.state.volumeChanged.connect(self._volume_changed)

    def _volume_changed(self) -> None:
        if self.state.volume is None:  # study closed
            if self.renderer is not None:
                self.renderer.RemoveAllViewProps()
                self.volume_actor, self.surface_actors, self.cursor_actor = None, [], None
                self._render()
            return
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            # Headless tests: no OpenGL context, so leave the 3D view as a placeholder.
            self.placeholder.setText("3D view (not rendered in headless mode)")
            return
        QTimer.singleShot(0, self.render_volume)

    # ------------------------------------------------------------------ VTK setup
    def _ensure_widget(self) -> bool:
        if self.vtk_widget is not None:
            return True
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return False  # no OpenGL context in headless runs
        try:
            import vtk
            from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

            self.vtk_widget = QVTKRenderWindowInteractor(self)
            self.renderer = vtk.vtkRenderer()
            self.renderer.SetBackground(0.03, 0.035, 0.05)
            self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)
            self.vtk_widget.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
            self.layout().replaceWidget(self.placeholder, self.vtk_widget)
            self.placeholder.hide()
            self.vtk_widget.Initialize()
            self.vtk_widget.Start()
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("3D view unavailable: %s", exc)
            self.placeholder.setText(f"3D view unavailable on this system ({type(exc).__name__}: {exc}).")
            self.vtk_widget = None
            return False

    def _render(self) -> None:
        if self.vtk_widget is not None:
            self.vtk_widget.GetRenderWindow().Render()

    def _ensure_cursor(self) -> None:
        import vtk

        if self.cursor_actor is None:
            sphere = vtk.vtkSphereSource()
            sphere.SetRadius(2.5)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(sphere.GetOutputPort())
            self.cursor_actor = vtk.vtkActor()
            self.cursor_actor.SetMapper(mapper)
            self.cursor_actor.GetProperty().SetColor(1, 1, 1)
        self.renderer.AddActor(self.cursor_actor)

    # ------------------------------------------------------------------ content
    def render_volume(self) -> None:
        """Volume rendering of the CT (display only)."""
        if self.state.volume is None or self.state.grid is None or not self._ensure_widget():
            return
        import vtk

        try:
            self.renderer.RemoveAllViewProps()
            self.surface_actors = []
            img, factor = vr_image(self.state.volume, self.state.grid.origin, self.state.grid.spacing)
            mapper = vtk.vtkSmartVolumeMapper()
            mapper.SetInputData(img)
            mapper.SetBlendModeToComposite()
            self.volume_actor = vtk.vtkVolume()
            self.volume_actor.SetMapper(mapper)
            self.volume_actor.SetProperty(cardiac_vr_property(self.threshold.value()))
            self.volume_actor.SetVisibility(self.show_vr.isChecked())
            self.renderer.AddVolume(self.volume_actor)
            self._ensure_cursor()
            self._update_cursor()
            self.set_camera("A")
            log.info("Volume rendering ready (downsample x%d)", factor)
        except Exception as exc:  # noqa: BLE001
            log.warning("Volume rendering failed: %s", exc)

    def snapshot(self):
        """The 3D view as a QImage (read from the OpenGL render window); None when it is not rendered."""
        if self.vtk_widget is None or not self.vtk_widget.isVisible():
            return None
        try:
            import vtk
            from vtk.util import numpy_support
            from PySide6.QtGui import QImage

            rw = self.vtk_widget.GetRenderWindow()
            rw.Render()
            f = vtk.vtkWindowToImageFilter()
            f.SetInput(rw)
            f.SetInputBufferTypeToRGB()
            f.ReadFrontBufferOff()
            f.Update()
            out = f.GetOutput()
            w, h, _ = out.GetDimensions()
            arr = numpy_support.vtk_to_numpy(out.GetPointData().GetScalars()).reshape(h, w, 3)[::-1]
            arr = np.ascontiguousarray(arr)
            img = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            bar_h = self.height() - self.vtk_widget.height()
            if bar_h > 0:  # include the toolbar strip so the quadrant keeps its size
                full = QImage(self.size(), QImage.Format_RGB888)
                full.fill(0)
                from PySide6.QtGui import QPainter

                p = QPainter(full)
                p.drawImage(self.vtk_widget.geometry().topLeft(), img.scaled(self.vtk_widget.size()))
                p.end()
                return full
            return img
        except Exception as exc:  # noqa: BLE001
            log.warning("3D snapshot failed: %s", exc)
            return None

    def render_surfaces(self, surfaces: dict | None = None) -> None:
        """Add segmentation surfaces (visible structures follow the overlay toggles).

        ``surfaces`` (code -> vtkPolyData) are precomputed ones, e.g. one cine frame; otherwise they are built from
        the current labels."""
        labels = self.state.labels
        if (surfaces is None and labels is None) or self.state.grid is None or not self._ensure_widget():
            return
        import vtk

        for a in self.surface_actors:
            self.renderer.RemoveActor(a)
        self.surface_actors = []
        if surfaces is None:
            n_vox = int(np.count_nonzero(labels))
            down = 2 if labels.size > 120_000_000 or n_vox > 8_000_000 else 1
            surfaces = label_surfaces(labels, self.state.grid.origin, self.state.grid.spacing, sorted(self.state.visible_codes), downsample=down)
        else:
            surfaces = {c: p for c, p in surfaces.items() if c in self.state.visible_codes}
        for code, poly in surfaces.items():
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(poly)
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            r, g, b = BY_CODE[code].color
            actor.GetProperty().SetColor(r / 255, g / 255, b / 255)
            actor.GetProperty().SetSpecular(0.25)
            actor.GetProperty().SetSpecularPower(20)
            if BY_CODE[code].key == "MYO":
                actor.GetProperty().SetOpacity(0.35)
            actor.SetVisibility(self.show_surf.isChecked())
            self.renderer.AddActor(actor)
            self.surface_actors.append(actor)
        if surfaces and self.volume_actor is not None and self.show_vr.isChecked():
            # With masks shown, the CT volume would hide them: switch it off (the checkbox brings it back).
            self.show_vr.setChecked(False)
        self._ensure_cursor()
        if not self._camera_set:
            self.set_camera("A")
        self._render()

    def _visibility_changed(self) -> None:
        if self.volume_actor is not None:
            self.volume_actor.SetVisibility(self.show_vr.isChecked())
        for a in self.surface_actors:
            a.SetVisibility(self.show_surf.isChecked())
        self._render()

    def _threshold_changed(self) -> None:
        self._vr_timer.start()

    def _apply_threshold(self) -> None:
        if self.volume_actor is not None:
            self.volume_actor.SetProperty(cardiac_vr_property(self.threshold.value()))
            self._render()

    def _update_cursor(self) -> None:
        if self.cursor_actor is not None:
            self.cursor_actor.SetPosition(*self.state.cursor_lps)
            self._render()

    def set_camera(self, view: str) -> None:
        if self.renderer is None:
            return
        cam = self.renderer.GetActiveCamera()
        self.renderer.ResetCamera()
        focal = np.array(cam.GetFocalPoint())
        dist = np.linalg.norm(np.array(cam.GetPosition()) - focal)
        # LPS: anterior is -y, patient left is +x, superior is +z
        directions = {"A": (0, -1, 0), "P": (0, 1, 0), "L": (1, 0, 0), "S": (0, 0, 1)}
        ups = {"A": (0, 0, 1), "P": (0, 0, 1), "L": (0, 0, 1), "S": (0, -1, 0)}
        d = np.array(directions[view], dtype=float)
        cam.SetPosition(*(focal + d * dist))
        cam.SetViewUp(*ups[view])
        self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        self._camera_set = True
        self._render()
