"""3D surface rendering of the segmentation (VTK), for visual review of chamber delineation.

Surfaces are extracted from the label image on the identity-LPS display grid
with discrete flying edges and lightly smoothed for display only; volumes are
never computed from these surfaces. The VTK widget is created lazily so the
rest of the application works even where OpenGL is unavailable.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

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


class View3D(QWidget):
    def __init__(self, state: ViewerState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.vtk_widget = None
        self.renderer = None
        self.cursor_actor = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.render_button = QPushButton("Render 3D surfaces")
        self.render_button.clicked.connect(self.render_surfaces)
        bar.addWidget(self.render_button)
        for text, view in (("Anterior", "A"), ("Left", "L"), ("Posterior", "P"), ("Superior", "S")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, v=view: self.set_camera(v))
            bar.addWidget(b)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.placeholder = QLabel(
            "3D surface view of the segmentation.\nClick 'Render 3D surfaces' after a segmentation is loaded.\n"
            "Visible structures follow the overlay toggles. Display-only smoothing; volumes come from voxels."
        )
        self.placeholder.setStyleSheet("color:#9aa3ad; background:#08090c; padding:20px")
        lay.addWidget(self.placeholder, 1)
        self.state.cursorChanged.connect(self._update_cursor)

    def _ensure_widget(self) -> bool:
        if self.vtk_widget is not None:
            return True
        try:
            import vtk
            from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

            self.vtk_widget = QVTKRenderWindowInteractor(self)
            self.renderer = vtk.vtkRenderer()
            self.renderer.SetBackground(0.03, 0.035, 0.05)
            self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)
            style = vtk.vtkInteractorStyleTrackballCamera()
            self.vtk_widget.SetInteractorStyle(style)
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

    def render_surfaces(self) -> None:
        labels = self.state.labels
        if labels is None or self.state.grid is None:
            self.placeholder.setText("No segmentation loaded yet.")
            return
        if not self._ensure_widget():
            return
        import vtk

        self.renderer.RemoveAllViewProps()
        n_vox = int(np.count_nonzero(labels))
        down = 2 if labels.size > 120_000_000 or n_vox > 8_000_000 else 1
        surfaces = label_surfaces(labels, self.state.grid.origin, self.state.grid.spacing, sorted(self.state.visible_codes), downsample=down)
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
            self.renderer.AddActor(actor)
        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(2.5)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(sphere.GetOutputPort())
        self.cursor_actor = vtk.vtkActor()
        self.cursor_actor.SetMapper(mapper)
        self.cursor_actor.GetProperty().SetColor(1, 1, 1)
        self.renderer.AddActor(self.cursor_actor)
        self._update_cursor()
        self.set_camera("A")

    def _update_cursor(self) -> None:
        if self.cursor_actor is not None:
            self.cursor_actor.SetPosition(*self.state.cursor_lps)
            self.vtk_widget.GetRenderWindow().Render()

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
        self.renderer.ResetCameraClippingRange()
        self.vtk_widget.GetRenderWindow().Render()
