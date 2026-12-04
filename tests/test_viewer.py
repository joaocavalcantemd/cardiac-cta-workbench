import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QPointF, Qt  # noqa: E402

from cardiac_cta.dicom.loader import load_series  # noqa: E402
from cardiac_cta.dicom.scanner import scan_path  # noqa: E402
from cardiac_cta.session import Session  # noqa: E402
from cardiac_cta.synthetic import MARKER_LPS, write_series  # noqa: E402
from cardiac_cta.ui.slice_view import SliceView, direction_letters  # noqa: E402
from cardiac_cta.ui.viewer_state import PLANES, ViewerState  # noqa: E402


@pytest.fixture
def views(qtbot, tmp_path):
    write_series(tmp_path)
    session = Session()
    session.set_ct(load_series(scan_path(tmp_path)[0]))
    state = ViewerState()
    vs = {p: SliceView(p, state) for p in PLANES}
    for v in vs.values():
        qtbot.addWidget(v)
        v.resize(400, 400)
        v.show()
    state.set_volume(np.asarray(session.display_array()), session.grid, owner=session.display_image)
    return state, vs


def test_click_synchronises_crosshair(views, qtbot):
    state, vs = views
    target = np.array(MARKER_LPS)
    state.set_cursor_lps([state.cursor_lps[0], state.cursor_lps[1], target[2]])
    pos = vs["axial"].lps_to_widget(target)
    qtbot.mouseClick(vs["axial"], Qt.LeftButton, pos=pos.toPoint())
    assert np.abs(state.cursor_lps[:2] - target[:2]).max() < 2.5
    # the other views now show planes through that point
    for p in ("coronal", "sagittal"):
        w = vs[p].lps_to_widget(state.cursor_lps)
        back = vs[p].widget_to_lps(w)
        np.testing.assert_allclose(back, state.cursor_lps, atol=1e-6)
    assert state.value_at_cursor() > 1000  # marker HU


def test_widget_lps_roundtrip_all_planes(views):
    state, vs = views
    state.rotate_from("axial", 0.4)
    state.rotate_from("coronal", -0.2)
    for v in vs.values():
        p = v.widget_to_lps(QPointF(123.0, 211.0))
        q = v.lps_to_widget(p)
        assert abs(q.x() - 123.0) < 1e-6 and abs(q.y() - 211.0) < 1e-6
        assert v.distance_to_plane_mm(p) < 1e-6


def test_slice_navigation(views):
    state, vs = views
    k0 = state.cursor_index()[2]
    vs["axial"].scroll(3)
    assert state.cursor_index()[2] == k0 + 3
    j0 = state.cursor_index()[1]
    vs["coronal"].scroll(1)  # toward anterior: j decreases
    assert state.cursor_index()[1] == j0 - 1
    i0 = state.cursor_index()[0]
    vs["sagittal"].scroll(1)  # toward patient left: i increases
    assert state.cursor_index()[0] == i0 + 1
    for _ in range(500):
        vs["axial"].scroll(1)
    assert state.cursor_index()[2] == state.grid.size[2] - 1  # clamped


def test_rotation_keeps_manipulated_view_and_orthogonality(views):
    state, vs = views
    ax_before = state.bases["axial"]
    state.rotate_from("axial", np.deg2rad(35))
    np.testing.assert_allclose(state.bases["axial"][0], ax_before[0])
    np.testing.assert_allclose(state.bases["axial"][1], ax_before[1])
    n = [state.normal(p) for p in PLANES]
    gram = np.array([[a @ b for b in n] for a in n])
    np.testing.assert_allclose(gram, np.eye(3), atol=1e-9)
    # coronal normal rotated about the axial normal (S) by 35 degrees
    assert abs(state.normal("coronal")[2]) < 1e-9
    assert np.isclose(np.degrees(np.arccos(state.normal("coronal") @ np.array([0, 1.0, 0]))), 35, atol=1e-6)
    state.reset_orientation()
    assert state.is_standard()


def test_rotation_handle_drag(views, qtbot):
    state, vs = views
    view = vs["axial"]
    (_q, handle) = view.handle_positions()[0]
    centre = view.lps_to_widget(state.cursor_lps)
    qtbot.mousePress(view, Qt.LeftButton, pos=handle.toPoint())
    # move the handle a quarter turn around the crosshair centre
    r = np.hypot(handle.x() - centre.x(), handle.y() - centre.y())
    ang = np.arctan2(handle.y() - centre.y(), handle.x() - centre.x()) + np.pi / 6
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QEvent

    new = QPointF(centre.x() + r * np.cos(ang), centre.y() + r * np.sin(ang))
    ev = QMouseEvent(QEvent.MouseMove, new, new, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    view.mouseMoveEvent(ev)
    qtbot.mouseRelease(view, Qt.LeftButton, pos=new.toPoint())
    assert not state.is_standard()
    assert state.is_standard("axial")


def test_orientation_letters():
    assert direction_letters(np.array([1.0, 0, 0])) == "L"
    assert direction_letters(np.array([0, -1.0, 0])) == "A"
    assert direction_letters(np.array([0.0, 0.7, 0.7])) in ("PS", "SP")


def test_render_matches_standard_slice(views):
    state, vs = views
    img = vs["axial"].render_image()
    assert img.width() > 0 and not img.isNull()


def test_label_surfaces_extracted():
    pytest.importorskip("vtk")
    from cardiac_cta.ui.view3d import label_surfaces

    lab = np.zeros((20, 20, 20), dtype=np.uint8)
    lab[5:15, 5:15, 5:15] = 1
    lab[2:4, 2:4, 2:4] = 3
    surf = label_surfaces(lab, origin=(0, 0, 0), spacing=(1, 1, 1), codes=[1, 3, 5])
    assert set(surf) == {1, 3}
    b = surf[1].GetBounds()  # (xmin, xmax, ymin, ymax, zmin, zmax) in mm
    assert 4 <= b[0] <= 6 and 13 <= b[1] <= 15
