import numpy as np
import SimpleITK as sitk

from cardiac_cta.dicom.loader import load_series
from cardiac_cta.dicom.scanner import scan_path
from cardiac_cta.geometry.coords import lps_to_ras, ras_to_lps
from cardiac_cta.geometry.mpr import DisplayGrid, extract_slice, ijk_to_display, display_to_ijk, to_display_grid
from cardiac_cta.synthetic import MARKER_HU, MARKER_LPS, write_series


def test_lps_ras_conversion():
    p = np.array([10.0, -20.0, 30.0])
    np.testing.assert_allclose(lps_to_ras(p), [-10.0, 20.0, 30.0])
    np.testing.assert_allclose(ras_to_lps(lps_to_ras(p)), p)
    many = np.random.default_rng(0).normal(size=(5, 3))
    np.testing.assert_allclose(ras_to_lps(lps_to_ras(many)), many)


def _display(tmp_path, **kw):
    write_series(tmp_path, **kw)
    vol = load_series(scan_path(tmp_path)[0])
    img, exact = to_display_grid(vol.image)
    return vol, img, exact, DisplayGrid.from_image(img, exact)


def _marker_ok(img, grid):
    arr = sitk.GetArrayViewFromImage(img)
    i, j, k = grid.lps_to_index(MARKER_LPS)
    return arr[k, j, i] > 0.6 * MARKER_HU


def test_standard_axial_is_exact(tmp_path):
    vol, img, exact, grid = _display(tmp_path)
    assert exact and img is vol.image
    assert _marker_ok(img, grid)


def test_prone_feet_first_reoriented_exactly(tmp_path):
    # Prone: row cosine -x, column cosine -y; reversed slice direction
    vol, img, exact, grid = _display(tmp_path, orientation=(-1, 0, 0, 0, -1, 0))
    assert exact
    np.testing.assert_allclose(np.array(img.GetDirection()).reshape(3, 3), np.eye(3), atol=1e-9)
    assert _marker_ok(img, grid)
    # same physical voxel count and values, only reordered
    assert np.array_equal(np.sort(sitk.GetArrayViewFromImage(img).ravel()), np.sort(sitk.GetArrayViewFromImage(vol.image).ravel()))


def test_oblique_resampled_in_patient_space(tmp_path):
    c, s = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
    vol, img, exact, grid = _display(tmp_path, orientation=(c, s, 0, -s, c, 0), size=(80, 80), n_slices=50, slice_spacing=2.0)
    assert not exact
    np.testing.assert_allclose(np.array(img.GetDirection()).reshape(3, 3), np.eye(3), atol=1e-9)
    assert _marker_ok(img, grid)


def test_display_index_roundtrip():
    size = (30, 40, 50)
    for plane in ("axial", "coronal", "sagittal"):
        ijk = np.array([3.0, 7.0, 11.0])
        fixed = ijk[{"axial": 2, "coronal": 1, "sagittal": 0}[plane]]
        col, row = ijk_to_display(plane, ijk, size)
        np.testing.assert_allclose(display_to_ijk(plane, col, row, fixed, size), ijk)


def test_radiological_slice_orientation():
    vol = np.zeros((4, 5, 6))  # k, j, i
    vol[3, 0, 5] = 1  # superior, anterior, patient left
    ax = extract_slice(vol, "axial", 3)
    assert ax[0, 5] == 1  # top row = anterior, right column = patient left
    cor = extract_slice(vol, "coronal", 0)
    assert cor[0, 5] == 1  # top = superior
    sag = extract_slice(vol, "sagittal", 5)
    assert sag[0, 0] == 1  # top = superior, left = anterior
