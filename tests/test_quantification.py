import numpy as np
import pytest
import SimpleITK as sitk

from cardiac_cta.quant.volumes import compute_measurements, lv_mass_g, quality_flags, voxel_volume_ml
from tests.helpers import box_labels, ct_like

BOXES = {
    "LV": (5, 25, 5, 25, 5, 25),  # 20^3 voxels
    "RV": (5, 25, 26, 46, 5, 25),
    "LA": (26, 36, 5, 25, 5, 25),
    "RA": (26, 36, 26, 46, 5, 25),
    "MYO": (5, 25, 5, 25, 26, 36),
}


def test_voxel_volume():
    ct = ct_like(spacing=(0.5, 0.4, 0.625))
    assert voxel_volume_ml(ct) == pytest.approx(0.5 * 0.4 * 0.625 / 1000)


def test_volumes_from_voxel_count():
    ct = ct_like()
    labels = box_labels(ct, BOXES)
    ms = {m.key: m for m in compute_measurements(labels, ("LV", "RV", "LA", "RA", "MYO"))}
    v = 0.8 * 0.8 * 1.0 / 1000
    assert ms["LV"].voxels == 8000
    assert ms["LV"].volume_ml == pytest.approx(8000 * v)
    assert ms["LA"].voxels == 10 * 20 * 20
    assert lv_mass_g(list(ms.values())) == pytest.approx(ms["MYO"].volume_ml * 1.05)


def test_qc_empty_and_missing():
    ct = ct_like()
    empty = box_labels(ct, {})
    flags = quality_flags(empty)
    assert any(f.code == "empty" and f.severity == "error" for f in flags)
    partial = box_labels(ct, {"LV": BOXES["LV"]})
    flags = quality_flags(partial)
    missing = {f.structure for f in flags if f.code == "missing"}
    assert missing == {"RV", "LA", "RA", "MYO"}


def test_qc_implausible_incomplete_fragmented():
    ct = ct_like()
    boxes = dict(BOXES)
    boxes["LV"] = (0, 25, 5, 25, 5, 25)  # touches first slice
    labels = box_labels(ct, boxes)
    arr = sitk.GetArrayFromImage(labels)
    arr[30:33, 40:43, 50:53] = 2  # small detached RV fragment (27 voxels of 8027 -> <5%, no flag)
    arr[37:40, 30:50, 40:60] = 3  # big detached LA fragment (>5%)
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ct)
    flags = quality_flags(img)
    codes = {(f.code, f.structure) for f in flags}
    assert ("incomplete", "LV") in codes
    assert ("fragmented", "LA") in codes
    assert ("fragmented", "RV") not in codes
    # every chamber here is far below the plausible adult range
    assert ("implausible", "LV") in codes


def test_qc_geometry_note_is_reported():
    ct = ct_like()
    labels = box_labels(ct, BOXES)
    flags = quality_flags(labels, geometry_notes=["Mask geometry differed from the CT (size); resampled with nearest neighbour."])
    assert any(f.code == "geometry" and f.severity == "warning" for f in flags)
