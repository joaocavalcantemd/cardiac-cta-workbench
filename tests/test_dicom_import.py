import zipfile

import numpy as np
import pytest
import SimpleITK as sitk

from cardiac_cta.dicom.loader import load_series, sort_records
from cardiac_cta.dicom.scanner import (
    STATUS_LOCALIZER,
    STATUS_SUPPORTED,
    STATUS_UNSUPPORTED,
    default_series,
    extract_zip,
    scan_path,
)
from cardiac_cta.errors import DicomImportError
from cardiac_cta.synthetic import MARKER_HU, MARKER_LPS, phantom_hu, write_demo_study, write_series


def test_series_identification(tmp_path):
    write_demo_study(tmp_path)
    series = scan_path(tmp_path)
    statuses = sorted(s.status for s in series)
    assert statuses == sorted([STATUS_SUPPORTED, STATUS_LOCALIZER, STATUS_UNSUPPORTED])
    best = default_series(series)
    assert best is not None and best.status == STATUS_SUPPORTED and best.n_slices == 40
    enhanced = next(s for s in series if s.status == STATUS_UNSUPPORTED)
    assert "multi-frame" in " ".join(enhanced.reasons)


def test_slice_sorting_uses_position_not_filename(tmp_path):
    info = write_series(tmp_path, shuffle=True)
    (series,) = scan_path(tmp_path)
    records, positions = sort_records(series.files)
    assert np.all(np.diff(positions) > 0)
    # filenames and instance numbers were randomised, so sorted order must not follow them
    names = [r.path.name for r in records]
    assert names != sorted(names)
    np.testing.assert_allclose(records[0].image_position, info["origin"], atol=1e-4)


@pytest.mark.parametrize("slope,intercept", [(1.0, -1024.0), (2.0, -2048.0), (0.5, -1000.0)])
def test_rescale_slope_intercept(tmp_path, slope, intercept):
    write_series(tmp_path, slope=slope, intercept=intercept)
    vol = load_series(scan_path(tmp_path)[0])
    point = np.array(MARKER_LPS)
    idx = vol.image.TransformPhysicalPointToIndex(tuple(point))
    assert abs(vol.image[idx] - MARKER_HU) <= max(1.0, slope)
    # background air
    assert abs(vol.image[0, 0, 0] - (-1000)) <= max(1.0, slope)


def test_geometry_preserved(tmp_path):
    info = write_series(tmp_path, pixel_spacing=(0.8, 0.7), slice_spacing=1.25, size=(48, 56), n_slices=30)
    vol = load_series(scan_path(tmp_path)[0])
    img = vol.image
    assert img.GetSize() == (56, 48, 30)
    np.testing.assert_allclose(img.GetSpacing(), (0.7, 0.8, 1.25), atol=1e-6)
    np.testing.assert_allclose(img.GetOrigin(), info["origin"], atol=1e-4)
    np.testing.assert_allclose(np.array(img.GetDirection()).reshape(3, 3), np.eye(3), atol=1e-6)


def test_oblique_orientation_geometry(tmp_path):
    c, s = np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20))
    orientation = (c, s, 0.0, 0.0, 0.0, -1.0)  # coronal-ish, rotated 20 degrees
    info = write_series(tmp_path, orientation=orientation)
    vol = load_series(scan_path(tmp_path)[0])
    direction = np.array(vol.image.GetDirection()).reshape(3, 3)
    np.testing.assert_allclose(direction[:, 0], info["row_cos"], atol=1e-6)
    np.testing.assert_allclose(direction[:, 1], info["col_cos"], atol=1e-6)
    np.testing.assert_allclose(direction[:, 2], info["normal"], atol=1e-6)
    # any voxel's physical position reproduces the phantom value
    idx = (10, 20, 15)
    p = np.array(vol.image.TransformIndexToPhysicalPoint(idx))
    assert abs(vol.image[idx] - phantom_hu(p[None])[0]) < 1.0


def test_multiphase_split(tmp_path):
    write_series(tmp_path, phases=(350.0, 700.0), n_slices=20)
    series = scan_path(tmp_path)
    loadable = [s for s in series if s.is_loadable]
    assert len(loadable) == 2
    assert all(s.n_slices == 20 for s in loadable)
    assert {s.phase_label for s in loadable} == {"trigger 350 ms", "trigger 700 ms"}


def test_missing_slices_rejected(tmp_path):
    info = write_series(tmp_path, n_slices=20)
    files = sorted(info["files"], key=lambda p: p.stat().st_ino)
    # remove 3 consecutive physical slices
    import pydicom

    by_pos = sorted(files, key=lambda f: float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]))
    for f in by_pos[8:11]:
        f.unlink()
    (series,) = scan_path(tmp_path)
    assert series.status == STATUS_UNSUPPORTED
    assert "missing slices" in " ".join(series.reasons)


def test_gantry_tilt_rejected(tmp_path):
    info = write_series(tmp_path, n_slices=10)
    import pydicom

    for f in info["files"]:
        ds = pydicom.dcmread(f)
        ipp = [float(v) for v in ds.ImagePositionPatient]
        ipp[1] += 0.2 * ipp[2]  # shear along y with z: tilted stack
        ds.ImagePositionPatient = [f"{v:.4f}" for v in ipp]
        ds.save_as(f)
    (series,) = scan_path(tmp_path)
    assert series.status == STATUS_UNSUPPORTED
    assert "tilt" in " ".join(series.reasons)


def test_zip_import(tmp_path):
    src = tmp_path / "src"
    write_demo_study(src)
    archive = tmp_path / "study.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for f in src.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(src))
    series = scan_path(archive)
    assert default_series(series) is not None


def test_zip_slip_rejected(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../../escape.dcm", b"x")
    with pytest.raises(DicomImportError):
        extract_zip(archive, tmp_path / "out")


def test_non_dicom_folder(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"not dicom")
    with pytest.raises(DicomImportError):
        scan_path(tmp_path)


def test_nifti_roundtrip_preserves_geometry(tmp_path):
    write_series(tmp_path / "s", orientation=(0, 1, 0, 0, 0, -1))
    vol = load_series(scan_path(tmp_path / "s")[0])
    out = tmp_path / "ct.nii.gz"
    sitk.WriteImage(vol.image, str(out))
    back = sitk.ReadImage(str(out))
    np.testing.assert_allclose(back.GetOrigin(), vol.image.GetOrigin(), atol=1e-3)
    np.testing.assert_allclose(back.GetDirection(), vol.image.GetDirection(), atol=1e-5)
    np.testing.assert_allclose(back.GetSpacing(), vol.image.GetSpacing(), atol=1e-5)


def test_tiny_phase_stack_rejected_not_crash(tmp_path):
    # 4 one-image "phases" at the same position (like vendor derived-image series): must be refused, not crash
    info = write_series(tmp_path, n_slices=1, phases=(1.0, 2.0, 3.0, 4.0))
    series = scan_path(tmp_path)
    assert series and all(not s.is_loadable for s in series)
    assert any("at least 3 slices" in " ".join(s.reasons) for s in series)


def test_diastolic_phase_preferred(tmp_path):
    write_series(tmp_path / "a", description="CTA 0.6 Bv40 35%", series_number=4)
    write_series(tmp_path / "b", description="CTA 0.6 Bv40 75%", series_number=5)
    best = default_series(scan_path(tmp_path))
    assert "75%" in best.description


def test_pseudonym_shared_within_study(tmp_path):
    from cardiac_cta.dicom.loader import pseudonym_for

    write_series(tmp_path, phases=(350.0, 700.0), n_slices=10)
    a, b = [s for s in scan_path(tmp_path) if s.is_loadable]
    pa, pb = pseudonym_for(a), pseudonym_for(b)
    assert pa != pb and pa.split("-")[1] == pb.split("-")[1]


def test_rescan_uses_header_cache(tmp_path, monkeypatch):
    from cardiac_cta.dicom import scanner

    write_series(tmp_path / "s", n_slices=12)
    first = scanner.scan_path(tmp_path / "s")
    calls = []
    real = scanner.read_record
    monkeypatch.setattr(scanner, "read_record", lambda p: calls.append(p) or real(p))
    second = scanner.scan_path(tmp_path / "s")
    assert calls == []  # nothing re-read
    assert [s.key for s in first] == [s.key for s in second] and second[0].n_slices == 12
    # a changed file is re-read
    f = sorted(p for p in (tmp_path / "s").rglob("*") if p.is_file())[0]
    import os
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10_000_000_000))
    scanner.scan_path(tmp_path / "s")
    assert calls == [f]
    assert scanner.clear_scan_cache() == 1
