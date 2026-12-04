"""Synthetic DICOM fixtures for geometry, import and launch tests.

These are geometric phantoms (ellipsoids with known HU at known patient
coordinates). They are used to verify import, slice sorting, rescale,
orientation and MPR. They are never used as, or shown as, AI segmentations.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

# Phantom objects: (centre LPS mm, semi-axes mm, HU)
PHANTOM_OBJECTS = (
    ((0.0, 0.0, 0.0), (55.0, 45.0, 400.0), 40.0),  # body
    ((15.0, 5.0, 10.0), (30.0, 25.0, 35.0), 350.0),  # "chamber" blood pool
    ((-30.0, -10.0, 20.0), (20.0, 20.0, 25.0), 300.0),
)
MARKER_LPS = (22.0, -18.0, -12.0)  # a bright 3x3x3 mm cube for orientation tests
MARKER_HU = 2000.0


def phantom_hu(points_lps: np.ndarray) -> np.ndarray:
    hu = np.full(points_lps.shape[:-1], -1000.0, dtype=np.float32)
    for centre, axes, value in PHANTOM_OBJECTS:
        rel = (points_lps - np.array(centre)) / np.array(axes)
        hu[np.sum(rel**2, axis=-1) <= 1.0] = value
    m = np.abs(points_lps - np.array(MARKER_LPS))
    hu[np.all(m <= 1.5, axis=-1)] = MARKER_HU
    return hu


def _base_dataset(path: Path, study_uid: str, series_uid: str, frame_uid: str) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = frame_uid
    ds.Modality = "CT"
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = "PHANTOM-0001"
    ds.StudyDescription = "Synthetic cardiac CTA phantom"
    ds.Manufacturer = "Synthetic"
    ds.KVP = "100"
    ds.ContrastBolusAgent = "Synthetic"
    return ds


def write_series(
    folder: Path,
    *,
    size: tuple[int, int] = (64, 64),
    n_slices: int = 40,
    pixel_spacing: tuple[float, float] = (2.0, 2.0),  # (row spacing, column spacing)
    slice_spacing: float = 2.5,
    orientation: tuple[float, ...] = (1, 0, 0, 0, 1, 0),
    centre_lps: tuple[float, float, float] = (0.0, 0.0, 0.0),
    slope: float = 1.0,
    intercept: float = -1024.0,
    description: str = "CTA Heart 0.75mm",
    series_number: int = 3,
    study_uid: str | None = None,
    phases: tuple[float, ...] | None = None,
    shuffle: bool = True,
    seed: int = 7,
) -> dict:
    """Write a single-frame CT series of the phantom. Returns its geometry for assertions."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows, cols = size
    row_cos = np.array(orientation[:3], dtype=float)
    col_cos = np.array(orientation[3:6], dtype=float)
    row_cos /= np.linalg.norm(row_cos)
    col_cos /= np.linalg.norm(col_cos)
    normal = np.cross(row_cos, col_cos)
    centre = np.array(centre_lps, dtype=float)
    # origin so that the volume centre is centre_lps
    origin = (
        centre
        - row_cos * pixel_spacing[1] * (cols - 1) / 2
        - col_cos * pixel_spacing[0] * (rows - 1) / 2
        - normal * slice_spacing * (n_slices - 1) / 2
    )
    study_uid = study_uid or generate_uid()
    series_uid = generate_uid()
    frame_uid = generate_uid()
    jj, ii = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    rng = random.Random(seed)
    files = []
    phase_list = phases or (None,)
    instance = 0
    for phase in phase_list:
        for k in range(n_slices):
            ipp = origin + normal * slice_spacing * k
            pts = (
                ipp[None, None, :]
                + ii[..., None] * pixel_spacing[1] * row_cos
                + jj[..., None] * pixel_spacing[0] * col_cos
            )
            hu = phantom_hu(pts)
            stored = np.rint((hu - intercept) / slope)
            stored = np.clip(stored, 0, 65535).astype(np.uint16)
            instance += 1
            name = f"IMG{rng.randrange(10**8):08d}.dcm" if shuffle else f"IMG{instance:05d}.dcm"
            path = folder / name
            ds = _base_dataset(path, study_uid, series_uid, frame_uid)
            ds.SeriesDescription = description
            ds.SeriesNumber = series_number
            ds.InstanceNumber = rng.randrange(1, 10_000) if shuffle else instance
            ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
            ds.ImagePositionPatient = [f"{v:.6f}" for v in ipp]
            ds.ImageOrientationPatient = [f"{v:.6f}" for v in (*row_cos, *col_cos)]
            ds.PixelSpacing = [f"{pixel_spacing[0]:.6f}", f"{pixel_spacing[1]:.6f}"]
            ds.SliceThickness = f"{slice_spacing:.4f}"
            ds.Rows, ds.Columns = rows, cols
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
            ds.RescaleSlope = f"{slope:g}"
            ds.RescaleIntercept = f"{intercept:g}"
            if phase is not None:
                ds.TriggerTime = f"{phase:g}"
                ds.AcquisitionNumber = int(phase)
            ds.PixelData = stored.tobytes()
            ds.save_as(path, enforce_file_format=True)
            files.append(path)
    return {
        "folder": folder,
        "files": files,
        "origin": origin,
        "row_cos": row_cos,
        "col_cos": col_cos,
        "normal": normal,
        "series_uid": series_uid,
        "study_uid": study_uid,
    }


def write_localizer(folder: Path, study_uid: str) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SCOUT0001.dcm"
    ds = _base_dataset(path, study_uid, generate_uid(), generate_uid())
    ds.SeriesDescription = "Topogram 0.6 T20f"
    ds.SeriesNumber = 1
    ds.InstanceNumber = 1
    ds.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER"]
    ds.ImagePositionPatient = ["-250", "0", "-300"]
    ds.ImageOrientationPatient = ["1", "0", "0", "0", "0", "-1"]
    ds.PixelSpacing = ["1", "1"]
    ds.Rows, ds.Columns = 32, 32
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = "1", "-1024"
    ds.PixelData = np.zeros((32, 32), dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def write_enhanced_multiframe(folder: Path, study_uid: str) -> Path:
    """A minimal object with the Enhanced CT SOP class and NumberOfFrames > 1 (must be rejected)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "ENHANCED.dcm"
    ds = _base_dataset(path, study_uid, generate_uid(), generate_uid())
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2.1"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2.1"
    ds.SeriesDescription = "Enhanced multiframe"
    ds.SeriesNumber = 9
    ds.NumberOfFrames = 4
    ds.Rows, ds.Columns = 8, 8
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = np.zeros((4, 8, 8), dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def write_demo_study(folder: Path) -> Path:
    """A study with a CTA series, a localizer and an unsupported object (used by the smoke test)."""
    folder = Path(folder)
    info = write_series(folder / "cta", description="Synthetic CTA phantom (not patient data)")
    write_localizer(folder / "scout", info["study_uid"])
    write_enhanced_multiframe(folder / "enh", info["study_uid"])
    return folder
