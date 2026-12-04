"""Reconstruct a single-frame CT series into a SimpleITK volume in DICOM LPS patient space.

Geometry is taken from ImagePositionPatient, ImageOrientationPatient and
PixelSpacing. Slices are ordered by their position projected on the slice
normal (never by file name or InstanceNumber). Stored values are converted
to Hounsfield units with RescaleSlope and RescaleIntercept.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pydicom
import SimpleITK as sitk

from cardiac_cta.dicom.scanner import DicomFileRecord, SeriesInfo, slice_normal
from cardiac_cta.errors import DicomImportError, UnsupportedSeriesError
from cardiac_cta.logging_config import get_logger

log = get_logger("dicom.loader")


@dataclass
class CTVolume:
    image: sitk.Image  # int16 HU, LPS geometry
    series_key: str
    description: str
    warnings: list[str] = field(default_factory=list)
    pseudonym: str = ""  # stable, non-reversible identifier used in exports and logs
    source_slices: int = 0
    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0

    @property
    def array(self) -> np.ndarray:
        """View of the voxel data as [k, j, i] (slice, row, column)."""
        return sitk.GetArrayViewFromImage(self.image)

    def geometry_dict(self) -> dict:
        return {
            "size_ijk": list(self.image.GetSize()),
            "spacing_mm": [round(v, 6) for v in self.image.GetSpacing()],
            "origin_lps_mm": [round(v, 4) for v in self.image.GetOrigin()],
            "direction_lps": [round(v, 6) for v in self.image.GetDirection()],
        }


def pseudonym_for(series: SeriesInfo) -> str:
    """Non-reversible label: study part (shared by all series of the study) + series/phase part."""
    study = hashlib.sha256(f"study|{series.study_uid}".encode()).hexdigest()[:8]
    ser = hashlib.sha256(f"{series.series_uid}|{series.phase_label}".encode()).hexdigest()[:4]
    return f"S-{study}-{ser}"


def sort_records(records: list[DicomFileRecord]) -> tuple[list[DicomFileRecord], np.ndarray]:
    """Sort by physical position along the slice normal. Returns records and their positions."""
    normal = slice_normal(records[0].image_orientation)  # type: ignore[arg-type]
    positions = np.array([float(np.dot(normal, r.image_position)) for r in records])  # type: ignore[arg-type]
    order = np.argsort(positions, kind="stable")
    return [records[i] for i in order], positions[order]


def _read_hu(record: DicomFileRecord) -> tuple[np.ndarray, float, float]:
    """Return one slice in HU (float32) as [row, column], plus slope and intercept."""
    ds = pydicom.dcmread(record.path, force=True)
    slope = float(ds.get("RescaleSlope", 1.0) or 1.0)
    intercept = float(ds.get("RescaleIntercept", 0.0) or 0.0)
    try:
        stored = ds.pixel_array
        hu = stored.astype(np.float32) * slope + intercept
    except Exception as exc:  # noqa: BLE001 - compressed syntaxes pydicom cannot decode
        try:
            # GDCM (inside SimpleITK) decodes JPEG, JPEG-LS, JPEG 2000 and RLE and applies the rescale itself.
            img = sitk.ReadImage(str(record.path), sitk.sitkFloat32)
            hu = sitk.GetArrayFromImage(img)[0]
        except Exception as exc2:  # noqa: BLE001
            raise DicomImportError(
                f"Pixel data could not be decoded (transfer syntax {ds.file_meta.get('TransferSyntaxUID', '?')}): "
                f"{type(exc).__name__}; {type(exc2).__name__}"
            ) from exc2
    if hu.ndim != 2:
        raise UnsupportedSeriesError("A slice has more than one frame or colour channels; it is not a CT image.")
    return hu, slope, intercept


def load_series(
    series: SeriesInfo,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> CTVolume:
    if not series.is_loadable:
        raise UnsupportedSeriesError(" ".join(series.reasons) or "This series is not supported.")
    records, positions = sort_records(series.files)
    first = records[0]
    row_cos = np.asarray(first.image_orientation[:3], dtype=float)  # type: ignore[index]
    col_cos = np.asarray(first.image_orientation[3:6], dtype=float)  # type: ignore[index]
    if abs(float(np.dot(row_cos, col_cos))) > 1e-3:
        raise UnsupportedSeriesError("ImageOrientationPatient row and column vectors are not orthogonal.")
    row_cos /= np.linalg.norm(row_cos)
    col_cos /= np.linalg.norm(col_cos)
    normal = slice_normal(first.image_orientation)  # type: ignore[arg-type]
    row_spacing, col_spacing = first.pixel_spacing  # type: ignore[misc]
    steps = np.diff(positions)
    slice_spacing = float(np.median(steps))
    uniform = bool(np.max(np.abs(steps - slice_spacing)) <= 0.01 * slice_spacing + 1e-3)

    warnings = list(series.warnings)
    slices: list[np.ndarray] = []
    slopes: set[float] = set()
    intercepts: set[float] = set()
    for idx, rec in enumerate(records):
        if cancelled and cancelled():
            raise DicomImportError("Loading cancelled.")
        hu, slope, intercept = _read_hu(rec)
        if hu.shape != (first.rows, first.columns):
            raise UnsupportedSeriesError("Decoded slice size differs from the Rows/Columns header.")
        slices.append(hu)
        slopes.add(slope)
        intercepts.add(intercept)
        if progress and (idx % 10 == 0 or idx == len(records) - 1):
            progress(idx + 1, len(records))
    if len(slopes) > 1 or len(intercepts) > 1:
        warnings.append("Rescale slope/intercept differ between slices; each slice was converted individually.")

    volume = np.stack(slices, axis=0)  # [k, row(j), col(i)]
    hu_min, hu_max = float(volume.min()), float(volume.max())
    volume = np.clip(np.rint(volume), -32768, 32767).astype(np.int16)

    image = sitk.GetImageFromArray(volume)
    # SimpleITK x follows columns (along the row cosine), y follows rows (along the column cosine).
    image.SetSpacing((float(col_spacing), float(row_spacing), slice_spacing))
    image.SetOrigin(tuple(float(v) for v in first.image_position))  # type: ignore[arg-type]
    direction = np.column_stack([row_cos, col_cos, normal])
    image.SetDirection(tuple(direction.ravel()))

    if not uniform:
        image = _resample_uniform(image, slices=volume, records=records, positions=positions, normal=normal)

    if hu_min > -500 or hu_max < 100:
        warnings.append(
            f"Value range after rescale is {hu_min:.0f} to {hu_max:.0f}; this does not look like CT in Hounsfield units."
        )
    log.info(
        "Loaded series %s: size %s spacing %s",
        pseudonym_for(series),
        image.GetSize(),
        tuple(round(s, 4) for s in image.GetSpacing()),
    )
    return CTVolume(
        image=image,
        series_key=series.key,
        description=series.display_name(),
        warnings=warnings,
        pseudonym=pseudonym_for(series),
        source_slices=len(records),
        rescale_slope=next(iter(slopes)) if len(slopes) == 1 else float("nan"),
        rescale_intercept=next(iter(intercepts)) if len(intercepts) == 1 else float("nan"),
    )


def _resample_uniform(
    image: sitk.Image,
    *,
    slices: np.ndarray,
    records: list[DicomFileRecord],
    positions: np.ndarray,
    normal: np.ndarray,
) -> sitk.Image:
    """Linear interpolation along the slice normal onto uniform spacing, using the true slice positions."""
    spacing = float(np.median(np.diff(positions)))
    n_out = int(np.floor((positions[-1] - positions[0]) / spacing + 1e-6)) + 1
    target = positions[0] + spacing * np.arange(n_out)
    idx = np.clip(np.searchsorted(positions, target, side="right") - 1, 0, len(positions) - 2)
    t = (target - positions[idx]) / (positions[idx + 1] - positions[idx])
    t = np.clip(t, 0.0, 1.0)[:, None, None]
    out = (1 - t) * slices[idx].astype(np.float32) + t * slices[idx + 1].astype(np.float32)
    result = sitk.GetImageFromArray(np.rint(out).astype(np.int16))
    sp = list(image.GetSpacing())
    sp[2] = spacing
    result.SetSpacing(tuple(sp))
    result.SetOrigin(image.GetOrigin())
    result.SetDirection(image.GetDirection())
    return result
