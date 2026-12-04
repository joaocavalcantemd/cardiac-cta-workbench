"""Find DICOM files in a folder or ZIP archive and group them into CT series.

Only metadata is read here (``stop_before_pixels``). Series are classified as
supported single-frame CT stacks, localizers, enhanced multi-frame objects,
non-CT objects or multiphase acquisitions, so that nothing is silently
misinterpreted later.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
import hashlib
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

from cardiac_cta.errors import DicomImportError
from cardiac_cta.logging_config import get_logger

SCAN_CACHE_VERSION = 1

log = get_logger("dicom.scanner")

CT_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
ENHANCED_CT_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.2.1"
LEGACY_CONVERTED_ENHANCED_CT = "1.2.840.10008.5.1.4.1.1.2.2"
SECONDARY_CAPTURE_PREFIX = "1.2.840.10008.5.1.4.1.1.7"

STATUS_SUPPORTED = "supported"
STATUS_LOCALIZER = "localizer"
STATUS_UNSUPPORTED = "unsupported"

# Keys tried, in order, to separate a multiphase series into single-phase stacks.
PHASE_KEYS = (
    "nominal_cardiac_phase",
    "scan_options_phase",  # Siemens: ScanOptions 'TP75PC...'
    "image_comments_phase",  # Siemens/others: ImageComments '... 75 %, ...'
    "trigger_time",
    "temporal_position_index",
    "acquisition_number",
    "instance_block",  # last resort: consecutive InstanceNumber blocks, accepted only if each block is a clean stack
)

MAX_ZIP_UNCOMPRESSED_BYTES = 20 * 1024**3


@dataclass
class DicomFileRecord:
    path: Path
    sop_class_uid: str
    sop_instance_uid: str
    series_uid: str
    study_uid: str
    modality: str
    instance_number: int | None
    image_position: tuple[float, float, float] | None
    image_orientation: tuple[float, ...] | None
    rows: int | None
    columns: int | None
    pixel_spacing: tuple[float, float] | None
    slice_thickness: float | None
    image_type: tuple[str, ...]
    number_of_frames: int
    acquisition_number: int | None
    temporal_position_index: int | None
    trigger_time: float | None
    nominal_cardiac_phase: float | None
    series_description_phase: str | None
    scan_options_phase: float | None = None
    image_comments_phase: float | None = None
    instance_block: int | None = None


@dataclass
class SeriesInfo:
    """One selectable image stack. A multiphase series yields one SeriesInfo per phase."""

    key: str
    series_uid: str
    study_uid: str
    modality: str
    description: str
    series_number: int | None
    files: list[DicomFileRecord]
    status: str
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    phase_label: str | None = None
    rows: int | None = None
    columns: int | None = None
    pixel_spacing: tuple[float, float] | None = None
    slice_thickness: float | None = None
    slice_spacing: float | None = None
    kvp: str = ""
    kernel: str = ""
    contrast: str = ""
    manufacturer: str = ""
    model_name: str = ""
    study_description: str = ""
    study_date: str = ""
    patient_name: str = ""
    patient_id: str = ""
    patient_sex: str = ""
    patient_age: str = ""
    patient_birth_date: str = ""
    accession_number: str = ""
    score: float = 0.0

    @property
    def n_slices(self) -> int:
        return len(self.files)

    @property
    def is_loadable(self) -> bool:
        return self.status == STATUS_SUPPORTED

    def display_name(self) -> str:
        parts = []
        if self.series_number is not None:
            parts.append(f"#{self.series_number}")
        parts.append(self.description or "(no description)")
        if self.phase_label:
            parts.append(f"[{self.phase_label}]")
        return " ".join(parts)

    def summary_lines(self) -> list[str]:
        lines = [f"Slices: {self.n_slices}"]
        if self.rows and self.columns:
            lines.append(f"Matrix: {self.columns} x {self.rows}")
        if self.pixel_spacing:
            lines.append(f"Pixel spacing: {self.pixel_spacing[1]:.3f} x {self.pixel_spacing[0]:.3f} mm")
        if self.slice_thickness:
            lines.append(f"Slice thickness: {self.slice_thickness:.3f} mm")
        if self.slice_spacing:
            lines.append(f"Slice spacing (from positions): {self.slice_spacing:.3f} mm")
        if self.kvp:
            lines.append(f"kVp: {self.kvp}")
        if self.kernel:
            lines.append(f"Kernel: {self.kernel}")
        if self.contrast:
            lines.append(f"Contrast agent: {self.contrast}")
        if self.manufacturer or self.model_name:
            lines.append(f"Scanner: {self.manufacturer} {self.model_name}".strip())
        if self.phase_label:
            lines.append(f"Phase: {self.phase_label}")
        return lines


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------


def extract_zip(zip_path: Path, destination: Path | None = None) -> Path:
    """Extract a ZIP archive safely (no path traversal, size limited) and return the folder."""
    zip_path = Path(zip_path)
    if not zipfile.is_zipfile(zip_path):
        raise DicomImportError(f"{zip_path.name} is not a readable ZIP archive.")
    target = Path(destination) if destination else Path(tempfile.mkdtemp(prefix="cctawb_zip_"))
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    total = 0
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            total += member.file_size
            if total > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise DicomImportError("ZIP archive expands to more than 20 GB; extract it manually.")
            out_path = (target / member.filename).resolve()
            if root not in out_path.parents:
                raise DicomImportError("ZIP archive contains unsafe paths and was not extracted.")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return target


def iter_candidate_files(root: Path) -> Iterable[Path]:
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.upper() == "DICOMDIR" or name.startswith("."):
                continue
            lower = name.lower()
            if lower.endswith((".txt", ".xml", ".jpg", ".png", ".pdf", ".html", ".exe", ".ini", ".zip", ".json")):
                continue
            yield Path(dirpath) / name


def _float_tuple(value, n: int | None = None) -> tuple[float, ...] | None:
    if value is None:
        return None
    try:
        out = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if n is not None and len(out) != n:
        return None
    return out


def _int_or_none(value) -> int | None:
    try:
        return int(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _float_or_none(value) -> float | None:
    try:
        return float(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _phase_from_description(desc: str) -> str | None:
    """Vendor series descriptions often carry the reconstruction phase, e.g. '75%' or 'BestDiast'."""
    import re

    match = re.search(r"(\d{1,3})\s?%", desc or "")
    return f"{match.group(1)}%" if match else None


def _percent(text: str, pattern: str) -> float | None:
    import re

    match = re.search(pattern, text or "")
    return float(match.group(1)) if match else None


def read_record(path: Path) -> DicomFileRecord | None:
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except (InvalidDicomError, OSError, ValueError, TypeError, AttributeError, EOFError):
        return None
    except Exception:  # noqa: BLE001 - malformed files must never abort a scan
        return None
    sop_class = str(ds.get("SOPClassUID", ""))
    series_uid = str(ds.get("SeriesInstanceUID", ""))
    if not series_uid or not (sop_class or "Rows" in ds):
        return None
    nominal = ds.get((0x0020, 0x9241))  # NominalPercentageOfCardiacPhase (usually in enhanced objects)
    return DicomFileRecord(
        path=path,
        sop_class_uid=sop_class,
        sop_instance_uid=str(ds.get("SOPInstanceUID", "")),
        series_uid=series_uid,
        study_uid=str(ds.get("StudyInstanceUID", "")),
        modality=str(ds.get("Modality", "")),
        instance_number=_int_or_none(ds.get("InstanceNumber")),
        image_position=_float_tuple(ds.get("ImagePositionPatient"), 3),
        image_orientation=_float_tuple(ds.get("ImageOrientationPatient"), 6),
        rows=_int_or_none(ds.get("Rows")),
        columns=_int_or_none(ds.get("Columns")),
        pixel_spacing=_float_tuple(ds.get("PixelSpacing"), 2),
        slice_thickness=_float_or_none(ds.get("SliceThickness")),
        image_type=tuple(str(v).upper() for v in (ds.get("ImageType") or [])),
        number_of_frames=_int_or_none(ds.get("NumberOfFrames")) or 1,
        acquisition_number=_int_or_none(ds.get("AcquisitionNumber")),
        temporal_position_index=_int_or_none(ds.get("TemporalPositionIndex")),
        trigger_time=_float_or_none(ds.get("TriggerTime")),
        nominal_cardiac_phase=_float_or_none(nominal.value if nominal is not None else None),
        series_description_phase=_phase_from_description(str(ds.get("SeriesDescription", ""))),
        scan_options_phase=_percent(" ".join(str(v) for v in (ds.get("ScanOptions") or [])), r"TP(\d{1,3})PC"),
        image_comments_phase=_percent(str(ds.get("ImageComments", "")), r"(\d{1,3})\s?%"),
    )


def _series_header(path: Path) -> pydicom.Dataset:
    return pydicom.dcmread(path, stop_before_pixels=True, force=True)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def slice_normal(orientation: tuple[float, ...]) -> np.ndarray:
    row = np.asarray(orientation[:3], dtype=float)
    col = np.asarray(orientation[3:6], dtype=float)
    normal = np.cross(row, col)
    norm = np.linalg.norm(normal)
    if norm < 1e-6:
        raise ValueError("degenerate ImageOrientationPatient")
    return normal / norm


def _positions_along_normal(records: list[DicomFileRecord]) -> np.ndarray:
    normal = slice_normal(records[0].image_orientation)  # type: ignore[arg-type]
    return np.array([float(np.dot(normal, r.image_position)) for r in records])  # type: ignore[arg-type]


def has_duplicate_positions(records: list[DicomFileRecord], tol: float = 0.01) -> bool:
    pos = np.sort(_positions_along_normal(records))
    return bool(len(pos) > 1 and np.any(np.diff(pos) < tol))


def _is_localizer(records: list[DicomFileRecord]) -> bool:
    types = set()
    for r in records:
        types.update(r.image_type)
    return bool({"LOCALIZER", "SCOUT", "TOPOGRAM", "SURVIEW"} & types)


def _split_phases(records: list[DicomFileRecord]) -> tuple[str | None, dict[object, list[DicomFileRecord]]]:
    """Split records with duplicate positions into phases with unique positions each."""
    n_positions = len({round(float(np.dot(slice_normal(r.image_orientation), r.image_position)), 2) for r in records})
    if all(r.instance_number is not None for r in records) and n_positions and len(records) % n_positions == 0:
        ordered = sorted(records, key=lambda r: r.instance_number)
        for idx, r in enumerate(ordered):
            r.instance_block = idx // n_positions + 1
    for key in PHASE_KEYS:
        values = [getattr(r, key) for r in records]
        if any(v is None for v in values):
            continue
        groups: dict[object, list[DicomFileRecord]] = defaultdict(list)
        for r, v in zip(records, values):
            groups[v].append(r)
        if len(groups) < 2:
            continue
        if all(not has_duplicate_positions(g) for g in groups.values()):
            return key, dict(groups)
    return None, {}


def _phase_label(key: str, value: object) -> str:
    if key in ("nominal_cardiac_phase", "scan_options_phase", "image_comments_phase"):
        return f"{float(value):g}% R-R"
    if key == "trigger_time":
        return f"trigger {float(value):g} ms"
    if key == "temporal_position_index":
        return f"temporal index {value}"
    if key == "acquisition_number":
        return f"acquisition {value}"
    if key == "instance_block":
        return f"block {value} (by instance number)"
    return str(value)


def _sort_value(value: object) -> tuple:
    try:
        return (0, float(value), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(value))


def _classify(records: list[DicomFileRecord]) -> tuple[str, list[str], list[str]]:
    reasons: list[str] = []
    warnings: list[str] = []
    first = records[0]
    if first.sop_class_uid in (ENHANCED_CT_IMAGE_STORAGE, LEGACY_CONVERTED_ENHANCED_CT) or any(
        r.number_of_frames > 1 for r in records
    ):
        return STATUS_UNSUPPORTED, [
            "Enhanced multi-frame DICOM is not supported in this release. "
            "Export the series from the scanner or PACS as classic single-frame CT images."
        ], warnings
    if first.modality and first.modality != "CT":
        return STATUS_UNSUPPORTED, [f"Modality {first.modality} is not CT."], warnings
    if first.sop_class_uid.startswith(SECONDARY_CAPTURE_PREFIX):
        return STATUS_UNSUPPORTED, ["Secondary capture images carry no reliable patient geometry."], warnings
    if _is_localizer(records):
        return STATUS_LOCALIZER, ["Localizer / scout image (excluded from CTA selection)."], warnings
    if len(records) < 3:
        return STATUS_UNSUPPORTED, [f"Only {len(records)} image(s); a 3D volume needs at least 3 slices."], warnings
    if any(r.image_position is None or r.image_orientation is None for r in records):
        return STATUS_UNSUPPORTED, [
            "ImagePositionPatient or ImageOrientationPatient is missing; patient-space geometry cannot be reconstructed."
        ], warnings
    if any(r.pixel_spacing is None for r in records):
        return STATUS_UNSUPPORTED, ["PixelSpacing is missing; physical dimensions are unknown."], warnings
    if len({(r.rows, r.columns) for r in records}) > 1:
        return STATUS_UNSUPPORTED, ["Images in this series have different matrix sizes."], warnings
    orientations = np.array([r.image_orientation for r in records], dtype=float)
    if np.max(np.abs(orientations - orientations[0])) > 1e-3:
        return STATUS_UNSUPPORTED, ["Images in this series have different orientations (not a single stack)."], warnings
    spacings = np.array([r.pixel_spacing for r in records], dtype=float)
    if np.max(np.abs(spacings - spacings[0])) > 1e-4:
        return STATUS_UNSUPPORTED, ["Images in this series have different pixel spacings."], warnings
    if any(r.slice_thickness is None for r in records):
        warnings.append("SliceThickness is missing; slice spacing is taken from image positions.")
    return STATUS_SUPPORTED, reasons, warnings


def _stack_spacing_checks(records: list[DicomFileRecord]) -> tuple[float | None, list[str], list[str]]:
    """Return (median spacing, blocking reasons, warnings) for a single-phase stack."""
    reasons: list[str] = []
    warnings: list[str] = []
    if len(records) < 3:
        return None, [f"Only {len(records)} image(s) in this stack; a 3D volume needs at least 3 slices."], warnings
    ordered = sorted(records, key=lambda r: float(np.dot(slice_normal(r.image_orientation), r.image_position)))
    positions = np.array([r.image_position for r in ordered], dtype=float)
    normal = slice_normal(ordered[0].image_orientation)  # type: ignore[arg-type]
    steps = np.diff(positions, axis=0)
    step_len = np.linalg.norm(steps, axis=1)
    if np.any(step_len < 1e-3):
        reasons.append("Two or more images share the same position (overlapping slices).")
        return None, reasons, warnings
    cosines = np.abs((steps / step_len[:, None]) @ normal)
    if np.min(cosines) < np.cos(np.deg2rad(0.5)):
        angle = float(np.rad2deg(np.arccos(np.clip(np.min(cosines), -1, 1))))
        reasons.append(
            f"Slices are offset obliquely to their plane by up to {angle:.1f} degrees (gantry tilt or sheared stack). "
            "This release does not correct gantry tilt."
        )
        return None, reasons, warnings
    along = positions @ normal
    spacing = np.diff(along)
    median = float(np.median(spacing))
    if np.max(spacing) > 1.5 * median:
        reasons.append(
            f"Slice positions have gaps (largest {np.max(spacing):.2f} mm vs median {median:.2f} mm); "
            "the series appears to have missing slices."
        )
        return median, reasons, warnings
    if np.max(np.abs(spacing - median)) > 0.01 * median + 1e-3:
        warnings.append(
            f"Slice spacing varies from {np.min(spacing):.3f} to {np.max(spacing):.3f} mm; "
            "the volume is resampled onto a uniform grid."
        )
    return median, reasons, warnings


CARDIAC_WORDS = ("CTA", "ANGIO", "CORON", "COR ", "CARD", "HEART", "CCTA", "TAVI", "TAVR", "FUNCTION", "HERZ")
NON_CTA_WORDS = (
    "CALCIUM", "CA SCORE", "CASCORE", "SMARTPREP", "BOLUS", "MONITOR", "LUNG", "MIP", "3D", "ECV", "PRE ",
    "SEQ ", "TOPO", "CAP ", "ABD", "PELVIS", "MPR", "VRT", "DERIVED",
)


def _score(info: SeriesInfo) -> float:
    """Heuristic ranking for the default CTA choice. The user always confirms the series."""
    if not info.is_loadable:
        return -1.0
    import re

    desc = f" {info.description.upper()} "
    score = min(info.n_slices, 400) / 400.0
    thickness = info.slice_thickness or info.slice_spacing or 5.0
    score += 1.5 if thickness <= 1.0 else (0.7 if thickness <= 2.0 else 0.0)
    if any(k in desc for k in CARDIAC_WORDS):
        score += 1.5
    if info.phase_label or re.search(r"\d{1,3}\s?%|\d{2,4}\s?MS", desc):
        score += 1.0  # ECG-gated reconstruction (phase in % or ms)
    pct = re.search(r"(\d{1,3})\s?%", f"{info.phase_label or ''} {desc}")
    if pct and 65 <= int(pct.group(1)) <= 85 and "-" not in desc.split("%")[0][-6:]:
        score += 0.6  # mid-diastolic reconstruction preferred for chamber volumes
    if any(k in f" {info.study_description.upper()} " for k in CARDIAC_WORDS):
        score += 0.3
    if info.contrast:
        score += 0.3
    if any(k in desc for k in NON_CTA_WORDS):
        score -= 2.0
    return round(score, 3)


def build_series(records: list[DicomFileRecord]) -> list[SeriesInfo]:
    by_uid: dict[str, list[DicomFileRecord]] = defaultdict(list)
    for r in records:
        by_uid[r.series_uid].append(r)

    result: list[SeriesInfo] = []
    for uid, recs in by_uid.items():
        try:
            header = _series_header(recs[0].path)
        except Exception:  # noqa: BLE001
            header = pydicom.Dataset()
        status, reasons, warnings = _classify(recs)
        groups: list[tuple[str | None, list[DicomFileRecord]]] = [(None, recs)]
        if status == STATUS_SUPPORTED and has_duplicate_positions(recs):
            key, phases = _split_phases(recs)
            if key is None:
                status = STATUS_UNSUPPORTED
                reasons = [
                    "Several images share the same slice position (multiphase or overlapping acquisition) and "
                    "they could not be separated into phases using cardiac phase, trigger time, temporal index "
                    "or acquisition number."
                ]
            else:
                groups = [(_phase_label(key, v), g) for v, g in sorted(phases.items(), key=lambda kv: _sort_value(kv[0]))]
                warnings = warnings + [
                    f"Multiphase series split into {len(groups)} phases by {key.replace('_', ' ')}. "
                    "Use the 4D function tab to segment all phases and compute EDV, ESV and EF."
                ]
        for phase_label, group in groups:
            g_status, g_reasons, g_warnings = status, list(reasons), list(warnings)
            spacing = None
            if g_status == STATUS_SUPPORTED:
                spacing, extra_reasons, extra_warnings = _stack_spacing_checks(group)
                g_warnings += extra_warnings
                if extra_reasons:
                    g_status, g_reasons = STATUS_UNSUPPORTED, extra_reasons
            first = group[0]
            info = SeriesInfo(
                key=f"{uid}|{phase_label or ''}",
                series_uid=uid,
                study_uid=first.study_uid,
                modality=first.modality,
                description=str(header.get("SeriesDescription", "")),
                series_number=_int_or_none(header.get("SeriesNumber")),
                files=group,
                status=g_status,
                reasons=g_reasons,
                warnings=g_warnings,
                phase_label=phase_label,
                rows=first.rows,
                columns=first.columns,
                pixel_spacing=first.pixel_spacing,
                slice_thickness=first.slice_thickness,
                slice_spacing=spacing,
                kvp=str(header.get("KVP", "")),
                kernel=str(header.get("ConvolutionKernel", "")),
                contrast=str(header.get("ContrastBolusAgent", "")),
                manufacturer=str(header.get("Manufacturer", "")),
                model_name=str(header.get("ManufacturerModelName", "")),
                study_description=str(header.get("StudyDescription", "")),
                study_date=str(header.get("StudyDate", "")),
                patient_name=str(header.get("PatientName", "")),
                patient_id=str(header.get("PatientID", "")),
                patient_sex=str(header.get("PatientSex", "")),
                patient_age=str(header.get("PatientAge", "")),
                patient_birth_date=str(header.get("PatientBirthDate", "")),
                accession_number=str(header.get("AccessionNumber", "")),
            )
            info.score = _score(info)
            result.append(info)
    result.sort(key=lambda s: (-s.score, s.series_number if s.series_number is not None else 1_000_000))
    return result


def _scan_cache_file(root: Path) -> Path:
    from cardiac_cta.paths import app_data_dir

    key = hashlib.sha256(str(Path(root).resolve()).encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return app_data_dir() / "scan_cache" / f"{key}.pkl"


def _load_scan_cache(root: Path) -> dict:
    """Header records of a previous scan of the same folder (local only; files re-read when size or time changed)."""
    path = _scan_cache_file(root)
    try:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        return data if isinstance(data, dict) and data.get("_version") == SCAN_CACHE_VERSION else {}
    except Exception:  # noqa: BLE001 - a missing or stale cache just means a full scan
        return {}


def _save_scan_cache(root: Path, entries: dict) -> None:
    path = _scan_cache_file(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump({"_version": SCAN_CACHE_VERSION, **entries}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not write the scan cache: %s", exc)


def clear_scan_cache() -> int:
    from cardiac_cta.paths import app_data_dir

    folder = app_data_dir() / "scan_cache"
    n = 0
    for f in folder.glob("*.pkl") if folder.exists() else []:
        f.unlink(missing_ok=True)
        n += 1
    return n


def scan_path(
    path: str | Path,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[SeriesInfo]:
    """Scan a folder or ZIP file. Returns series sorted with the best CTA candidate first."""
    path = Path(path)
    if not path.exists():
        raise DicomImportError(f"{path} does not exist.")
    root = extract_zip(path) if path.is_file() and zipfile.is_zipfile(path) else path
    if root.is_file():
        files = [root]
    else:
        files = list(iter_candidate_files(root))
    if not files:
        raise DicomImportError("No files were found.")
    records: list[DicomFileRecord] = []
    cache = _load_scan_cache(root)
    fresh: dict[str, tuple] = {}
    reused = 0
    for idx, f in enumerate(files):
        if cancelled and cancelled():
            raise DicomImportError("Import cancelled.")
        try:
            st = f.stat()
            stamp = (st.st_size, st.st_mtime_ns)
        except OSError:
            stamp = None
        hit = cache.get(str(f))
        if stamp is not None and hit is not None and hit[0] == stamp:
            rec = hit[1]
            reused += 1
        else:
            rec = read_record(f)
        if stamp is not None:
            fresh[str(f)] = (stamp, rec)
        if rec is not None:
            records.append(rec)
        if progress and (idx % 25 == 0 or idx == len(files) - 1):
            progress(idx + 1, len(files))
    _save_scan_cache(root, fresh)
    if reused:
        log.info("Scan cache: %d of %d files unchanged since the last scan", reused, len(files))
    if not records:
        raise DicomImportError(f"None of the {len(files)} files is a readable DICOM image.")
    series = build_series(records)
    log.info("Scanned %d files, %d DICOM records, %d series", len(files), len(records), len(series))
    return series


def default_series(series: list[SeriesInfo]) -> SeriesInfo | None:
    for s in series:
        if s.is_loadable:
            return s
    return None
