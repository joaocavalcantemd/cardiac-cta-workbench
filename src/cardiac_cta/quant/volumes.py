"""Segmentation-derived volumes and quality-control flags.

Volumes are voxel count x physical voxel volume, computed on the original CT
grid (never on the display grid). These are raw single-phase segmentation
volumes, not functional measurements: no EF, EDV, ESV or stroke volume is
reported from a single phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from cardiac_cta.labels import BY_KEY, CHAMBER_KEYS
from cardiac_cta.version import MYOCARDIAL_DENSITY_G_PER_ML

# Generous adult plausibility ranges (mL) used only to flag outputs for review.
PLAUSIBLE_ML = {
    "LV": (30.0, 450.0),
    "RV": (30.0, 450.0),
    "LA": (15.0, 300.0),
    "RA": (15.0, 300.0),
    "MYO": (40.0, 400.0),
}
FRAGMENT_FRACTION_WARN = 0.05


@dataclass
class Measurement:
    key: str
    name: str
    voxels: int
    volume_ml: float
    unit: str = "mL"
    kind: str = "Raw segmentation volume"


@dataclass
class QCFlag:
    severity: str  # "error" | "warning" | "info"
    code: str
    structure: str
    message: str


def voxel_volume_ml(image: sitk.Image) -> float:
    sx, sy, sz = image.GetSpacing()
    return float(sx * sy * sz) / 1000.0  # mm^3 -> mL


def compute_measurements(labels: sitk.Image, keys: tuple[str, ...] | None = None) -> list[Measurement]:
    arr = sitk.GetArrayViewFromImage(labels)
    counts = np.bincount(arr.ravel(), minlength=256)
    vml = voxel_volume_ml(labels)
    out: list[Measurement] = []
    for key in keys or tuple(BY_KEY):
        s = BY_KEY[key]
        n = int(counts[s.code])
        if keys is None and n == 0:
            continue
        out.append(Measurement(key=key, name=s.name, voxels=n, volume_ml=n * vml))
    return out


def lv_mass_g(measurements: list[Measurement]) -> float | None:
    myo = next((m for m in measurements if m.key == "MYO"), None)
    if myo is None or myo.voxels == 0:
        return None
    return myo.volume_ml * MYOCARDIAL_DENSITY_G_PER_ML


def _largest_component_fraction(mask: np.ndarray) -> float:
    labelled, n = ndimage.label(mask)
    if n <= 1:
        return 1.0
    sizes = np.bincount(labelled.ravel())[1:]
    return float(sizes.max() / sizes.sum())


def quality_flags(
    labels: sitk.Image,
    expected: tuple[str, ...] = CHAMBER_KEYS,
    geometry_notes: list[str] | None = None,
) -> list[QCFlag]:
    arr = sitk.GetArrayViewFromImage(labels)
    flags: list[QCFlag] = []
    for note in geometry_notes or []:
        sev = "warning" if "differed" in note else "info"
        flags.append(QCFlag(sev, "geometry", "-", note))
    if not arr.any():
        flags.append(QCFlag("error", "empty", "-", "The segmentation is empty: no structure was found."))
        return flags
    vml = voxel_volume_ml(labels)
    shape = arr.shape
    for key in expected:
        s = BY_KEY[key]
        mask = arr == s.code
        n = int(mask.sum())
        if n == 0:
            flags.append(QCFlag("error", "missing", key, f"{s.name}: no voxels; structure missing."))
            continue
        vol = n * vml
        lo, hi = PLAUSIBLE_ML.get(key, (0.0, float("inf")))
        if not lo <= vol <= hi:
            flags.append(
                QCFlag("warning", "implausible", key, f"{s.name}: {vol:.1f} mL is outside the review range {lo:g}-{hi:g} mL.")
            )
        frac = _largest_component_fraction(mask) if key in CHAMBER_KEYS + ("HEART",) else 1.0
        if frac < 1.0 - FRAGMENT_FRACTION_WARN:
            flags.append(
                QCFlag(
                    "warning",
                    "fragmented",
                    key,
                    f"{s.name}: {100 * (1 - frac):.1f}% of the mask lies outside the largest connected component.",
                )
            )
        # Touching the field-of-view border suggests the structure is cut off (incomplete coverage).
        k_idx, j_idx, i_idx = np.nonzero(mask)
        touches = []
        if k_idx.min() == 0 or k_idx.max() == shape[0] - 1:
            touches.append("first/last slice")
        if j_idx.min() == 0 or j_idx.max() == shape[1] - 1 or i_idx.min() == 0 or i_idx.max() == shape[2] - 1:
            touches.append("in-plane field-of-view edge")
        if touches:
            flags.append(
                QCFlag(
                    "warning",
                    "incomplete",
                    key,
                    f"{s.name} touches the {' and '.join(touches)}; coverage may be incomplete.",
                )
            )
    if not any(f.severity in ("error", "warning") for f in flags if f.code != "geometry"):
        flags.append(QCFlag("info", "ok", "-", "No automatic quality-control flags raised. Visual review is still required."))
    return flags
