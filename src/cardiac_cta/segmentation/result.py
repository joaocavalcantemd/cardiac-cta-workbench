"""Load a model's label image, verify it against the CT, and map it to application structure codes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from cardiac_cta.errors import GeometryError
from cardiac_cta.geometry.mpr import geometry_problems, resample_like
from cardiac_cta.labels import BY_KEY
from cardiac_cta.segmentation.models import ModelSpec

MASK_KIND_AI = "ai"  # raw model output
MASK_KIND_REFINED = "refined"  # after landmark-based refinement


@dataclass
class SegmentationResult:
    labels: sitk.Image  # uint8 structure codes on the CT grid
    model: ModelSpec
    kind: str
    raw_output_path: Path | None
    geometry_notes: list[str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    @property
    def array(self) -> np.ndarray:
        return sitk.GetArrayViewFromImage(self.labels)

    def present_keys(self) -> list[str]:
        codes = set(np.unique(self.array).tolist()) - {0}
        return [s.key for s in BY_KEY.values() if s.code in codes]


def map_model_labels(model_labels: np.ndarray, spec: ModelSpec) -> np.ndarray:
    out = np.zeros(model_labels.shape, dtype=np.uint8)
    for value, key in spec.label_map.items():
        out[model_labels == value] = BY_KEY[key].code
    return out


def load_model_output(path: Path, ct: sitk.Image, spec: ModelSpec, provenance: dict | None = None) -> SegmentationResult:
    """Read the model's multilabel NIfTI and put it on the CT grid.

    Resampling is applied only if the geometry differs, and then with
    nearest-neighbour interpolation so that label values are preserved.
    """
    seg = sitk.ReadImage(str(path))
    if seg.GetDimension() != 3:
        raise GeometryError(f"Model output has {seg.GetDimension()} dimensions; expected 3.")
    seg = sitk.Cast(seg, sitk.sitkUInt8) if seg.GetPixelID() != sitk.sitkUInt8 else seg
    notes: list[str] = []
    problems = geometry_problems(ct, seg)
    if problems:
        # Physical overlap check before resampling: a mask far from the CT is an error, not a resampling case.
        seg_center = np.array(seg.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in seg.GetSize()]))
        ct_center = np.array(ct.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in ct.GetSize()]))
        extent = np.array(ct.GetSpacing()) * np.array(ct.GetSize())
        if np.any(np.abs(seg_center - ct_center) > extent):
            raise GeometryError("Model output does not overlap the CT volume: " + "; ".join(problems))
        notes.append("Mask geometry differed from the CT (" + "; ".join(problems) + "); resampled with nearest neighbour.")
        seg = resample_like(seg, ct, is_label=True, default_value=0)
    else:
        notes.append("Mask geometry matches the CT exactly (size, spacing, origin, direction).")
    mapped = sitk.GetImageFromArray(map_model_labels(sitk.GetArrayViewFromImage(seg), spec))
    mapped.CopyInformation(ct)
    prov = dict(provenance or {})
    prov.setdefault("loaded_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    prov["model_id"] = spec.id
    prov["model_task"] = spec.task
    return SegmentationResult(
        labels=mapped, model=spec, kind=MASK_KIND_AI, raw_output_path=Path(path), geometry_notes=notes, provenance=prov
    )


def labels_from_array(array_kji: np.ndarray, ct: sitk.Image, base: SegmentationResult, kind: str) -> SegmentationResult:
    img = sitk.GetImageFromArray(array_kji.astype(np.uint8))
    img.CopyInformation(ct)
    return SegmentationResult(
        labels=img,
        model=base.model,
        kind=kind,
        raw_output_path=base.raw_output_path,
        geometry_notes=list(base.geometry_notes),
        provenance=dict(base.provenance),
    )


def write_run_manifest(run_dir: Path, data: dict) -> None:
    (run_dir / "run_manifest.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
