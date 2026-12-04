"""Application session: the loaded CT, its display grid, segmentations and landmarks (no Qt)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import SimpleITK as sitk

from cardiac_cta.dicom.loader import CTVolume
from cardiac_cta.geometry.mpr import DisplayGrid, to_display_grid
from cardiac_cta.landmarks.model import Landmark
from cardiac_cta.landmarks.refine import RefinementStep, propose_landmarks, refine_labels
from cardiac_cta.segmentation.result import MASK_KIND_REFINED, SegmentationResult, labels_from_array

OVERLAY_AI = "AI segmentation (raw)"
OVERLAY_REFINED = "Refined segmentation"
OVERLAY_AUX = "Auxiliary vessels / appendage"
OVERLAY_AI_AUX = "AI + auxiliary"


@dataclass
class Session:
    ct: CTVolume | None = None
    display_image: sitk.Image | None = None
    grid: DisplayGrid | None = None
    ai: SegmentationResult | None = None
    refined: SegmentationResult | None = None
    auxiliary: SegmentationResult | None = None
    landmarks: list[Landmark] = field(default_factory=list)
    refinement_log: list[RefinementStep] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)

    def log(self, text: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.log_lines.append(f"[{stamp} UTC] {text}")

    def set_ct(self, ct: CTVolume) -> None:
        self.ct = ct
        self.display_image, exact = to_display_grid(ct.image, is_label=False)
        self.grid = DisplayGrid.from_image(self.display_image, exact)
        self.ai = self.refined = self.auxiliary = None
        self.landmarks = []
        self.refinement_log = []
        self.log(
            f"Loaded series {ct.pseudonym}: {ct.source_slices} slices, size {ct.image.GetSize()}, spacing "
            f"{tuple(round(v, 3) for v in ct.image.GetSpacing())} mm; display grid "
            f"{'exact reorientation' if exact else 'resampled (oblique source)'}"
        )

    def display_array(self) -> np.ndarray:
        assert self.display_image is not None
        return sitk.GetArrayViewFromImage(self.display_image)

    def to_display_labels(self, result: SegmentationResult | None) -> np.ndarray | None:
        if result is None or self.display_image is None:
            return None
        img, _ = to_display_grid(result.labels, is_label=True, reference=self.display_image)
        return sitk.GetArrayFromImage(img)

    def overlay_labels(self, which: str) -> np.ndarray | None:
        if which == OVERLAY_REFINED:
            return self.to_display_labels(self.refined)
        if which == OVERLAY_AUX:
            return self.to_display_labels(self.auxiliary)
        if which == OVERLAY_AI_AUX:
            base = self.to_display_labels(self.ai)
            aux = self.to_display_labels(self.auxiliary)
            if base is None:
                return aux
            if aux is not None:
                base = base.copy()
                fill = (base == 0) & (aux != 0)
                base[fill] = aux[fill]
            return base
        return self.to_display_labels(self.ai)

    def propose_landmarks(self) -> list[Landmark]:
        assert self.ct is not None and self.ai is not None
        labels = np.array(self.ai.array)
        if self.auxiliary is not None:
            aux = np.asarray(self.auxiliary.array)
            fill = (labels == 0) & (aux != 0)
            labels[fill] = aux[fill]
        proposals = propose_landmarks(labels, self.ct.image)
        self.log(f"Proposed {len(proposals)} landmark(s) from mask interfaces")
        return proposals

    def apply_refinement(self, subtract_auxiliary: bool) -> SegmentationResult:
        assert self.ct is not None and self.ai is not None
        aux = np.asarray(self.auxiliary.array) if (subtract_auxiliary and self.auxiliary is not None) else None
        refined, steps = refine_labels(np.asarray(self.ai.array), self.ct.image, self.landmarks, subtract_aux=aux)
        self.refined = labels_from_array(refined, self.ct.image, self.ai, MASK_KIND_REFINED)
        self.refined.provenance["refinement"] = "landmark planes" + (" + auxiliary vessel labels" if aux is not None else "")
        self.refinement_log = steps
        removed = sum(s.removed_ml for s in steps)
        self.log(f"Refinement applied with {len(self.landmarks)} landmark(s); {removed:.1f} mL removed in total")
        return self.refined
