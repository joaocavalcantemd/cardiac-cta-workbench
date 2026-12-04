"""Anatomical landmarks and boundary planes in LPS patient coordinates.

A landmark is a set of points (an annulus or ostium contour, or a single
point). With three or more points a best-fit plane is defined by SVD; the
plane is what drives segmentation refinement.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cardiac_cta.geometry.coords import lps_to_ras, ras_to_lps

STATUS_PROPOSED = "auto-proposed"
STATUS_EDITED = "edited"
STATUS_VALIDATED = "validated"
STATUS_MANUAL = "manual"


@dataclass(frozen=True)
class LandmarkKind:
    kind: str
    name: str
    clips: tuple[str, ...]  # structures whose mask is limited by this plane
    between: tuple[str, str] | None  # pair of structures whose interface proposes this plane
    multiple: bool = False  # several instances allowed (e.g. pulmonary vein ostia)


KINDS: tuple[LandmarkKind, ...] = (
    LandmarkKind("mitral", "Mitral annulus", ("LV", "MYO", "LA"), ("LA", "LV")),
    LandmarkKind("tricuspid", "Tricuspid annulus", ("RV", "RA"), ("RA", "RV")),
    LandmarkKind("aortic", "Aortic annulus", ("LV",), ("LV", "AO")),
    LandmarkKind("pulmonary", "Pulmonary annulus", ("RV",), ("RV", "PA")),
    LandmarkKind("pv_ostium", "Pulmonary vein ostium", ("LA",), ("LA", "PV"), multiple=True),
    LandmarkKind("laa_ostium", "Left atrial appendage ostium", ("LA",), ("LA", "LAA")),
    LandmarkKind("svc_junction", "SVC-RA junction", ("RA",), ("RA", "SVC")),
    LandmarkKind("ivc_junction", "IVC-RA junction", ("RA",), ("RA", "IVC")),
)
KINDS_BY_ID = {k.kind: k for k in KINDS}
ANNULUS_KINDS = ("mitral", "tricuspid", "aortic", "pulmonary")


@dataclass
class Plane:
    point: np.ndarray  # centroid, LPS mm
    normal: np.ndarray  # unit vector
    radius: float  # max in-plane distance of the defining points from the centroid (mm)
    rms: float  # RMS out-of-plane residual of the defining points (mm)

    def signed_distance(self, points_lps: np.ndarray) -> np.ndarray:
        return (np.asarray(points_lps, dtype=float) - self.point) @ self.normal


def fit_plane(points: np.ndarray) -> Plane:
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < 3:
        raise ValueError("A plane needs at least three points.")
    centroid = pts.mean(axis=0)
    _, s, vt = np.linalg.svd(pts - centroid)
    if s[1] < 1e-6:
        raise ValueError("The points are collinear; a plane is undefined.")
    normal = vt[2] / np.linalg.norm(vt[2])
    resid = (pts - centroid) @ normal
    inplane = (pts - centroid) - np.outer(resid, normal)
    return Plane(
        point=centroid,
        normal=normal,
        radius=float(np.max(np.linalg.norm(inplane, axis=1))),
        rms=float(np.sqrt(np.mean(resid**2))),
    )


_ids = itertools.count(1)


@dataclass
class Landmark:
    kind: str
    points_lps: list[np.ndarray] = field(default_factory=list)
    status: str = STATUS_MANUAL
    confidence: float | None = None
    label: str = ""
    uid: int = field(default_factory=lambda: next(_ids))
    enabled: bool = True  # used for refinement
    interface_rms_mm: float | None = None  # out-of-plane RMS of the mask interface a proposal was fitted to

    @property
    def spec(self) -> LandmarkKind:
        return KINDS_BY_ID[self.kind]

    @property
    def title(self) -> str:
        return self.label or self.spec.name

    def plane(self) -> Plane | None:
        if len(self.points_lps) < 3:
            return None
        try:
            return fit_plane(np.array(self.points_lps))
        except ValueError:
            return None

    def mark_edited(self) -> None:
        if self.status in (STATUS_PROPOSED, STATUS_VALIDATED):
            self.status = STATUS_EDITED

    def to_dict(self) -> dict:
        plane = self.plane()
        return {
            "kind": self.kind,
            "name": self.title,
            "status": self.status,
            "confidence": None if self.confidence is None else round(float(self.confidence), 3),
            "enabled_for_refinement": self.enabled,
            "interface_fit_rms_mm": None if self.interface_rms_mm is None else round(float(self.interface_rms_mm), 3),
            "points_lps_mm": [[round(float(v), 3) for v in p] for p in self.points_lps],
            "points_ras_mm": [[round(float(v), 3) for v in lps_to_ras(p)] for p in self.points_lps],
            "plane": None
            if plane is None
            else {
                "centroid_lps_mm": [round(float(v), 3) for v in plane.point],
                "normal_lps": [round(float(v), 5) for v in plane.normal],
                "radius_mm": round(plane.radius, 2),
                "rms_residual_mm": round(plane.rms, 3),  # of the landmark points themselves
                "diameter_mm": round(2 * plane.radius, 1),
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Landmark":
        if data.get("points_lps_mm") is not None:
            pts = [np.array(p, dtype=float) for p in data["points_lps_mm"]]
        else:
            pts = [ras_to_lps(np.array(p, dtype=float)) for p in data.get("points_ras_mm", [])]
        return cls(
            kind=data["kind"],
            points_lps=pts,
            status=data.get("status", STATUS_MANUAL),
            confidence=data.get("confidence"),
            label=data.get("name", "") if data.get("name") != KINDS_BY_ID[data["kind"]].name else "",
            enabled=data.get("enabled_for_refinement", True),
        )


def save_landmarks(path: Path, landmarks: list[Landmark], extra: dict | None = None) -> None:
    payload = {
        "coordinate_system": "DICOM LPS (millimetres); RAS copies provided for convenience",
        "landmarks": [lm.to_dict() for lm in landmarks],
        **(extra or {}),
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_landmarks(path: Path) -> list[Landmark]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Landmark.from_dict(d) for d in data.get("landmarks", [])]
