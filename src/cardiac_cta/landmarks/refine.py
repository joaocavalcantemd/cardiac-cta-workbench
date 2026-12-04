"""Landmark proposal from AI masks and plane-based refinement of chamber masks.

Proposal: the interface between two adjacent structures (for example LA and
LV for the mitral annulus) is extracted from the AI masks, a plane is fitted
to it, and the outer rim of the interface is sampled as annulus points. These
proposals are marked "auto-proposed" and must be reviewed by the user.

Refinement: each enabled landmark plane removes the voxels of the structures
it limits that lie on the far side of the plane, inside a local cylinder
around the annulus/ostium (so a plane never cuts unrelated parts of a
chamber). Afterwards each refined structure keeps its largest connected
component. Raw AI masks are never modified; refinement writes a new mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from cardiac_cta.labels import BY_KEY
from cardiac_cta.landmarks.model import KINDS, STATUS_PROPOSED, Landmark, LandmarkKind, Plane, fit_plane

MIN_INTERFACE_VOXELS = 20
RING_POINTS = 8
CYLINDER_RADIUS_FACTOR = 1.5
CYLINDER_RADIUS_MARGIN_MM = 8.0
CYLINDER_DEPTH_MM = 60.0


def index_to_lps(image: sitk.Image, kji: np.ndarray) -> np.ndarray:
    """Vectorised index -> LPS for an array of (k, j, i) indices."""
    ijk = np.asarray(kji, dtype=float)[:, ::-1]
    direction = np.array(image.GetDirection(), dtype=float).reshape(3, 3)
    spacing = np.array(image.GetSpacing(), dtype=float)
    origin = np.array(image.GetOrigin(), dtype=float)
    return origin + (ijk * spacing) @ direction.T


def _bbox(mask: np.ndarray, margin: int = 2) -> tuple[slice, ...] | None:
    idx = np.nonzero(mask)
    if len(idx[0]) == 0:
        return None
    return tuple(
        slice(max(int(a.min()) - margin, 0), min(int(a.max()) + margin + 1, n)) for a, n in zip(idx, mask.shape)
    )


def interface_points(labels: np.ndarray, image: sitk.Image, a: str, b: str) -> list[np.ndarray]:
    """LPS points of A-voxels touching B, one array per connected interface patch (largest first)."""
    ca, cb = BY_KEY[a].code, BY_KEY[b].code
    box = _bbox(labels == ca, margin=2)
    if box is None:
        return []
    sub = labels[box]
    mask_a, mask_b = sub == ca, sub == cb
    if not mask_b.any():
        return []
    touch = mask_a & ndimage.binary_dilation(mask_b, structure=ndimage.generate_binary_structure(3, 1))
    patches, n = ndimage.label(touch, structure=np.ones((3, 3, 3)))
    out = []
    offset = np.array([s.start for s in box])
    for idx in range(1, n + 1):
        kji = np.argwhere(patches == idx) + offset
        if len(kji) >= MIN_INTERFACE_VOXELS:
            out.append(index_to_lps(image, kji))
    out.sort(key=len, reverse=True)
    return out


def ring_from_points(points: np.ndarray, n_ring: int = RING_POINTS) -> tuple[list[np.ndarray], Plane]:
    plane = fit_plane(points)
    rel = points - plane.point
    inplane = rel - np.outer(rel @ plane.normal, plane.normal)
    # In-plane basis
    u = inplane[np.argmax(np.linalg.norm(inplane, axis=1))]
    u = u / (np.linalg.norm(u) or 1.0)
    v = np.cross(plane.normal, u)
    angles = np.arctan2(inplane @ v, inplane @ u)
    radii = np.linalg.norm(inplane, axis=1)
    ring: list[np.ndarray] = []
    bins = np.linspace(-np.pi, np.pi, n_ring + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = np.nonzero((angles >= lo) & (angles < hi))[0]
        if len(sel) == 0:
            continue
        # Outer rim: the 90th-percentile radius in this sector (robust to single stray voxels).
        r_target = np.percentile(radii[sel], 90)
        best = sel[np.argmin(np.abs(radii[sel] - r_target))]
        ring.append(plane.point + inplane[best])
    return ring, plane


def heuristic_confidence(points: np.ndarray, plane: Plane) -> float:
    """0..1: penalises non-planar or tiny interfaces. Not a calibrated probability."""
    resid = (points - plane.point) @ plane.normal
    rms = float(np.sqrt(np.mean(resid**2)))
    planarity = float(np.clip(1.0 - rms / 6.0, 0.0, 1.0))
    size = float(np.clip(len(points) / 300.0, 0.0, 1.0))
    return round(0.7 * planarity + 0.3 * size, 3)


def propose_landmarks(labels: np.ndarray, image: sitk.Image, kinds: tuple[LandmarkKind, ...] = KINDS) -> list[Landmark]:
    proposals: list[Landmark] = []
    for spec in kinds:
        if spec.between is None:
            continue
        patches = interface_points(labels, image, *spec.between)
        if not patches:
            continue
        for n, pts in enumerate(patches if spec.multiple else patches[:1], start=1):
            try:
                ring, plane = ring_from_points(pts)
            except ValueError:
                continue
            if len(ring) < 3:
                continue
            resid = (pts - plane.point) @ plane.normal
            proposals.append(
                Landmark(
                    kind=spec.kind,
                    points_lps=ring,
                    status=STATUS_PROPOSED,
                    confidence=heuristic_confidence(pts, plane),
                    label=f"{spec.name} {n}" if spec.multiple else "",
                    interface_rms_mm=float(np.sqrt(np.mean(resid**2))),
                )
            )
    return proposals


@dataclass
class RefinementStep:
    landmark: str
    structure: str
    removed_voxels: int
    removed_ml: float
    note: str = ""


def refine_labels(
    labels: np.ndarray,
    image: sitk.Image,
    landmarks: list[Landmark],
    subtract_aux: np.ndarray | None = None,
) -> tuple[np.ndarray, list[RefinementStep]]:
    """Return a refined copy of ``labels`` (k, j, i) and a log of what each plane removed."""
    out = labels.copy()
    voxel_ml = float(np.prod(image.GetSpacing())) / 1000.0
    steps: list[RefinementStep] = []
    centroids: dict[str, np.ndarray] = {}
    touched: set[str] = set()

    if subtract_aux is not None:
        # Voxels the auxiliary model labels as LAA / pulmonary vein are removed from LA, SVC / IVC from RA.
        for chamber, vessels in (("LA", ("LAA", "PV")), ("RA", ("SVC", "IVC"))):
            code = BY_KEY[chamber].code
            vessel_mask = np.isin(subtract_aux, [BY_KEY[v].code for v in vessels])
            hit = (out == code) & vessel_mask
            n = int(hit.sum())
            if n:
                out[hit] = 0
                touched.add(chamber)
            steps.append(RefinementStep("vessel/appendage labels", chamber, n, n * voxel_ml, "+".join(vessels)))

    for lm in landmarks:
        if not lm.enabled:
            continue
        plane = lm.plane()
        if plane is None:
            steps.append(RefinementStep(lm.title, "-", 0, 0.0, "skipped: fewer than 3 points"))
            continue
        radius = max(plane.radius * CYLINDER_RADIUS_FACTOR, plane.radius + CYLINDER_RADIUS_MARGIN_MM)
        for key in lm.spec.clips:
            code = BY_KEY[key].code
            kji = np.argwhere(out == code)
            if len(kji) == 0:
                continue
            if key not in centroids:
                centroids[key] = index_to_lps(image, np.argwhere(labels == code)).mean(axis=0)
            normal = plane.normal.copy()
            side = float((centroids[key] - plane.point) @ normal)
            if abs(side) < 1.0:
                steps.append(RefinementStep(lm.title, key, 0, 0.0, "skipped: structure centre lies on the plane"))
                continue
            if side > 0:
                normal = -normal  # keep side is negative
            pts = index_to_lps(image, kji)
            rel = pts - plane.point
            d = rel @ normal
            radial = np.linalg.norm(rel - np.outer(d, normal), axis=1)
            remove = (d > 0) & (d < CYLINDER_DEPTH_MM) & (radial < radius)
            n = int(remove.sum())
            if n:
                r = kji[remove]
                out[r[:, 0], r[:, 1], r[:, 2]] = 0
                touched.add(key)
            steps.append(RefinementStep(lm.title, key, n, n * voxel_ml))

    for key in sorted(touched):
        code = BY_KEY[key].code
        mask = out == code
        lab, n = ndimage.label(mask)
        if n > 1:
            sizes = np.bincount(lab.ravel())[1:]
            keep = int(np.argmax(sizes)) + 1
            drop = mask & (lab != keep)
            k = int(drop.sum())
            out[drop] = 0
            steps.append(RefinementStep("connectivity", key, k, k * voxel_ml, "detached fragments removed"))
    return out, steps
