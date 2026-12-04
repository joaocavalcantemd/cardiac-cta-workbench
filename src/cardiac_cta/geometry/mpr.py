"""True orthogonal MPR in patient space.

The CT is placed on a *display grid*: an image whose direction matrix is the
identity in LPS, so that array axes (i, j, k) run exactly along patient
left, posterior and superior. Axial, coronal and sagittal planes are then
planes of constant k, j and i, i.e. true orthogonal patient-space planes.

* Axis-aligned acquisitions (including prone or feet-first stacks whose
  direction is a signed permutation) are reoriented exactly, without
  interpolation.
* Oblique acquisitions are resampled with linear interpolation (CT) or
  nearest-neighbour (labels) onto an isotropic grid covering the volume.

Quantification always uses masks on the original CT grid, never the display grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

MAX_DISPLAY_VOXELS = 220_000_000


def direction_matrix(image: sitk.Image) -> np.ndarray:
    return np.array(image.GetDirection(), dtype=float).reshape(3, 3)


def is_identity_direction(image: sitk.Image, atol: float = 1e-4) -> bool:
    return bool(np.allclose(direction_matrix(image), np.eye(3), atol=atol))


def is_signed_permutation(matrix: np.ndarray, atol: float = 1e-4) -> bool:
    rounded = np.round(matrix)
    if not np.allclose(matrix, rounded, atol=atol):
        return False
    return bool(np.all(np.abs(rounded).sum(axis=0) == 1) and np.all(np.abs(rounded).sum(axis=1) == 1))


def physical_bounding_box(image: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    size = image.GetSize()
    corners = []
    for i in (0, max(size[0] - 1, 0)):
        for j in (0, max(size[1] - 1, 0)):
            for k in (0, max(size[2] - 1, 0)):
                corners.append(image.TransformIndexToPhysicalPoint((int(i), int(j), int(k))))
    points = np.array(corners, dtype=float)
    return points.min(axis=0), points.max(axis=0)


def oblique_reference_grid(image: sitk.Image) -> sitk.Image:
    mins, maxs = physical_bounding_box(image)
    spacing = max(float(np.min(image.GetSpacing())), 1e-3)
    extent = np.maximum(maxs - mins, 0.0)
    size = np.maximum(1, np.floor(extent / spacing + 1e-6).astype(int) + 1)
    while int(np.prod(size.astype(np.int64))) > MAX_DISPLAY_VOXELS:
        spacing *= 1.15
        size = np.maximum(1, np.floor(extent / spacing + 1e-6).astype(int) + 1)
    grid = sitk.Image([int(v) for v in size], sitk.sitkUInt8)
    grid.SetOrigin(tuple(float(v) for v in mins))
    grid.SetSpacing((spacing, spacing, spacing))
    grid.SetDirection(tuple(np.eye(3).ravel()))
    return grid


def same_geometry(a: sitk.Image, b: sitk.Image) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-5)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-5)
    )


def geometry_problems(reference: sitk.Image, other: sitk.Image) -> list[str]:
    problems: list[str] = []
    if reference.GetSize() != other.GetSize():
        problems.append(f"size {tuple(other.GetSize())} differs from CT {tuple(reference.GetSize())}")
    if not np.allclose(reference.GetSpacing(), other.GetSpacing(), atol=1e-4):
        problems.append("voxel spacing differs from the CT")
    if not np.allclose(reference.GetOrigin(), other.GetOrigin(), atol=1e-3):
        problems.append("origin differs from the CT")
    if not np.allclose(reference.GetDirection(), other.GetDirection(), atol=1e-4):
        problems.append("direction cosines differ from the CT")
    return problems


def resample_like(image: sitk.Image, reference: sitk.Image, *, is_label: bool, default_value: float) -> sitk.Image:
    """Resample onto ``reference``'s grid. Labels use nearest neighbour so label values are preserved."""
    if same_geometry(image, reference):
        return image
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    out_type = image.GetPixelID() if is_label else sitk.sitkInt16
    return sitk.Resample(image, reference, sitk.Transform(), interpolator, float(default_value), out_type)


@dataclass
class DisplayGrid:
    """Identity-direction LPS grid. Index (i, j, k) maps to origin + spacing * index."""

    origin: np.ndarray
    spacing: np.ndarray
    size: tuple[int, int, int]  # (nx, ny, nz)
    exact: bool  # True when no interpolation was needed

    @classmethod
    def from_image(cls, image: sitk.Image, exact: bool) -> "DisplayGrid":
        assert is_identity_direction(image)
        return cls(
            origin=np.array(image.GetOrigin(), dtype=float),
            spacing=np.array(image.GetSpacing(), dtype=float),
            size=tuple(int(v) for v in image.GetSize()),  # type: ignore[arg-type]
            exact=exact,
        )

    def index_to_lps(self, ijk) -> np.ndarray:
        return self.origin + self.spacing * np.asarray(ijk, dtype=float)

    def lps_to_continuous_index(self, lps) -> np.ndarray:
        return (np.asarray(lps, dtype=float) - self.origin) / self.spacing

    def lps_to_index(self, lps) -> tuple[int, int, int]:
        idx = np.rint(self.lps_to_continuous_index(lps)).astype(int)
        idx = np.clip(idx, 0, np.array(self.size) - 1)
        return int(idx[0]), int(idx[1]), int(idx[2])

    def clamp_lps(self, lps) -> np.ndarray:
        return self.index_to_lps(self.lps_to_index(lps))

    def center_lps(self) -> np.ndarray:
        """Centre of the volume, snapped to a voxel centre."""
        return self.index_to_lps((np.array(self.size) - 1) // 2)


def to_display_grid(image: sitk.Image, *, is_label: bool = False, reference: sitk.Image | None = None) -> tuple[sitk.Image, bool]:
    """Return (identity-direction image, exact).

    With ``reference`` (an existing display-grid image) the input is resampled
    onto that exact grid, which is how masks are aligned to the CT display.
    """
    default = 0.0 if is_label else -1024.0
    if reference is not None:
        if same_geometry(image, reference):
            return image, True
        oriented = image
        if is_signed_permutation(direction_matrix(image)):
            oriented = sitk.DICOMOrient(image, "LPS")
            if same_geometry(oriented, reference):
                return oriented, True
        return resample_like(oriented, reference, is_label=is_label, default_value=default), False
    if is_identity_direction(image):
        return image, True
    if is_signed_permutation(direction_matrix(image)):
        oriented = sitk.DICOMOrient(image, "LPS")
        # DICOMOrient leaves a numerically exact identity; normalise to avoid -0.0 / rounding noise.
        oriented.SetDirection(tuple(np.eye(3).ravel()))
        return oriented, True
    grid = oblique_reference_grid(image)
    return resample_like(image, grid, is_label=is_label, default_value=default), False


# Plane conventions (radiological display) --------------------------------------------------------

PLANES = ("axial", "coronal", "sagittal")

# For each plane: the grid axis that is fixed, the axis drawn horizontally, the axis drawn
# vertically, and whether the vertical axis is flipped (so superior is at the top).
PLANE_AXES = {
    "axial": {"fixed": 2, "h": 0, "v": 1, "flip_v": False},  # rows anterior->posterior, cols right->left
    "coronal": {"fixed": 1, "h": 0, "v": 2, "flip_v": True},  # rows superior->inferior, cols right->left
    "sagittal": {"fixed": 0, "h": 1, "v": 2, "flip_v": True},  # rows superior->inferior, cols anterior->posterior
}

ORIENTATION_MARKERS = {
    "axial": {"left": "R", "right": "L", "top": "A", "bottom": "P"},
    "coronal": {"left": "R", "right": "L", "top": "S", "bottom": "I"},
    "sagittal": {"left": "A", "right": "P", "top": "S", "bottom": "I"},
}


def extract_slice(volume_kji: np.ndarray, plane: str, index: int) -> np.ndarray:
    """Return the 2D display image (row, col) of a [k, j, i] array on the display grid."""
    if plane == "axial":
        return volume_kji[index, :, :]
    if plane == "coronal":
        return volume_kji[::-1, index, :]
    if plane == "sagittal":
        return volume_kji[::-1, :, index]
    raise ValueError(f"Unknown plane {plane}")


def ijk_to_display(plane: str, ijk, size) -> tuple[float, float]:
    """Grid index (i, j, k) -> (col, row) on the plane's display image (continuous)."""
    i, j, k = (float(v) for v in ijk)
    nz = size[2]
    if plane == "axial":
        return i, j
    if plane == "coronal":
        return i, (nz - 1) - k
    if plane == "sagittal":
        return j, (nz - 1) - k
    raise ValueError(f"Unknown plane {plane}")


def display_to_ijk(plane: str, col: float, row: float, fixed: float, size) -> np.ndarray:
    nz = size[2]
    if plane == "axial":
        return np.array([col, row, fixed], dtype=float)
    if plane == "coronal":
        return np.array([col, fixed, (nz - 1) - row], dtype=float)
    if plane == "sagittal":
        return np.array([fixed, col, (nz - 1) - row], dtype=float)
    raise ValueError(f"Unknown plane {plane}")


def pixel_size_mm(plane: str, spacing) -> tuple[float, float]:
    """(width, height) in mm of one display pixel."""
    sx, sy, sz = (float(v) for v in spacing)
    if plane == "axial":
        return sx, sy
    if plane == "coronal":
        return sx, sz
    if plane == "sagittal":
        return sy, sz
    raise ValueError(f"Unknown plane {plane}")


def apply_window(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    """Map HU to uint8 grey levels. Width is at least 1 HU."""
    width = max(float(width), 1.0)
    low = float(center) - width / 2.0
    scaled = (hu.astype(np.float32) - low) * (255.0 / width)
    return np.clip(scaled, 0, 255).astype(np.uint8)
