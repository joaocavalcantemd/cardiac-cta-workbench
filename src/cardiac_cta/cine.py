"""Cine (play-through) of a segmented multiphase series.

Every analysed phase is put on one shared display grid (the first phase's), cropped to the heart with a margin so
that 20 phases fit comfortably in memory, together with its refined chamber labels. The viewer then swaps frames
without resetting the crosshair, rotation or zoom.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import SimpleITK as sitk

from cardiac_cta.geometry.mpr import DisplayGrid, to_display_grid

CROP_MARGIN_MM = 30.0
REFINED_FILE = "segmentation_refined_labels.nii.gz"
MODEL_FILE = "model_output.nii.gz"


@dataclass
class CineFrame:
    index: int  # index into the 4D panel's phase list
    label: str
    ct: np.ndarray  # (k, j, i) int16 on the cine grid
    labels: np.ndarray  # (k, j, i) uint8 refined chamber labels
    surfaces: dict = field(default_factory=dict)  # code -> vtkPolyData (3D view), optional


@dataclass
class Cine:
    grid: DisplayGrid
    frames: list[CineFrame]

    def nbytes(self) -> int:
        return sum(f.ct.nbytes + f.labels.nbytes for f in self.frames)


def heart_box(labels_kji: np.ndarray, spacing, margin_mm: float = CROP_MARGIN_MM) -> tuple[slice, slice, slice]:
    """(k, j, i) slices of the labelled region plus a margin; the whole volume when nothing is labelled."""
    nz = np.nonzero(labels_kji)
    if not nz[0].size:
        return tuple(slice(0, n) for n in labels_kji.shape)  # type: ignore[return-value]
    sp_kji = np.asarray(spacing, dtype=float)[::-1]
    out = []
    for axis, idx in enumerate(nz):
        m = int(np.ceil(margin_mm / sp_kji[axis]))
        out.append(slice(max(0, int(idx.min()) - m), min(labels_kji.shape[axis], int(idx.max()) + m + 1)))
    return tuple(out)  # type: ignore[return-value]


def heart_centre(labels_kji: np.ndarray, code: int) -> tuple[int, int, int] | None:
    """(i, j, k) voxel at the centre of ``code`` (e.g. the LV), else of all labels; None when nothing is labelled."""
    for mask in (labels_kji == code, labels_kji > 0):
        nz = np.argwhere(mask)
        if nz.size:
            k, j, i = np.rint(nz.mean(axis=0)).astype(int)
            return int(i), int(j), int(k)
    return None


def _labels_for(run_dir: Path) -> sitk.Image:
    path = run_dir / REFINED_FILE
    if not path.exists():
        path = run_dir / MODEL_FILE
    return sitk.ReadImage(str(path))


def build_cine(
    items: list[tuple[int, str, object, Path]],
    load_ct: Callable[[object], sitk.Image],
    *,
    surfaces: Callable[[np.ndarray, DisplayGrid], dict] | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    margin_mm: float = CROP_MARGIN_MM,
) -> Cine:
    """``items`` = (phase index, label, series info, run folder) for each analysed phase, in cycle order.

    ``load_ct(info)`` returns the phase's CT as a SimpleITK image. The crop box comes from the first phase's labels
    (the heart moves far less than the margin over the cycle).
    """
    if not items:
        raise ValueError("No segmented phases to play.")
    reference = None
    box = None
    grid = None
    frames: list[CineFrame] = []
    for n, (idx, label, info, run_dir) in enumerate(items):
        if cancelled and cancelled():
            raise RuntimeError("Cancelled")
        ct = load_ct(info)
        if reference is None:
            disp, exact = to_display_grid(ct, is_label=False)
            reference = disp
        else:
            disp, exact = to_display_grid(ct, is_label=False, reference=reference)
        lab, _ = to_display_grid(_labels_for(Path(run_dir)), is_label=True, reference=reference)
        ct_arr = sitk.GetArrayViewFromImage(disp)
        lab_arr = sitk.GetArrayViewFromImage(lab)
        if box is None:
            box = heart_box(lab_arr, reference.GetSpacing(), margin_mm)
            start = np.array([box[2].start, box[1].start, box[0].start], dtype=float)
            grid = DisplayGrid(
                origin=np.array(reference.GetOrigin(), dtype=float) + np.array(reference.GetSpacing()) * start,
                spacing=np.array(reference.GetSpacing(), dtype=float),
                size=(box[2].stop - box[2].start, box[1].stop - box[1].start, box[0].stop - box[0].start),
                exact=exact,
            )
        # Always copy: when the crop covers the whole volume, slicing alone returns a view of SimpleITK's buffer,
        # which is freed below (that crashed the app when the heart filled the field of view).
        ct_c = np.array(ct_arr[box], dtype=np.int16, order="C", copy=True)
        lab_c = np.array(lab_arr[box], dtype=np.uint8, order="C", copy=True)
        frame = CineFrame(idx, label, ct_c, lab_c)
        if surfaces is not None:
            try:
                frame.surfaces = surfaces(lab_c, grid)
            except Exception:  # noqa: BLE001 - the 3D view is optional
                frame.surfaces = {}
        frames.append(frame)
        del ct, disp, lab, ct_arr, lab_arr
        if progress:
            progress(n + 1, len(items))
    return Cine(grid, frames)
