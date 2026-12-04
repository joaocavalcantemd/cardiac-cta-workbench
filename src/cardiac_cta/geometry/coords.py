"""Patient coordinate systems.

DICOM and SimpleITK use LPS: +x toward the patient's left, +y posterior,
+z superior. The application also reports RAS (+x right, +y anterior,
+z superior), the NIfTI / 3D Slicer convention. Conversion negates x and y.
"""

from __future__ import annotations

import numpy as np


def lps_to_ras(point) -> np.ndarray:
    p = np.asarray(point, dtype=np.float64)
    out = p.copy()
    out[..., 0] = -p[..., 0]
    out[..., 1] = -p[..., 1]
    return out


def ras_to_lps(point) -> np.ndarray:
    return lps_to_ras(point)


def format_point(lps) -> str:
    ras = lps_to_ras(lps)
    return f"RAS ({ras[0]:.1f}, {ras[1]:.1f}, {ras[2]:.1f}) mm"
