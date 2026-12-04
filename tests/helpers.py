"""Hand-built label images for quantification, export and refinement tests (never presented as AI output)."""

import numpy as np
import SimpleITK as sitk

from cardiac_cta.labels import BY_KEY


def ct_like(shape_kji=(40, 50, 60), spacing=(0.8, 0.8, 1.0), origin=(-24.0, -20.0, -20.0)):
    arr = np.full(shape_kji, -1000, dtype=np.int16)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


def box_labels(ct: sitk.Image, boxes: dict) -> sitk.Image:
    """boxes: key -> (k0, k1, j0, j1, i0, i1) half-open index ranges."""
    arr = np.zeros(sitk.GetArrayViewFromImage(ct).shape, dtype=np.uint8)
    for key, (k0, k1, j0, j1, i0, i1) in boxes.items():
        arr[k0:k1, j0:j1, i0:i1] = BY_KEY[key].code
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ct)
    return img
