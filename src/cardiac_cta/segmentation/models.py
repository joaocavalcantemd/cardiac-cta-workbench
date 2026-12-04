"""Segmentation model registry.

A model is described declaratively (task, label mapping, licence) and run by
an engine. The only engine today is TotalSegmentator (nnU-Net), executed in a
separate worker process. A new model (for example CardiacCTExplorer) is added
by registering another ModelSpec and, if needed, another engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    engine: str
    task: str
    description: str
    label_map: dict[int, str]  # model output value -> structure key
    weight_ids: tuple[int, ...]  # TotalSegmentator task ids whose weights must be present
    requires_license: bool
    license_summary: str
    license_url: str
    citation: str
    roi_subset: tuple[str, ...] | None = None
    output_names: dict[int, str] = field(default_factory=dict)  # model output value -> upstream class name
    expected_keys: tuple[str, ...] = ()


TS_CITATION = (
    "Wasserthal J. et al. TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images. "
    "Radiology: Artificial Intelligence 2023;5(5):e230024."
)

HEARTCHAMBERS_HIGHRES = ModelSpec(
    id="ts_heartchambers_highres",
    name="TotalSegmentator heartchambers_highres",
    engine="totalsegmentator",
    task="heartchambers_highres",
    description=(
        "nnU-Net model for the four cardiac chambers, LV myocardium, aorta and pulmonary artery at "
        "high resolution. A coarse TotalSegmentator model (3 mm) first locates the heart for cropping."
    ),
    label_map={1: "MYO", 2: "LA", 3: "LV", 4: "RA", 5: "RV", 6: "AO", 7: "PA"},
    output_names={
        1: "heart_myocardium",
        2: "heart_atrium_left",
        3: "heart_ventricle_left",
        4: "heart_atrium_right",
        5: "heart_ventricle_right",
        6: "aorta",
        7: "pulmonary_artery",
    },
    weight_ids=(297, 301),
    requires_license=True,
    license_summary=(
        "The heartchambers_highres weights are licensed by the TotalSegmentator authors. They are free for "
        "non-commercial (academic) use with a personal licence number and require a paid licence for commercial "
        "use. The weights are not included with Cardiac CTA Workbench; they are downloaded from the "
        "TotalSegmentator licence server with your licence number. The cropping model (task 297) is "
        "downloaded from the TotalSegmentator GitHub releases (Apache-2.0)."
    ),
    license_url="https://backend.totalsegmentator.com/license-academic/",
    citation=TS_CITATION,
    expected_keys=("LV", "RV", "LA", "RA", "MYO"),
)

TOTAL_CARDIAC_VESSELS = ModelSpec(
    id="ts_total_cardiac",
    name="TotalSegmentator total (heart, LAA, pulmonary veins, SVC, IVC)",
    engine="totalsegmentator",
    task="total",
    description=(
        "Open-weight TotalSegmentator 'total' model restricted to cardiac structures: whole heart (not divided "
        "into chambers), aorta, left atrial appendage, pulmonary veins, SVC and IVC. Useful for atrial boundary "
        "refinement and as a licence-free check that inference works. It does NOT give chamber volumes."
    ),
    label_map={51: "HEART", 52: "AO", 53: "PV", 61: "LAA", 62: "SVC", 63: "IVC"},
    output_names={
        51: "heart",
        52: "aorta",
        53: "pulmonary_vein",
        61: "atrial_appendage_left",
        62: "superior_vena_cava",
        63: "inferior_vena_cava",
    },
    weight_ids=(297, 293),
    requires_license=False,
    license_summary=(
        "TotalSegmentator code and open weights are released under the Apache-2.0 licence. The weights are "
        "downloaded from the TotalSegmentator GitHub releases on first use."
    ),
    license_url="https://github.com/wasserth/TotalSegmentator",
    citation=TS_CITATION,
    roi_subset=("heart", "aorta", "pulmonary_vein", "atrial_appendage_left", "superior_vena_cava", "inferior_vena_cava"),
    expected_keys=("HEART", "AO"),
)

MODELS: tuple[ModelSpec, ...] = (HEARTCHAMBERS_HIGHRES, TOTAL_CARDIAC_VESSELS)
MODELS_BY_ID = {m.id: m for m in MODELS}
