"""Anatomical structures known to the application, independent of any model.

Each model maps its own output label values onto these structure keys. The
application label image uses ``Structure.code`` values, so overlays,
quantification and export do not depend on a particular model's numbering.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Structure:
    key: str
    code: int
    name: str
    color: tuple[int, int, int]
    chamber: bool = False  # one of the four cavities or LV myocardium (quantified)


STRUCTURES: tuple[Structure, ...] = (
    Structure("LV", 1, "Left ventricle (cavity)", (230, 60, 60), True),
    Structure("RV", 2, "Right ventricle (cavity)", (60, 120, 235), True),
    Structure("LA", 3, "Left atrium", (245, 150, 40), True),
    Structure("RA", 4, "Right atrium", (60, 200, 220), True),
    Structure("MYO", 5, "LV myocardium", (240, 220, 70), True),
    Structure("AO", 6, "Aorta", (200, 90, 200)),
    Structure("PA", 7, "Pulmonary artery", (120, 200, 90)),
    Structure("HEART", 8, "Heart (whole)", (255, 130, 160)),
    Structure("LAA", 9, "Left atrial appendage", (255, 200, 120)),
    Structure("PV", 10, "Pulmonary veins", (170, 110, 60)),
    Structure("SVC", 11, "Superior vena cava", (100, 160, 255)),
    Structure("IVC", 12, "Inferior vena cava", (60, 90, 180)),
)

BY_KEY = {s.key: s for s in STRUCTURES}
BY_CODE = {s.code: s for s in STRUCTURES}
CHAMBER_KEYS = ("LV", "RV", "LA", "RA", "MYO")


def lut_rgba(alpha: int = 255) -> "list[tuple[int, int, int, int]]":
    """256-entry RGBA lookup table indexed by structure code (0 is transparent)."""
    table = [(0, 0, 0, 0)] * 256
    for s in STRUCTURES:
        table[s.code] = (*s.color, alpha)
    return table
