"""Export of masks, measurements, quality control, landmarks and provenance.

No patient identifiers are written. The study is referred to by a
non-reversible pseudonym derived from its UIDs.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import SimpleITK as sitk
from openpyxl import Workbook
from openpyxl.styles import Font

from cardiac_cta.labels import BY_KEY, STRUCTURES
from cardiac_cta.landmarks.model import Landmark
from cardiac_cta.quant.volumes import Measurement, QCFlag, compute_measurements, lv_mass_g, quality_flags
from cardiac_cta.segmentation.result import SegmentationResult
from cardiac_cta.version import APPLICATION_NAME, MYOCARDIAL_DENSITY_G_PER_ML, RESEARCH_DISCLAIMER, __version__

MASS_NOTE = (
    f"Estimated LV myocardial mass = LV myocardial volume x {MYOCARDIAL_DENSITY_G_PER_ML} g/mL (assumed density). "
    "LV myocardium as delineated by the model (label heart_myocardium); papillary muscles and trabeculations "
    "follow the model's convention, which is not specified as included or excluded."
)
VOLUME_NOTE = (
    "Volumes = voxel count x voxel volume on the original CT grid, single cardiac phase. These are raw "
    "segmentation-derived volumes, not functional measurements (no EDV/ESV/SV/EF from one phase)."
)


def measurement_rows(result: SegmentationResult, label: str) -> list[dict]:
    keys = tuple(k for k in ("LV", "RV", "LA", "RA", "MYO", "AO", "PA", "HEART", "LAA", "PV", "SVC", "IVC") if k in result.model.label_map.values())
    ms: list[Measurement] = compute_measurements(result.labels, keys)
    rows = [
        {
            "segmentation": label,
            "structure_key": m.key,
            "structure": m.name,
            "quantity": "volume",
            "value": round(m.volume_ml, 2),
            "unit": "mL",
            "voxels": m.voxels,
            "type": m.kind,
        }
        for m in ms
    ]
    mass = lv_mass_g(ms)
    if mass is not None:
        rows.append(
            {
                "segmentation": label,
                "structure_key": "MYO",
                "structure": "Estimated LV myocardial mass",
                "quantity": "mass",
                "value": round(mass, 1),
                "unit": "g",
                "voxels": next(m.voxels for m in ms if m.key == "MYO"),
                "type": f"Derived: volume x {MYOCARDIAL_DENSITY_G_PER_ML} g/mL",
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _sheet(wb: Workbook, title: str, rows: list[dict], first: bool = False):
    ws = wb.active if first else wb.create_sheet()
    ws.title = title
    if not rows:
        ws.append(["(none)"])
        return ws
    headers = list(rows[0].keys())
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for r in rows:
        ws.append([r.get(h) if not isinstance(r.get(h), (list, dict)) else json.dumps(r.get(h)) for h in headers])
    for col in ws.columns:
        width = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 80)
    return ws


def export_results(
    out_dir: Path,
    *,
    pseudonym: str,
    ct: sitk.Image,
    ai: SegmentationResult,
    refined: SegmentationResult | None = None,
    auxiliary: SegmentationResult | None = None,
    landmarks: list[Landmark] | None = None,
    refinement_log: list | None = None,
    processing_log: str = "",
    include_ct: bool = False,
    per_structure_masks: bool = True,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    def save(img: sitk.Image, name: str) -> None:
        path = out_dir / name
        sitk.WriteImage(img, str(path), useCompression=True)
        written[name] = path

    # Original model output, byte for byte
    if ai.raw_output_path and Path(ai.raw_output_path).exists():
        dst = out_dir / f"model_output_original_{ai.model.task}.nii.gz"
        shutil.copyfile(ai.raw_output_path, dst)
        written[dst.name] = dst
    save(ai.labels, "segmentation_AI_labels.nii.gz")
    if refined is not None:
        save(refined.labels, "segmentation_refined_labels.nii.gz")
    if auxiliary is not None:
        save(auxiliary.labels, "segmentation_auxiliary_labels.nii.gz")
        if auxiliary.raw_output_path and Path(auxiliary.raw_output_path).exists():
            dst = out_dir / f"model_output_original_{auxiliary.model.task}.nii.gz"
            shutil.copyfile(auxiliary.raw_output_path, dst)
            written[dst.name] = dst
    if per_structure_masks:
        for res, folder in ((ai, "masks_AI"), (refined, "masks_refined")):
            if res is None:
                continue
            (out_dir / folder).mkdir(exist_ok=True)
            for key in res.present_keys():
                mask = sitk.Cast(res.labels == BY_KEY[key].code, sitk.sitkUInt8)
                save(mask, f"{folder}/{key}.nii.gz")
    if include_ct:
        save(ct, "ct_HU.nii.gz")

    rows = measurement_rows(ai, "AI (raw)")
    if refined is not None:
        rows += measurement_rows(refined, "Refined (landmark planes)")
    if auxiliary is not None:
        rows += measurement_rows(auxiliary, f"Auxiliary ({auxiliary.model.task})")

    qc: list[QCFlag] = quality_flags(ai.labels, ai.model.expected_keys, ai.geometry_notes)
    qc_rows = [{"segmentation": "AI (raw)", **asdict(f)} for f in qc]
    if refined is not None:
        qc_rows += [{"segmentation": "Refined", **asdict(f)} for f in quality_flags(refined.labels, refined.model.expected_keys)]

    lm_rows = []
    for lm in landmarks or []:
        d = lm.to_dict()
        lm_rows.append(
            {
                "name": d["name"],
                "kind": d["kind"],
                "status": d["status"],
                "confidence": d["confidence"],
                "points": len(d["points_lps_mm"]),
                "plane_centroid_lps_mm": d["plane"]["centroid_lps_mm"] if d["plane"] else None,
                "plane_normal_lps": d["plane"]["normal_lps"] if d["plane"] else None,
                "diameter_mm": d["plane"]["diameter_mm"] if d["plane"] else None,
                "interface_fit_rms_mm": d["interface_fit_rms_mm"],
            }
        )

    provenance = {
        "application": APPLICATION_NAME,
        "application_version": __version__,
        "disclaimer": RESEARCH_DISCLAIMER,
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_pseudonym": pseudonym,
        "ct_geometry": {
            "size_ijk": list(ct.GetSize()),
            "spacing_mm": list(ct.GetSpacing()),
            "origin_lps_mm": list(ct.GetOrigin()),
            "direction_lps": list(ct.GetDirection()),
        },
        "ai_model": {
            "id": ai.model.id,
            "name": ai.model.name,
            "task": ai.model.task,
            "citation": ai.model.citation,
            "license": ai.model.license_summary,
            **ai.provenance,
        },
        "auxiliary_model": None if auxiliary is None else {"id": auxiliary.model.id, **auxiliary.provenance},
        "geometry_verification": ai.geometry_notes,
        "volume_method": VOLUME_NOTE,
        "lv_mass_method": MASS_NOTE,
        "refinement": [asdict(s) for s in refinement_log or []],
        "label_legend": {str(s.code): {"key": s.key, "name": s.name, "rgb": list(s.color)} for s in STRUCTURES},
    }

    _write_csv(out_dir / "measurements.csv", rows)
    written["measurements.csv"] = out_dir / "measurements.csv"
    _write_csv(out_dir / "quality_control.csv", qc_rows)
    written["quality_control.csv"] = out_dir / "quality_control.csv"

    wb = Workbook()
    _sheet(wb, "Measurements", rows, first=True)
    _sheet(wb, "Quality control", qc_rows)
    _sheet(wb, "Landmarks", lm_rows)
    _sheet(
        wb,
        "Methods",
        [
            {"item": "Application", "value": f"{APPLICATION_NAME} {__version__}"},
            {"item": "Disclaimer", "value": RESEARCH_DISCLAIMER},
            {"item": "Study pseudonym", "value": pseudonym},
            {"item": "AI model", "value": f"{ai.model.name} (task {ai.model.task})"},
            {"item": "Upstream versions", "value": json.dumps(ai.provenance.get("versions", {}))},
            {"item": "Volumes", "value": VOLUME_NOTE},
            {"item": "LV mass", "value": MASS_NOTE},
            {"item": "Model licence", "value": ai.model.license_summary},
            {"item": "Citation", "value": ai.model.citation},
        ],
    )
    wb.save(out_dir / "measurements.xlsx")
    written["measurements.xlsx"] = out_dir / "measurements.xlsx"

    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    written["provenance.json"] = out_dir / "provenance.json"
    if landmarks:
        from cardiac_cta.landmarks.model import save_landmarks

        save_landmarks(out_dir / "landmarks.json", landmarks, {"study_pseudonym": pseudonym})
        written["landmarks.json"] = out_dir / "landmarks.json"
    if processing_log:
        (out_dir / "processing_log.txt").write_text(processing_log, encoding="utf-8")
        written["processing_log.txt"] = out_dir / "processing_log.txt"
    return written
