"""Multiphase (4D) analysis: per-phase chamber volumes, volume-time curves and ventricular function.

Each phase of a multiphase series is segmented independently with the chamber model and then limited by the
auto-proposed annular planes (the same refinement as a single phase). From the per-phase volumes:

* end-diastole (ED) and end-systole (ES) are proposed separately for each ventricle as the phases with the
  largest and smallest volume. The user can change them; the change is recorded.
* EDV, ESV, stroke volume (SV = EDV - ESV) and ejection fraction (EF = SV / EDV) are reported per ventricle only
  when the analysed phases cover enough of the cardiac cycle (see ``coverage_check``). They are never computed
  from a single phase.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from cardiac_cta.landmarks.model import ANNULUS_KINDS, KINDS_BY_ID
from cardiac_cta.landmarks.refine import propose_landmarks, refine_labels
from cardiac_cta.quant.volumes import compute_measurements, lv_mass_g
from cardiac_cta.segmentation.models import ModelSpec
from cardiac_cta.segmentation.result import MASK_KIND_REFINED, labels_from_array, load_model_output

VENTRICLES = ("LV", "RV")
CURVE_KEYS = ("LV", "RV", "LA", "RA")
VOLUME_KEYS = ("LV", "RV", "LA", "RA", "MYO")
MIN_PHASES_FOR_FUNCTION = 5
MIN_SPAN_PERCENT = 60.0  # analysed phases must spread over at least this much of the R-R interval
DEFAULT_STEP_PERCENT = 10.0


def run_folder(study_uid: str, series_uid: str) -> Path:
    """Where the per-phase results of one multiphase series live (shared by the app and the CLI, so either can
    resume or display the other's work). The name is a non-reversible hash of the UIDs."""
    import hashlib

    from cardiac_cta.paths import runs_dir

    tag = hashlib.sha256(f"4d|{study_uid}|{series_uid}".encode()).hexdigest()[:10]
    return runs_dir() / f"4D_{tag}"


def phase_dir(base: Path, percent: float | None, idx: int) -> Path:
    name = f"phase_{percent:05.1f}" if percent is not None else f"phase_{idx:03d}"
    return Path(base) / name.replace(".", "_")


def phase_percent(label: str | None) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", label or "")
    return float(m.group(1)) if m else None


def multiphase_groups(series: list) -> dict[str, list]:
    """Series UID -> its loadable phases (>= 3), sorted by % R-R (or label order when no % is known)."""
    groups: dict[str, list] = {}
    for s in series:
        if not s.is_loadable or not s.phase_label:
            continue
        groups.setdefault(s.series_uid, []).append(s)
    out = {}
    for uid, phases in groups.items():
        if len(phases) < 3:
            continue
        phases.sort(key=lambda s: (phase_percent(s.phase_label) is None, phase_percent(s.phase_label) or 0.0, s.phase_label))
        out[uid] = phases
    return out


def functional_group(groups: dict[str, list]) -> str | None:
    """The series to use for function: the multiphase series with the most phases (then the most images)."""
    if not groups:
        return None
    return max(groups, key=lambda uid: (len(groups[uid]), sum(p.n_slices for p in groups[uid])))


def function_summary(phases: list[PhaseResult], functions: dict[str, VentricleFunction]) -> dict:
    """Compact numbers for the study directory, batch table and saved sessions."""
    ok, _ = coverage_check(phases)
    out: dict = {"n_done": sum(p.status == "done" for p in phases), "n_phases": len(phases), "coverage_ok": ok}
    for k, f in functions.items():
        out[k] = {
            "ED": None if f.ed_index is None else phases[f.ed_index].label,
            "ES": None if f.es_index is None else phases[f.es_index].label,
            "EDV": None if f.edv is None else round(f.edv, 1),
            "ESV": None if f.esv is None else round(f.esv, 1),
            "SV": None if f.sv is None else round(f.sv, 1),
            "EF": None if f.ef is None else round(f.ef, 1),
            "adjusted": f.adjusted,
        }
    out["LV_mass_g"] = lv_mass_summary(phases, functions)
    out["regurgitation"] = regurgitation(functions)
    return out


def default_phase_selection(percents: list[float | None], step: float = DEFAULT_STEP_PERCENT) -> list[int]:
    """Indices of phases on a ``step`` % grid (0, 10, ... 90). Falls back to all phases when % is unknown."""
    if any(p is None for p in percents):
        return list(range(len(percents)))
    chosen = [i for i, p in enumerate(percents) if abs((p / step) - round(p / step)) < 1e-6]
    return chosen if len(chosen) >= MIN_PHASES_FOR_FUNCTION else list(range(len(percents)))


# Usual end-diastole (~0 / 90-95 %) and end-systole (~30-40 %) of the R-R interval, plus mid-diastole, so that the
# first 5 phases already cover the cycle (>= 60 %) and give a provisional EF.
PRIORITY_PERCENTS = (0.0, 35.0, 90.0, 70.0, 20.0)


def next_phase(percents: list[float | None], todo: list[int], done_volumes: dict[int, dict[str, float]]) -> int:
    """ED / ES first: the next phase to segment.

    1. phases nearest the usual ED / ES / mid-diastole positions (``PRIORITY_PERCENTS``);
    2. the unanalysed neighbours of the current largest / smallest LV and RV volumes (refines ED and ES);
    3. the rest, in cycle order.
    Without % R-R labels the phases are simply taken in order."""
    if not todo:
        raise ValueError("nothing left to do")
    if any(p is None for p in percents):
        return min(todo)
    analysed = [i for i in range(len(percents)) if i not in todo]
    for target in PRIORITY_PERCENTS:
        best = min(range(len(percents)), key=lambda i: abs(percents[i] - target))
        if best in todo:
            return best
    for k in VENTRICLES:
        vols = {i: v[k] for i, v in done_volumes.items() if v.get(k)}
        for j in neighbours_of_extremes(percents, analysed, vols):
            if j in todo:
                return j
    return min(todo, key=lambda i: percents[i])


def neighbours_of_extremes(percents: list[float], analysed: list[int], volumes: dict[int, float]) -> list[int]:
    """Unanalysed phases adjacent to the current maximum and minimum (to refine ED / ES after a coarse pass)."""
    if not volumes:
        return []
    order = sorted(range(len(percents)), key=lambda i: percents[i])
    pos = {i: n for n, i in enumerate(order)}
    extra = []
    for idx in (max(volumes, key=volumes.get), min(volumes, key=volumes.get)):
        for d in (-1, 1):
            j = order[(pos[idx] + d) % len(order)]
            if j not in analysed and j not in extra:
                extra.append(j)
    return extra


@dataclass
class PhaseResult:
    label: str
    percent: float | None
    status: str = "pending"  # pending | running | done | failed | skipped
    run_dir: str = ""
    volumes_raw: dict[str, float] = field(default_factory=dict)
    volumes: dict[str, float] = field(default_factory=dict)  # refined (final) volumes, mL
    lv_mass_g: float | None = None
    planes_found: list[str] = field(default_factory=list)
    seconds: float | None = None
    message: str = ""


@dataclass
class VentricleFunction:
    key: str
    ed_index: int | None = None
    es_index: int | None = None
    ed_auto: int | None = None
    es_auto: int | None = None
    edv: float | None = None
    esv: float | None = None
    sv: float | None = None
    ef: float | None = None  # percent

    @property
    def adjusted(self) -> bool:
        return (self.ed_index, self.es_index) != (self.ed_auto, self.es_auto)


def coverage_check(phases: list[PhaseResult]) -> tuple[bool, str]:
    done = [p for p in phases if p.status == "done"]
    if len(done) < MIN_PHASES_FOR_FUNCTION:
        return False, f"{len(done)} phase(s) analysed; at least {MIN_PHASES_FOR_FUNCTION} are needed for EDV/ESV/EF."
    pct = [p.percent for p in done if p.percent is not None]
    if len(pct) == len(done):
        span = max(pct) - min(pct)
        if span < MIN_SPAN_PERCENT:
            return False, f"Analysed phases span {span:.0f}% of R-R; at least {MIN_SPAN_PERCENT:.0f}% is needed."
    return True, ""


def ventricular_function(phases: list[PhaseResult], key: str, ed: int | None = None, es: int | None = None) -> VentricleFunction:
    """ED = largest and ES = smallest volume unless the user chose other phases (indices into ``phases``)."""
    vols = {i: p.volumes.get(key) for i, p in enumerate(phases) if p.status == "done" and p.volumes.get(key)}
    f = VentricleFunction(key)
    if not vols:
        return f
    f.ed_auto = max(vols, key=vols.get)
    f.es_auto = min(vols, key=vols.get)
    f.ed_index = ed if ed in vols else f.ed_auto
    f.es_index = es if es in vols else f.es_auto
    ok, _ = coverage_check(phases)
    if ok:
        f.edv, f.esv = vols[f.ed_index], vols[f.es_index]
        f.sv = f.edv - f.esv
        f.ef = 100.0 * f.sv / f.edv if f.edv > 0 else None
    return f


def postprocess_phase(model_output: Path, ct: sitk.Image, spec: ModelSpec, provenance: dict | None = None):
    """Model output -> (AI result, refined result, landmarks). Refinement uses the auto-proposed annular planes."""
    ai = load_model_output(model_output, ct, spec, provenance or {})
    arr = np.array(ai.array)
    landmarks = [lm for lm in propose_landmarks(arr, ct) if lm.kind in ANNULUS_KINDS]
    refined_arr, steps = refine_labels(arr, ct, landmarks)
    refined = labels_from_array(refined_arr, ct, ai, MASK_KIND_REFINED)
    refined.provenance["refinement"] = "auto-proposed annular planes (4D batch)"
    return ai, refined, landmarks, steps


def volumes_of(result) -> dict[str, float]:
    keys = tuple(k for k in VOLUME_KEYS if k in result.model.label_map.values())
    return {m.key: round(m.volume_ml, 2) for m in compute_measurements(result.labels, keys)}


def fill_phase_result(pr: PhaseResult, ai, refined, landmarks) -> PhaseResult:
    pr.volumes_raw = volumes_of(ai)
    pr.volumes = volumes_of(refined)
    ms = compute_measurements(refined.labels, ("MYO",))
    mass = lv_mass_g(ms)
    pr.lv_mass_g = None if mass is None else round(mass, 1)
    pr.planes_found = sorted({KINDS_BY_ID[lm.kind].name for lm in landmarks})
    pr.status = "done"
    return pr


def summary_rows(phases: list[PhaseResult], functions: dict[str, VentricleFunction]) -> tuple[list[dict], list[dict]]:
    phase_rows = []
    for i, p in enumerate(phases):
        row = {"phase": p.label, "percent_rr": p.percent, "status": p.status}
        for k in VOLUME_KEYS:
            row[f"{k}_ml"] = p.volumes.get(k)
        for k in VOLUME_KEYS:
            row[f"{k}_raw_ml"] = p.volumes_raw.get(k)
        row["lv_mass_g"] = p.lv_mass_g
        tags = [f"{k} {t}" for k, f in functions.items() for t, idx in (("ED", f.ed_index), ("ES", f.es_index)) if idx == i]
        row["marks"] = ", ".join(tags)
        row["inference_s"] = p.seconds
        phase_rows.append(row)
    masses = [p.lv_mass_g for p in phases if p.status == "done" and p.lv_mass_g]
    fn_rows = []
    for k, f in functions.items():
        fn_rows.append(
            {
                "ventricle": k,
                "ED_phase": None if f.ed_index is None else phases[f.ed_index].label,
                "ES_phase": None if f.es_index is None else phases[f.es_index].label,
                "selection": "adjusted by user" if f.adjusted else "automatic (max / min volume)",
                "EDV_ml": None if f.edv is None else round(f.edv, 1),
                "ESV_ml": None if f.esv is None else round(f.esv, 1),
                "SV_ml": None if f.sv is None else round(f.sv, 1),
                "EF_percent": None if f.ef is None else round(f.ef, 1),
                # LV mass (myocardial volume x 1.05 g/mL) at this ventricle's ED and ES phases, and over the cycle
                # LV mass belongs to the LV row only (at the LV's ED / ES phases and over the cycle)
                "LV_mass_at_ED_g": _mass_at(phases, f.ed_index) if k == "LV" else None,
                "LV_mass_at_ES_g": _mass_at(phases, f.es_index) if k == "LV" else None,
                "LV_mass_mean_g": (round(float(np.mean(masses)), 1) if masses else None) if k == "LV" else None,
                "LV_mass_range_g": (f"{min(masses):.1f}-{max(masses):.1f}" if masses else None) if k == "LV" else None,
            }
        )
    reg = regurgitation(functions) if coverage_check(phases)[0] else None
    for row in fn_rows:
        is_larger = reg is not None and row["ventricle"] == reg["larger"]
        row["regurgitant_volume_ml"] = reg["volume_ml"] if is_larger else None
        row["regurgitant_fraction_percent"] = reg["fraction_percent"] if is_larger else None
        row["regurgitation_formula"] = reg["formula"] if is_larger else None
    return phase_rows, fn_rows


REGURG_NOTE = (
    "Regurgitant volume = larger minus smaller ventricular stroke volume; regurgitant fraction = regurgitant volume / "
    "larger stroke volume. Valid only for a single regurgitant lesion (e.g. aortic or mitral regurgitation when LV SV "
    "> RV SV) without intracardiac shunt; not valid with left- and right-sided regurgitation together. Depends on the "
    "ED / ES phases chosen for each ventricle. Research use only."
)


def regurgitation(functions: dict[str, VentricleFunction]) -> dict | None:
    """Regurgitant volume and fraction from the difference of LV and RV stroke volumes (None without both SVs)."""
    lv, rv = functions.get("LV"), functions.get("RV")
    if lv is None or rv is None or lv.sv is None or rv.sv is None:
        return None
    larger, smaller = ("LV", "RV") if lv.sv >= rv.sv else ("RV", "LV")
    big = max(lv.sv, rv.sv)
    vol = abs(lv.sv - rv.sv)
    return {
        "larger": larger,
        "smaller": smaller,
        "volume_ml": round(vol, 1),
        "fraction_percent": round(100.0 * vol / big, 1) if big > 0 else None,
        "formula": f"{larger} SV - {smaller} SV; RF = RVol / {larger} SV",
    }


def _mass_at(phases: list[PhaseResult], idx: int | None) -> float | None:
    return None if idx is None else phases[idx].lv_mass_g


def lv_mass_summary(phases: list[PhaseResult], functions: dict[str, VentricleFunction]) -> dict:
    """LV mass at LV end-diastole (the usual reporting phase) and its mean over the analysed phases."""
    masses = [p.lv_mass_g for p in phases if p.status == "done" and p.lv_mass_g]
    lv = functions.get("LV")
    return {
        "at_ed": _mass_at(phases, lv.ed_index) if lv else None,
        "mean": round(float(np.mean(masses)), 1) if masses else None,
        "n": len(masses),
    }


def save_fourd(out_dir: Path, phases: list[PhaseResult], functions: dict[str, VentricleFunction], meta: dict) -> dict[str, Path]:
    from openpyxl import Workbook

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase_rows, fn_rows = summary_rows(phases, functions)
    ok, why = coverage_check(phases)
    written = {}
    for name, rows in (("phase_volumes.csv", phase_rows), ("ventricular_function.csv", fn_rows)):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        written[name] = out_dir / name
    wb = Workbook()
    for idx, (title, rows) in enumerate((("Function", fn_rows), ("Phase volumes", phase_rows))):
        ws = wb.active if idx == 0 else wb.create_sheet()
        ws.title = title
        ws.append(list(rows[0].keys()))
        for r in rows:
            ws.append([r[k] for k in rows[0]])
    ws = wb.create_sheet("Methods")
    for line in (
        "Volumes: refined chamber masks (AI segmentation limited by auto-proposed annular planes), per phase.",
        "ED / ES: largest / smallest volume per ventricle unless adjusted by the user (see 'selection').",
        "SV = EDV - ESV; EF = SV / EDV. Reported only with adequate cycle coverage." if ok else f"EF not reported: {why}",
        REGURG_NOTE,
        "LV mass = LV myocardial volume x 1.05 g/mL, per phase (Phase volumes), at ED / ES and averaged (Function).",
        "LA / RA include pulmonary veins / LAA / caval segments unless the auxiliary model was used.",
        "Research use only; not validated for clinical decisions.",
    ):
        ws.append([line])
    wb.save(out_dir / "function_4d.xlsx")
    written["function_4d.xlsx"] = out_dir / "function_4d.xlsx"
    payload = {
        **meta,
        "coverage_ok": ok,
        "coverage_note": why,
        "lv_mass_g": lv_mass_summary(phases, functions),
        "regurgitation": regurgitation(functions) if ok else None,
        "regurgitation_note": REGURG_NOTE,
        "phases": [asdict(p) for p in phases],
        "function": {k: {**asdict(f), "adjusted": f.adjusted} for k, f in functions.items()},
    }
    (out_dir / "fourd_results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    written["fourd_results.json"] = out_dir / "fourd_results.json"
    return written


def load_fourd(path: Path) -> tuple[list[PhaseResult], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    phases = [PhaseResult(**p) for p in data.get("phases", [])]
    return phases, data
