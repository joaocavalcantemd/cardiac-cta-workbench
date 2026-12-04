"""Saved sessions: one folder per processed dataset, so it can be reopened later and edited further.

A single-phase session folder holds the AI, refined and auxiliary label maps, the landmarks (valve planes), the
refinement log and a ``session.json`` with the volumes and where the DICOM came from. The CT itself is not copied:
it is re-read from the original DICOM folder or ZIP when the session is reopened.

A 4D session lives in the 4D run folder (``fourd_session.json``): per-phase results stay in their phase folders,
the session adds the user's ED / ES choices and which phases were corrected by hand. Both kinds are listed in
``sessions/index.json`` so the study directory can show them.

Everything stays in the local application data folder.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from cardiac_cta.landmarks.model import Landmark
from cardiac_cta.paths import app_data_dir
from cardiac_cta.segmentation.models import MODELS_BY_ID
from cardiac_cta.segmentation.result import MASK_KIND_AI, MASK_KIND_REFINED, SegmentationResult

SESSION_VERSION = 1
KIND_SINGLE = "single"
KIND_4D = "4d"
FOURD_SESSION_FILE = "fourd_session.json"


def sessions_dir() -> Path:
    path = app_data_dir() / "sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def session_id(kind: str, study_uid: str, series_uid: str, phase: str | None = None) -> str:
    return kind + "_" + hashlib.sha256(f"{kind}|{study_uid}|{series_uid}|{phase or ''}".encode()).hexdigest()[:12]


@dataclass
class SessionRecord:
    id: str
    kind: str
    study_uid: str
    series_uid: str
    source_path: str
    series_number: int | None = None
    series_key: str = ""
    phase_label: str | None = None
    description: str = ""
    created: str = ""
    modified: str = ""
    folder: str = ""  # single: session folder; 4d: 4D run folder
    summary: dict = field(default_factory=dict)  # volumes, LV mass, EF ... for the directory / batch views
    edited: bool = False

    def title(self) -> str:
        what = "4D function" if self.kind == KIND_4D else (self.phase_label or "single phase")
        return f"#{self.series_number} {self.description} · {what}"


# ---------------------------------------------------------------------- index
def _index_path() -> Path:
    return sessions_dir() / "index.json"


def load_index() -> dict[str, SessionRecord]:
    try:
        data = json.loads(_index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for d in data.get("sessions", []):
        try:
            rec = SessionRecord(**d)
        except TypeError:
            continue
        out[rec.id] = rec
    return out


def _save_index(index: dict[str, SessionRecord]) -> None:
    from dataclasses import asdict

    tmp = _index_path().with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": SESSION_VERSION, "sessions": [asdict(r) for r in index.values()]}, indent=1),
                   encoding="utf-8")
    tmp.replace(_index_path())


def register(rec: SessionRecord) -> SessionRecord:
    index = load_index()
    old = index.get(rec.id)
    rec.created = old.created if old and old.created else (rec.created or now_iso())
    rec.modified = now_iso()
    index[rec.id] = rec
    _save_index(index)
    return rec


def sessions_for_study(study_uid: str) -> list[SessionRecord]:
    return sorted((r for r in load_index().values() if r.study_uid == study_uid), key=lambda r: r.modified, reverse=True)


def forget(session_id_: str) -> None:
    index = load_index()
    if index.pop(session_id_, None) is not None:
        _save_index(index)


# ---------------------------------------------------------------------- single-phase sessions
def save_single(session, info, source_path: str | Path, overlay: str = "", edited: bool = False) -> SessionRecord:
    """Write the session's masks and landmarks; returns its index record. ``info`` is the loaded SeriesInfo."""
    from cardiac_cta.fourd import volumes_of
    from cardiac_cta.quant.volumes import compute_measurements, lv_mass_g

    assert session.ct is not None and session.ai is not None
    sid = session_id(KIND_SINGLE, info.study_uid, info.series_uid, info.phase_label)
    folder = sessions_dir() / sid
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, res in (("ai", session.ai), ("refined", session.refined), ("auxiliary", session.auxiliary)):
        path = folder / f"{name}_labels.nii.gz"
        if res is None:
            path.unlink(missing_ok=True)
            continue
        sitk.WriteImage(res.labels, str(path), useCompression=True)
        files[name] = {"file": path.name, "model": res.model.id, "kind": res.kind, "provenance": res.provenance,
                       "geometry_notes": res.geometry_notes}
    final = session.refined or session.ai
    mass = lv_mass_g(compute_measurements(final.labels, ("MYO",)))
    summary = {
        "volumes_ml": volumes_of(final),
        "volumes_ai_ml": volumes_of(session.ai),
        "lv_mass_g": None if mass is None else round(mass, 1),
        "refined": session.refined is not None,
        "landmarks": len(session.landmarks),
    }
    meta = {
        "version": SESSION_VERSION,
        "kind": KIND_SINGLE,
        "labels": files,
        "landmarks": [lm.to_dict() for lm in session.landmarks],
        "refinement_log": [str(s) for s in session.refinement_log],
        "log": session.log_lines[-200:],
        "overlay": overlay,
        "summary": summary,
    }
    (folder / "session.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    rec = SessionRecord(
        id=sid, kind=KIND_SINGLE, study_uid=info.study_uid, series_uid=info.series_uid, source_path=str(source_path),
        series_number=info.series_number, series_key=info.key, phase_label=info.phase_label,
        description=info.description, folder=str(folder), summary=summary, edited=edited,
    )
    old = load_index().get(sid)
    rec.edited = edited or bool(old and old.edited)
    return register(rec)


def load_single(rec: SessionRecord, ct: sitk.Image) -> dict:
    """Masks and landmarks of a saved single-phase session, on ``ct``'s grid."""
    folder = Path(rec.folder)
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    out: dict = {"overlay": meta.get("overlay", ""), "log": meta.get("log", [])}
    for name, d in meta.get("labels", {}).items():
        spec = MODELS_BY_ID.get(d.get("model"))
        path = folder / d["file"]
        if spec is None or not path.exists():
            continue
        out[name] = read_labels(path, ct, spec, d.get("kind") or (MASK_KIND_REFINED if name == "refined" else MASK_KIND_AI),
                                d.get("provenance") or {}, d.get("geometry_notes") or [])
    out["landmarks"] = [Landmark.from_dict(d) for d in meta.get("landmarks", [])]
    return out


def read_labels(path: Path, ct: sitk.Image, spec, kind: str, provenance: dict | None = None,
                notes: list[str] | None = None) -> SegmentationResult:
    """A label map the app saved itself (structure codes already mapped) as a result on ``ct``'s grid."""
    from cardiac_cta.geometry.mpr import resample_like

    img = sitk.ReadImage(str(path))
    img = sitk.Cast(img, sitk.sitkUInt8) if img.GetPixelID() != sitk.sitkUInt8 else img
    img = resample_like(img, ct, is_label=True, default_value=0)
    img.CopyInformation(ct)
    return SegmentationResult(labels=img, model=spec, kind=kind, raw_output_path=None,
                              geometry_notes=list(notes or []), provenance=dict(provenance or {}))


# ---------------------------------------------------------------------- 4D sessions
def save_fourd(run_dir: Path, *, study_uid: str, series_uid: str, source_path: str | Path, series_number,
               description: str, manual: dict, edited_phases: list[str], summary: dict) -> SessionRecord:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "version": SESSION_VERSION,
        "kind": KIND_4D,
        "manual_ed_es": {k: list(v) for k, v in manual.items()},
        "edited_phases": sorted(set(edited_phases)),
        "summary": summary,
        "modified": now_iso(),
    }
    (run_dir / FOURD_SESSION_FILE).write_text(json.dumps(data, indent=1, default=_json_default), encoding="utf-8")
    rec = SessionRecord(
        id=session_id(KIND_4D, study_uid, series_uid), kind=KIND_4D, study_uid=study_uid, series_uid=series_uid,
        source_path=str(source_path), series_number=series_number, description=description, folder=str(run_dir),
        summary=summary, edited=bool(edited_phases) or any(v != [None, None] for v in data["manual_ed_es"].values()),
    )
    return register(rec)


def load_fourd(run_dir: Path) -> dict:
    try:
        return json.loads((Path(run_dir) / FOURD_SESSION_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)
