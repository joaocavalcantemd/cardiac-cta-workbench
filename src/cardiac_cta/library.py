"""Local study directory: a catalogue of the DICOM studies imported or found on this computer.

The catalogue holds study-level metadata (as in the DICOM headers), where the study lives on disk, a summary of its
series (including multiphase groups) and one representative file per series for thumbnails. It is a JSON file in the
local application data folder and is never sent anywhere. Pixel data are not copied: studies stay where they are.

Whether a multiphase series has been analysed is read from the shared 4D run folders, so results from the app, the
batch runner and the command line all show up.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from cardiac_cta.paths import app_data_dir

LIBRARY_VERSION = 1


@dataclass
class SeriesSummary:
    series_uid: str
    key: str
    number: int | None
    description: str
    phase_label: str | None
    n_images: int
    loadable: bool
    thumb_file: str = ""  # a representative image (middle slice)


@dataclass
class MultiphaseSummary:
    series_uid: str
    number: int | None
    description: str
    n_phases: int
    phase_range: str = ""  # e.g. "0-95 %"


@dataclass
class StudyEntry:
    study_uid: str
    source_path: str
    patient_name: str = ""
    patient_id: str = ""
    patient_sex: str = ""
    patient_birth_date: str = ""
    accession_number: str = ""
    study_date: str = ""  # YYYYMMDD
    study_description: str = ""
    modalities: str = ""
    manufacturer: str = ""
    n_series: int = 0
    n_images: int = 0
    imported: str = ""  # ISO date-time
    series: list[SeriesSummary] = field(default_factory=list)
    multiphase: list[MultiphaseSummary] = field(default_factory=list)

    def pseudonym(self) -> str:
        import hashlib

        return "S-" + hashlib.sha256(self.study_uid.encode()).hexdigest()[:8]

    def study_day(self) -> date | None:
        try:
            return datetime.strptime(self.study_date[:8], "%Y%m%d").date()
        except ValueError:
            return None


def library_path() -> Path:
    return app_data_dir() / "library.json"


class Library:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else library_path()
        self.studies: dict[str, StudyEntry] = {}
        self.load()

    # ------------------------------------------------------------------ persistence
    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if data.get("version") != LIBRARY_VERSION:
            return
        for d in data.get("studies", []):
            try:
                d["series"] = [SeriesSummary(**x) for x in d.get("series", [])]
                d["multiphase"] = [MultiphaseSummary(**x) for x in d.get("multiphase", [])]
                e = StudyEntry(**d)
            except TypeError:
                continue
            self.studies[e.study_uid] = e

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": LIBRARY_VERSION, "studies": [asdict(e) for e in self.studies.values()]}),
                       encoding="utf-8")
        tmp.replace(self.path)

    # ------------------------------------------------------------------ adding
    def add_series(self, series: list, source: str | Path) -> list[StudyEntry]:
        """Add (or refresh) the studies in a scan result. ``source`` is the scanned folder or ZIP."""
        from cardiac_cta import fourd

        source = Path(source)
        self.load()  # merge what another window or the catalogue wrote meanwhile, so nothing is overwritten
        by_study: dict[str, list] = {}
        for s in series:
            by_study.setdefault(s.study_uid, []).append(s)
        groups = fourd.multiphase_groups(series)
        added = []
        for uid, items in by_study.items():
            if not any((s.modality or "").upper() == "CT" for s in items):
                continue  # the directory is for cardiac CT only (MR, US, ... studies are not listed)
            first = items[0]
            if source.is_file():
                where = str(source)
            else:
                try:
                    where = os.path.commonpath([str(r.path.parent) for s in items for r in s.files])
                except ValueError:
                    where = str(source)
            old = self.studies.get(uid)
            e = StudyEntry(
                study_uid=uid,
                source_path=where,
                patient_name=first.patient_name,
                patient_id=first.patient_id,
                patient_sex=first.patient_sex,
                patient_birth_date=getattr(first, "patient_birth_date", ""),
                accession_number=getattr(first, "accession_number", ""),
                study_date=first.study_date,
                study_description=first.study_description,
                modalities="\\".join(sorted({s.modality for s in items if s.modality})),
                manufacturer=first.manufacturer,
                n_series=len({s.series_uid for s in items}),
                n_images=sum(s.n_slices for s in items),
                imported=old.imported if old and old.imported else datetime.now().isoformat(timespec="seconds"),
            )
            for s in sorted(items, key=lambda s: (s.series_number if s.series_number is not None else 10**6, s.phase_label or "")):
                files = sorted(s.files, key=lambda r: (r.instance_number or 0))
                mid = files[len(files) // 2].path if files else ""
                e.series.append(SeriesSummary(s.series_uid, s.key, s.series_number, s.description, s.phase_label,
                                              s.n_slices, s.is_loadable, str(mid)))
            for g_uid, phases in groups.items():
                if phases[0].study_uid != uid:
                    continue
                pct = [fourd.phase_percent(p.phase_label) for p in phases]
                rng = f"{min(pct):g}-{max(pct):g} %" if all(p is not None for p in pct) else ""
                e.multiphase.append(MultiphaseSummary(g_uid, phases[0].series_number, phases[0].description,
                                                      len(phases), rng))
            self.studies[uid] = e
            added.append(e)
        self.save()
        return added

    def remove(self, study_uids) -> int:
        """Take studies off the list (the DICOM files and any saved results stay where they are)."""
        if isinstance(study_uids, str):
            study_uids = [study_uids]
        self.load()
        n = sum(self.studies.pop(uid, None) is not None for uid in study_uids)
        if n:
            self.save()
        return n

    def purge_non_ct(self) -> int:
        """Remove studies without any CT series (catalogued by earlier versions)."""
        bad = [uid for uid, e in self.studies.items() if "CT" not in (e.modalities or "").upper().split("\\")]
        return self.remove(bad) if bad else 0

    # ------------------------------------------------------------------ queries
    def filtered(self, text: str = "", period: str = "all", today: date | None = None,
                 include_ids: bool = True) -> list[StudyEntry]:
        """Studies matching ``text`` and a study-date ``period``. Without ``include_ids`` the search does not look at
        names, IDs or accession numbers (so it cannot reveal them while they are hidden)."""
        today = today or date.today()
        start = {
            "today": today,
            "week": today - timedelta(days=7),
            "month": today - timedelta(days=31),
            "year": today - timedelta(days=365),
        }.get(period)
        text = text.strip().lower()
        out = []
        for e in self.studies.values():
            if start is not None:
                day = e.study_day()
                if day is None or day < start:
                    continue
            if text:
                ids = [e.patient_name, e.patient_id, e.accession_number] if include_ids else []
                hay = " ".join([*ids, e.study_description, e.pseudonym(), e.source_path,
                                *[s.description for s in e.series]]).lower()
                if text not in hay:
                    continue
            out.append(e)
        out.sort(key=lambda e: (e.study_date, e.imported), reverse=True)
        return out


# ---------------------------------------------------------------------- 4D status
@dataclass
class FourDStatus:
    series_uid: str
    n_phases: int
    n_done: int = 0
    summary: dict = field(default_factory=dict)  # from the saved 4D session (EF, EDV, ...)
    edited: bool = False

    @property
    def state(self) -> str:
        if self.n_done == 0:
            return "not analysed"
        return "done" if self.n_done >= self.n_phases else "partial"

    def text(self) -> str:
        if self.n_done == 0:
            return "–"
        s = "Done" if self.state == "done" else f"Partial {self.n_done}/{self.n_phases}"
        ef = (self.summary.get("LV") or {}).get("EF")
        if ef is not None:
            s += f" · LV EF {ef:.0f}%"
        if self.edited:
            s += " · edited"
        return s


def fourd_status(entry: StudyEntry) -> list[FourDStatus]:
    from cardiac_cta import fourd, session_store

    out = []
    for mp in entry.multiphase:
        run = fourd.run_folder(entry.study_uid, mp.series_uid)
        st = FourDStatus(mp.series_uid, mp.n_phases)
        if run.exists():
            for pr in run.glob("phase_*/phase_result.json"):
                try:
                    if json.loads(pr.read_text(encoding="utf-8")).get("status") == "done":
                        st.n_done += 1
                except (OSError, ValueError):
                    pass
            sess = session_store.load_fourd(run)
            st.summary = sess.get("summary", {})
            st.edited = bool(sess.get("edited_phases")) or any(
                v != [None, None] for v in (sess.get("manual_ed_es") or {}).values()
            )
        out.append(st)
    return out


# ---------------------------------------------------------------------- catalogue a folder tree
def catalogue(
    root: str | Path,
    library: Library,
    scan: Callable | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[int, list[str]]:
    """Scan ``root`` folder by folder (each sub-folder, and every ZIP file, separately) and add what is found.

    Returns (number of studies added or refreshed, folders that could not be read). Saved after every folder, so a
    long scan can be stopped and resumed.
    """
    from cardiac_cta.dicom.scanner import scan_path

    scan = scan or scan_path
    root = Path(root)
    units: list[Path] = []
    loose = False
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if child.is_dir():
            units.append(child)
        elif child.suffix.lower() == ".zip":
            units.append(child)
        else:
            loose = True
    if loose or not units:
        units = [root]  # images directly in the chosen folder: scan it as a whole
    n_added, failed = 0, []
    for n, unit in enumerate(units):
        if cancelled and cancelled():
            break
        try:
            series = scan(unit)
        except Exception as exc:  # noqa: BLE001 - keep going with the other folders
            failed.append(f"{unit.name}: {exc}")
            series = []
        if series:
            n_added += len(library.add_series(series, unit))
        if progress:
            progress(n + 1, len(units))
    return n_added, failed
