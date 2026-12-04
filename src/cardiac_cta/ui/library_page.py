"""Study directory (start page) and batch 4D analysis.

The directory lists every study imported or catalogued on this computer, with a column that shows whether its
multiphase (functional) series has been analysed. Below the list: thumbnails of the selected study's series, its
saved sessions, and the batch queue.

Patient identifiers are hidden unless *Show identifiers* is ticked (the catalogue itself is a local file).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QProcess, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cardiac_cta import session_store
from cardiac_cta.library import Library, StudyEntry, catalogue, fourd_status
from cardiac_cta.logging_config import get_logger
from cardiac_cta.ui.tasks import Task

log = get_logger(__name__)

THUMB = 150
PERIODS = (("All", "all"), ("Today", "today"), ("Last week", "week"), ("Last month", "month"), ("Last year", "year"))
STUDY_COLUMNS = ["Patient", "Patient ID", "Sex", "Birth date", "Accession", "Study date", "Description", "Modality",
                 "Series", "Images", "Imported", "Functional series", "4D analysis"]
FUNC_COLUMNS = ["Functional series", "Phases", "% R-R", "4D analysis", "LV EF", "RV EF", "RVol mL", "RF %",
                "LV mass g"]
BATCH_COLUMNS = ["Study", "Series", "Status", "Phases", "LV EDV", "LV ESV", "LV EF", "RV EDV", "RV ESV", "RV EF",
                 "RVol mL", "RF", "LV mass g", "Time"]


def _fmt_date(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) >= 8 and d[:8].isdigit() else d


def make_thumbnail(path: str, badge: str = "") -> QImage | None:
    """Middle image of a series, soft-tissue window, as a small QImage (worker thread safe)."""
    import SimpleITK as sitk

    try:
        img = sitk.ReadImage(str(path))
    except Exception:  # noqa: BLE001 - a missing thumbnail is not an error
        return None
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    while arr.ndim > 2:
        arr = arr[arr.shape[0] // 2]
    lo, hi = 150 - 400, 150 + 400
    g = np.clip((arr - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    g = np.ascontiguousarray(g)
    q = QImage(g.data, g.shape[1], g.shape[0], g.shape[1], QImage.Format_Grayscale8).copy()
    q = q.scaled(THUMB, THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation).convertToFormat(QImage.Format_RGB32)
    if badge:
        p = QPainter(q)
        f = QFont()
        f.setPixelSize(12)
        f.setBold(True)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(badge) + 8
        p.fillRect(q.width() - w - 2, 2, w, 17, QColor(150, 60, 190) if "%" in badge else QColor(40, 140, 80))
        p.setPen(QColor(255, 255, 255))
        p.drawText(q.width() - w + 2, 15, badge)
        p.end()
    return q


def progress_color(fraction: float) -> QColor:
    """Spectrum for 0-100 %: red, orange, amber, yellow-green, green (bright, so the black label reads)."""
    f = max(0.0, min(1.0, fraction))
    return QColor.fromHsvF(f * 0.33, 0.70, 0.95)  # bright enough for black text


BAR_FONT_PT = 11  # Joao: size 11 pt, bold, black
BAR_ROW_PX = 30  # study rows tall enough for it


class ProgressDelegate(QStyledItemDelegate):
    """Draws a coloured progress bar with the % behind the cell text (cells whose UserRole holds 0-100)."""

    def paint(self, painter, option, index) -> None:
        pct = index.data(Qt.UserRole)
        if pct is None:
            super().paint(painter, option, index)
            return
        painter.save()
        r = option.rect.adjusted(2, 3, -2, -3)
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, option.palette.highlight())
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(205, 210, 218))  # light track, so black text reads at any %
        painter.drawRoundedRect(r, 4, 4)
        if pct > 0:
            fill = r.adjusted(0, 0, -int(r.width() * (1 - pct / 100.0)), 0)
            painter.setBrush(progress_color(pct / 100.0))
            painter.drawRoundedRect(fill, 4, 4)
        text = f"{pct:.0f}%"
        extra = index.data(Qt.DisplayRole) or ""
        if extra and extra != "–":
            text += f" · {extra}"
        font = painter.font()
        font.setPointSize(BAR_FONT_PT)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(0, 0, 0))
        painter.drawText(r.adjusted(6, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, text)
        painter.restore()


class StudiesPage(QWidget):
    """``host`` is the main window (task runner, scan / open study, settings, device)."""

    openStudy = Signal(object, object)  # StudyEntry, then an optional action: None | "4d" | SessionRecord

    def __init__(self, host) -> None:
        super().__init__()
        self.host = host
        self.library = Library()
        try:
            self.library.purge_non_ct()
        except OSError:
            pass
        self.entries: list[StudyEntry] = []
        self.batch = BatchRunner(self)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet("font-size:15px; font-weight:bold")
        top.addWidget(self.title)
        top.addStretch(1)
        for text, fn, tip in (
            ("Import folder…", host.import_folder, "Scan a DICOM folder, add its studies here and open it"),
            ("Import ZIP…", host.import_zip, "Scan a ZIP archive with DICOM files, add its studies here and open it"),
            ("Catalogue a drive / folder…", self.catalogue_folder,
             "Find every DICOM study below a folder (e.g. D:\\) and list them here; nothing is copied"),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            top.addWidget(b)
        self.batch_button = QPushButton("Batch 4D analysis of selected")
        self.batch_button.setStyleSheet("font-weight:bold")
        self.batch_button.setToolTip("For each selected study: find the functional (multiphase) series, segment every "
                                     "phase, compute EDV / ESV / EF and LV mass, and save a session")
        self.batch_button.clicked.connect(self.batch_selected)
        top.addWidget(self.batch_button)
        rm = QPushButton("Remove from list")
        rm.setToolTip("Delete the selected studies from this list (Del key). DICOM files and saved results on disk "
                      "are not touched; importing the folder again brings a study back.")
        rm.clicked.connect(self.remove_selected)
        top.addWidget(rm)
        self.queue_button = QPushButton("Batch queue")
        self.queue_button.setCheckable(True)
        self.queue_button.setToolTip("Show or hide the batch queue (pause, cancel, reorder, time left)")
        self.queue_button.toggled.connect(lambda on: self.batch_box.setVisible(on))
        top.addWidget(self.queue_button)
        lay.addLayout(top)

        filt = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search description, series, folder (name / ID only when identifiers are shown)…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh)
        filt.addWidget(self.search, 2)
        self.period_group = QButtonGroup(self)
        for n, (text, key) in enumerate(PERIODS):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setFlat(True)
            b.setProperty("period", key)
            b.setChecked(n == 0)
            self.period_group.addButton(b)
            filt.addWidget(b)
        self.period_group.buttonClicked.connect(lambda _b: self.refresh())
        filt.addStretch(1)
        self.show_ids = QCheckBox("Show identifiers")
        self.show_ids.setToolTip("Show patient name, ID, birth date and accession (hidden by default)")
        self.show_ids.toggled.connect(self.refresh)
        filt.addWidget(self.show_ids)
        lay.addLayout(filt)

        split = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, len(STUDY_COLUMNS))
        self.table.setHorizontalHeaderLabels(STUDY_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setSortingEnabled(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        # Description is long and least important: fixed, user-resizable width; the 4D column takes the rest
        hh.setSectionResizeMode(STUDY_COLUMNS.index("Description"), QHeaderView.Interactive)
        self.table.setColumnWidth(STUDY_COLUMNS.index("Description"), 220)
        hh.setSectionResizeMode(STUDY_COLUMNS.index("4D analysis"), QHeaderView.Stretch)
        self.table.setWordWrap(False)
        self.table.setItemDelegateForColumn(STUDY_COLUMNS.index("4D analysis"), ProgressDelegate(self.table))
        self.table.verticalHeader().setDefaultSectionSize(BAR_ROW_PX)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.open_row(r))
        self.table.setContextMenuPolicy(Qt.ActionsContextMenu)
        for text, fn in (("Open", lambda: self.open_row(self._selected_rows()[0]) if self._selected_rows() else None),
                         ("Batch 4D analysis of selected", self.batch_selected),
                         ("Remove from list…", self.remove_selected)):
            act = QAction(text, self.table)
            act.triggered.connect(fn)
            self.table.addAction(act)
        delete = QShortcut(QKeySequence.Delete, self.table)
        delete.activated.connect(self.remove_selected)
        split.addWidget(self.table)

        self.tabs = QTabWidget()
        # Series thumbnails
        self.thumbs = QListWidget()
        self.thumbs.setViewMode(QListView.IconMode)
        self.thumbs.setIconSize(QSize(THUMB, THUMB))
        self.thumbs.setFlow(QListView.LeftToRight)
        self.thumbs.setWrapping(False)
        self.thumbs.setResizeMode(QListView.Adjust)
        self.thumbs.setSpacing(6)
        self.thumbs.setWordWrap(True)
        self.thumbs.setGridSize(QSize(THUMB + 30, THUMB + 46))
        self.thumbs.itemDoubleClicked.connect(self._thumb_opened)
        self.tabs.addTab(self.thumbs, "Series")
        # Functional series (multiphase) of the listed studies, with their 4D progress
        self.func_table = QTableWidget(0, len(FUNC_COLUMNS))
        self.func_table.setHorizontalHeaderLabels(FUNC_COLUMNS)
        self.func_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.func_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.func_table.verticalHeader().setVisible(False)
        self.func_table.verticalHeader().setDefaultSectionSize(BAR_ROW_PX)
        fh = self.func_table.horizontalHeader()
        fh.setSectionResizeMode(QHeaderView.ResizeToContents)
        fh.setSectionResizeMode(FUNC_COLUMNS.index("4D analysis"), QHeaderView.Stretch)
        self.func_table.setItemDelegateForColumn(FUNC_COLUMNS.index("4D analysis"), ProgressDelegate(self.func_table))
        self.func_table.setToolTip("Double-click to open the series in the 4D tab")
        self.func_table.cellDoubleClicked.connect(lambda r, _c: self._open_functional(r))
        self._func_rows: list = []
        self.tabs.addTab(self.func_table, "Functional series")
        # Saved sessions
        w = QWidget()
        sl = QVBoxLayout(w)
        self.sessions = QListWidget()
        self.sessions.itemDoubleClicked.connect(lambda _i: self.open_session())
        sl.addWidget(self.sessions)
        row = QHBoxLayout()
        b = QPushButton("Open session")
        b.clicked.connect(self.open_session)
        row.addWidget(b)
        row.addStretch(1)
        sl.addLayout(row)
        self.tabs.addTab(w, "Sessions")
        split.addWidget(self.tabs)
        # Batch queue: one for all studies, so it is not a per-study tab; shown while a batch exists or on request
        self.batch_box = QGroupBox("Batch queue (all studies)")
        bl = QVBoxLayout(self.batch_box)
        bl.setContentsMargins(4, 4, 4, 4)
        bl.addWidget(self.batch)
        self.batch_box.setVisible(False)
        split.addWidget(self.batch_box)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)
        hint = QLabel("<small>Double-click a study to open it. A study whose functional series is analysed opens "
                      "in the 4D tab with its saved session (ED / ES choices and corrections), ready to edit.</small>")
        hint.setStyleSheet("color:#9aa3ad")
        lay.addWidget(hint)
        self._thumb_job = 0
        self.refresh()

    # ------------------------------------------------------------------ list
    def period(self) -> str:
        b = self.period_group.checkedButton()
        return b.property("period") if b else "all"

    def refresh(self) -> None:
        sel = {self.entries[r].study_uid for r in self._selected_rows()} if self.entries else set()
        self.entries = self.library.filtered(self.search.text(), self.period(), include_ids=self.show_ids.isChecked())
        self.title.setText(f"Local studies ({len(self.entries)} of {len(self.library.studies)})")
        show = self.show_ids.isChecked()
        self.table.setRowCount(len(self.entries))
        for r, e in enumerate(self.entries):
            status = fourd_status(e)
            func = ", ".join(f"#{m.number} {m.n_phases} ph" for m in e.multiphase) or "–"
            fourd_text = "; ".join(t for t in (s.text() for s in status) if t != "–") or "–"
            vals = [
                e.patient_name.replace("^", ", ") if show else e.pseudonym(),
                e.patient_id if show else "hidden",
                e.patient_sex,
                _fmt_date(e.patient_birth_date) if show else "hidden",
                e.accession_number if show else "hidden",
                _fmt_date(e.study_date),
                e.study_description,
                e.modalities,
                str(e.n_series),
                str(e.n_images),
                e.imported[:10],
                func,
                fourd_text,
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c in (8, 9):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == STUDY_COLUMNS.index("4D analysis"):
                    pct = self.progress_of(e, status)
                    item.setData(Qt.UserRole, pct)
                    if pct is not None:
                        item.setText(self.progress_text(e, status))
                    states = {s.state for s in status}
                    if "done" in states:
                        item.setForeground(QColor(70, 200, 110))
                        item.setFont(_bold())
                    elif "partial" in states:
                        item.setForeground(QColor(230, 170, 60))
                if c == 0:
                    item.setToolTip(e.source_path)
                self.table.setItem(r, c, item)
            if e.study_uid in sel:
                self.table.selectRow(r)
        if self.entries and not self._selected_rows():
            self.table.selectRow(0)
        self._fill_functional()

    # ------------------------------------------------------------------ functional series tab
    def _fill_functional(self) -> None:
        """The functional (multiphase) series of the selected study, with their 4D progress and results."""
        rows = []
        for e in self.selected_entries()[:1]:
            status = {st.series_uid: st for st in fourd_status(e)}
            for m in e.multiphase:
                rows.append((e, m, status.get(m.series_uid)))
        self._func_rows = rows
        t = self.func_table
        t.setRowCount(len(rows))
        for r, (e, m, st) in enumerate(rows):
            sm = (st.summary if st else {}) or {}
            lv, rv = sm.get("LV") or {}, sm.get("RV") or {}
            reg = sm.get("regurgitation") or {}
            mass = (sm.get("LV_mass_g") or {}).get("at_ed")

            def f(v, fmt="{:.0f}"):
                return "" if v is None else fmt.format(v)

            vals = [f"#{m.number} {m.description}", str(m.n_phases), m.phase_range, "",
                    f(lv.get("EF")), f(rv.get("EF")), f(reg.get("volume_ml"), "{:.1f}"),
                    f(reg.get("fraction_percent")), f(mass)]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c >= 1 and c != FUNC_COLUMNS.index("4D analysis"):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(r, c, item)
            self._set_func_progress(r)
        self.tabs.setTabText(self.tabs.indexOf(self.func_table), f"Functional series ({len(rows)})")

    def _set_func_progress(self, r: int) -> None:
        e, m, _ = self._func_rows[r]
        st = next((x for x in fourd_status(e) if x.series_uid == m.series_uid), None)
        pct, text = self._series_progress(e, m.series_uid, st)
        item = self.func_table.item(r, FUNC_COLUMNS.index("4D analysis"))
        item.setData(Qt.UserRole, pct)
        item.setText(text)

    def _series_progress(self, e: StudyEntry, series_uid: str, st) -> tuple[float | None, str]:
        live = self._viewer_live(e.study_uid)
        if live and live["series_uid"] == series_uid:
            return 100.0 * live["done"] / max(live["n"], 1), f"segmenting in viewer · {live['label']}"
        job = self.batch.job_for(e.study_uid)
        if job is not None and job["series_uid"] == series_uid and job["status"] in ("queued", "running", "paused"):
            return 100.0 * job["done"] / max(job["n"], 1), job["status"]
        if st is None or st.n_done == 0:
            return None, "not analysed"
        return 100.0 * st.n_done / max(st.n_phases, 1), st.text()

    def _open_functional(self, r: int) -> None:
        if 0 <= r < len(getattr(self, "_func_rows", [])):
            e, m, _ = self._func_rows[r]
            self.openStudy.emit(e, ("4d", m.series_uid))

    def _viewer_live(self, study_uid: str) -> dict | None:
        """The 4D segmentation running in the viewer, if it is this study's."""
        panel = getattr(self.host, "fourd", None)
        live = panel.live_progress() if panel is not None else None
        return live if live and live["running"] and live["study_uid"] == study_uid else None

    def progress_of(self, e: StudyEntry, status=None) -> float | None:
        """% of the functional series' phases segmented (live for a study in the batch); None when not started."""
        live = self._viewer_live(e.study_uid)
        if live:
            return 100.0 * live["done"] / max(live["n"], 1)
        job = self.batch.job_for(e.study_uid)
        if job is not None and job["n"]:
            return 100.0 * job["done"] / job["n"]
        status = fourd_status(e) if status is None else status
        best = max(status, key=lambda st: (st.n_done, st.n_phases), default=None)
        if best is None or best.n_done == 0:
            return None
        return 100.0 * best.n_done / max(best.n_phases, 1)

    def progress_text(self, e: StudyEntry, status) -> str:
        live = self._viewer_live(e.study_uid)
        if live:
            return f"segmenting in viewer · {live['label']}"
        job = self.batch.job_for(e.study_uid)
        if job is not None and job["status"] in ("queued", "running", "paused"):
            word = {"queued": "queued", "running": "segmenting", "paused": "paused"}[job["status"]]
            ef = ((job["summary"] or {}).get("LV") or {}).get("EF")
            return word + (f" · LV EF {ef:.0f}% (provisional)" if ef is not None and job["status"] == "running" else "")
        return "; ".join(t for t in (s.text() for s in status) if t != "–") or "–"

    def update_progress(self, study_uid: str) -> None:
        """Live update of one row's progress bar (called by the batch on every phase)."""
        col = STUDY_COLUMNS.index("4D analysis")
        for r, e in enumerate(self.entries):
            if e.study_uid == study_uid:
                item = self.table.item(r, col)
                if item is not None:
                    status = fourd_status(e)
                    pct = self.progress_of(e, status)
                    item.setData(Qt.UserRole, pct)
                    item.setText(self.progress_text(e, status) if pct is not None else
                                 ("; ".join(t for t in (s.text() for s in status) if t != "–") or "–"))
                break
        for r, (fe, _m, _st) in enumerate(getattr(self, "_func_rows", [])):
            if fe.study_uid == study_uid:
                self._set_func_progress(r)

    def select_study(self, study_uid: str) -> None:
        for r, e in enumerate(self.entries):
            if e.study_uid == study_uid:
                self.table.selectRow(r)
                self.table.scrollToItem(self.table.item(r, 0))
                return

    def _selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectionModel().selectedRows()}) if self.table.selectionModel() else []

    def selected_entries(self) -> list[StudyEntry]:
        return [self.entries[r] for r in self._selected_rows() if r < len(self.entries)]

    def _selection_changed(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        e = self.entries[rows[0]]
        self._fill_sessions(e)
        self._fill_functional()
        self._load_thumbnails(e)

    def add_scan(self, series: list, source: Path) -> None:
        if series:
            self.library.add_series(series, source)
            self.refresh()

    # ------------------------------------------------------------------ thumbnails
    def _load_thumbnails(self, e: StudyEntry) -> None:
        self.thumbs.clear()
        self._thumb_job += 1
        job_id = self._thumb_job
        groups = {m.series_uid: m for m in e.multiphase}
        tiles = []  # (title, badge, file, payload)
        seen_groups = set()
        for s in e.series:
            if not s.loadable:
                continue
            if s.series_uid in groups:
                if s.series_uid in seen_groups:
                    continue
                seen_groups.add(s.series_uid)
                m = groups[s.series_uid]
                phases = [x for x in e.series if x.series_uid == s.series_uid]
                mid = phases[len(phases) // 2]
                badge = f"{m.phase_range} ({m.n_phases})" if m.phase_range else f"{m.n_phases} phases"
                tiles.append((f"#{m.number} {m.description}", badge, mid.thumb_file, ("4d", s.series_uid)))
            else:
                badge = (s.phase_label or "").replace(" R-R", "")
                tiles.append((f"#{s.number} {s.description}\n{s.n_images} images", badge, s.thumb_file, ("series", s.key)))
        for title, badge, _f, payload in tiles:
            it = QListWidgetItem(title)
            it.setData(Qt.UserRole, payload)
            it.setToolTip(title + (f"  [{badge}]" if badge else "") + ("\nDouble-click: open in 4D" if payload[0] == "4d" else ""))
            pm = QPixmap(THUMB, THUMB)
            pm.fill(QColor(20, 22, 26))
            it.setIcon(QIcon(pm))
            self.thumbs.addItem(it)
        if not tiles:
            return

        def job(progress, cancelled):
            out = []
            for n, (_t, badge, f, _p) in enumerate(tiles):
                if cancelled():
                    break
                out.append(make_thumbnail(f, badge) if f else None)
                progress(n + 1, len(tiles))
            return out

        def done(images):
            if job_id != self._thumb_job:
                return
            for n, img in enumerate(images):
                if img is not None and n < self.thumbs.count():
                    self.thumbs.item(n).setIcon(QIcon(QPixmap.fromImage(img)))

        self.host._run_task(Task(job), done, on_fail=lambda _m: None)

    def _thumb_opened(self, item: QListWidgetItem) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        kind, ref = item.data(Qt.UserRole)
        self.openStudy.emit(self.entries[rows[0]], ("4d", ref) if kind == "4d" else ("series", ref))

    # ------------------------------------------------------------------ sessions
    def _fill_sessions(self, e: StudyEntry) -> None:
        self.sessions.clear()
        for rec in session_store.sessions_for_study(e.study_uid):
            s = rec.summary or {}
            if rec.kind == session_store.KIND_4D:
                lv, rv = s.get("LV") or {}, s.get("RV") or {}
                nums = []
                if lv.get("EF") is not None:
                    nums.append(f"LV EF {lv['EF']:.0f}% (EDV {lv['EDV']:.0f} / ESV {lv['ESV']:.0f} mL)")
                if rv.get("EF") is not None:
                    nums.append(f"RV EF {rv['EF']:.0f}%")
                m = (s.get("LV_mass_g") or {}).get("at_ed")
                if m:
                    nums.append(f"LV mass {m:.0f} g")
                text = f"4D · #{rec.series_number} {rec.description} · {s.get('n_done', '?')}/{s.get('n_phases', '?')} phases"
            else:
                v = s.get("volumes_ml") or {}
                nums = [f"{k} {v[k]:.0f}" for k in ("LV", "RV", "LA", "RA") if v.get(k)]
                if s.get("lv_mass_g"):
                    nums.append(f"LV mass {s['lv_mass_g']:.0f} g")
                text = f"Single phase · #{rec.series_number} {rec.description} {rec.phase_label or ''}"
            text += ("  ·  " + ", ".join(nums) if nums else "") + ("  ·  edited" if rec.edited else "")
            text += f"  ·  saved {rec.modified[:16].replace('T', ' ')} UTC"
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, rec)
            self.sessions.addItem(it)
        self.tabs.setTabText(self.tabs.indexOf(self.sessions.parentWidget()), f"Sessions ({self.sessions.count()})")

    def open_session(self) -> None:
        it = self.sessions.currentItem() or (self.sessions.item(0) if self.sessions.count() else None)
        rows = self._selected_rows()
        if it is None or not rows:
            return
        self.openStudy.emit(self.entries[rows[0]], it.data(Qt.UserRole))

    def open_row(self, r: int) -> None:
        if r < 0 or r >= len(self.entries):
            return
        e = self.entries[r]
        done = any(s.n_done for s in fourd_status(e))
        self.openStudy.emit(e, ("4d", None) if done else None)

    def remove_selected(self) -> None:
        entries = self.selected_entries()
        if not entries:
            return
        busy = {j["study_uid"] for j in self.batch.jobs if j["status"] in ("queued", "running")}
        if busy & {e.study_uid for e in entries}:
            QMessageBox.information(self, "Remove", "A selected study is in the batch queue; wait for it to finish.")
            return
        ans = QMessageBox.question(
            self, "Remove from list",
            f"Remove {len(entries)} stud{'y' if len(entries) == 1 else 'ies'} from the study list?\n\n"
            "Only the list entry is removed: the DICOM files and any saved segmentation results stay on disk.",
        )
        if ans != QMessageBox.Yes:
            return
        n = self.library.remove([e.study_uid for e in entries])
        self.thumbs.clear()
        self.sessions.clear()
        self.refresh()
        self.host._status(f"Removed {n} stud{'y' if n == 1 else 'ies'} from the list.", busy=False)

    # ------------------------------------------------------------------ catalogue
    def catalogue_folder(self) -> None:
        start = str(self.host.settings.value("catalogue_dir", str(Path.home())))
        path = QFileDialog.getExistingDirectory(self, "Folder or drive to catalogue (e.g. D:\\)", start)
        if not path:
            return
        self.host.settings.setValue("catalogue_dir", path)
        self.host._status(f"Cataloguing {path} … (each sub-folder is scanned; nothing is copied)", busy=True)
        t0 = time.time()

        def job(progress, cancelled):
            lib = Library(self.library.path)
            return catalogue(path, lib, progress=progress, cancelled=cancelled)

        def done(res):
            n, failed = res
            self.library = Library(self.library.path)
            self.refresh()
            msg = f"Catalogued {n} studies from {path} in {time.time() - t0:.0f} s."
            if failed:
                msg += f" {len(failed)} folder(s) could not be read."
                log.warning("Catalogue: unreadable folders: %s", "; ".join(failed[:20]))
            self.host._status(msg, busy=False)

        self.host._run_task(Task(job), done, on_progress=self.host._progress)

    # ------------------------------------------------------------------ batch
    def batch_selected(self) -> None:
        entries = self.selected_entries()
        if not entries:
            QMessageBox.information(self, "Batch", "Select one or more studies in the list (Ctrl / Shift + click).")
            return
        without = [e for e in entries if not e.multiphase]
        entries = [e for e in entries if e.multiphase]
        if without:
            QMessageBox.information(
                self, "Batch",
                f"{len(without)} selected stud{'y has' if len(without) == 1 else 'ies have'} no multiphase "
                "(functional) series and will be skipped.",
            )
        if not entries:
            return
        self.batch.add(entries)
        self.queue_button.setChecked(True)


def _bold() -> QFont:
    f = QFont()
    f.setBold(True)
    return f


class BatchRunner(QWidget):
    """Runs the headless 4D analysis for one study after another and shows each study's status."""

    def __init__(self, page: StudiesPage) -> None:
        super().__init__()
        self.page = page
        self.host = page.host
        self.jobs: list[dict] = []
        self.proc: QProcess | None = None
        self.current: dict | None = None
        self._buf = ""
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.out_label = QLabel()
        row.addWidget(self.out_label, 1)
        b = QPushButton("Output folder…")
        b.clicked.connect(self.choose_out)
        row.addWidget(b)
        self.start_button = QPushButton("Start batch")
        self.start_button.setStyleSheet("font-weight:bold")
        self.start_button.clicked.connect(self.start)
        row.addWidget(self.start_button)
        self.stop_button = QPushButton("Stop after current study")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.stop_button)
        self.open_button = QPushButton("Open selected for review")
        self.open_button.clicked.connect(self.open_selected)
        row.addWidget(self.open_button)
        lay.addLayout(row)
        row2 = QHBoxLayout()
        self.queue_label = QLabel("Queue empty.")
        self.queue_label.setStyleSheet("font-weight:bold")
        row2.addWidget(self.queue_label, 1)
        for text, fn, tip in (
            ("Pause / resume", self.pause_selected, "Pause the selected study (a running one stops after saving the "
                                                    "finished phases) or put it back in the queue"),
            ("Cancel", self.cancel_selected, "Take the selected study out of the queue (finished phases are kept)"),
            ("Move up", lambda: self.move_selected(-1), "Run the selected study earlier"),
            ("Move down", lambda: self.move_selected(1), "Run the selected study later"),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row2.addWidget(b)
        lay.addLayout(row2)
        self._phase_secs: list[float] = []
        self.table = QTableWidget(0, len(BATCH_COLUMNS))
        self.table.setHorizontalHeaderLabels(BATCH_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.open_row(r))
        lay.addWidget(self.table, 1)
        self.note = QLabel("<small>Each study: the multiphase series with the most phases is used; every phase is "
                           "segmented (GPU when available), limited by the auto-proposed valve planes, and EDV / ESV / "
                           "SV / EF and LV mass are computed. Verify the numbers, then double-click a row to open its "
                           "saved session and correct it if needed.</small>")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color:#9aa3ad")
        lay.addWidget(self.note)
        self._update_out_label()

    def out_dir(self) -> Path:
        return Path(str(self.host.settings.value("batch_dir", str(Path.home() / "CardiacCTA_batch"))))

    def _update_out_label(self) -> None:
        self.out_label.setText(f"Exports and batch summary: {self.out_dir()}")

    def choose_out(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Batch output folder", str(self.out_dir()))
        if path:
            self.host.settings.setValue("batch_dir", path)
            self._update_out_label()

    def job_for(self, study_uid: str) -> dict | None:
        """The latest batch job of a study (None if it was never queued in this session)."""
        return next((j for j in reversed(self.jobs) if j["study_uid"] == study_uid), None)

    def _selected_job(self) -> dict | None:
        r = self.table.currentRow()
        return self.jobs[r] if 0 <= r < len(self.jobs) else None

    def pause_selected(self) -> None:
        j = self._selected_job()
        if j is None:
            return
        if j["status"] == "running":
            j["_interrupt"] = "paused"
            self.proc.kill()
        elif j["status"] == "queued":
            j["status"] = "paused"
        elif j["status"] in ("paused", "cancelled", "failed", "partial"):
            j["status"], j["message"] = "queued", ""
            if not self.is_running():
                self.start()
        self._render()
        self.page.update_progress(j["study_uid"])

    def cancel_selected(self) -> None:
        j = self._selected_job()
        if j is None:
            return
        if j["status"] == "running":
            j["_interrupt"] = "cancelled"
            self.proc.kill()
        elif j["status"] in ("queued", "paused"):
            j["status"] = "cancelled"
        self._render()
        self.page.update_progress(j["study_uid"])

    def move_selected(self, step: int) -> None:
        r = self.table.currentRow()
        t = r + step
        if not (0 <= r < len(self.jobs)) or not (0 <= t < len(self.jobs)):
            return
        self.jobs[r], self.jobs[t] = self.jobs[t], self.jobs[r]
        self._render()
        self.table.selectRow(t)

    def eta_seconds(self) -> float:
        per_phase = float(np.median(self._phase_secs[-10:])) if self._phase_secs else 55.0
        left = sum(max(j["n"] - j["done"], 0) for j in self.jobs if j["status"] in ("queued", "running"))
        return left * per_phase

    def _update_queue_label(self) -> None:
        active = [j for j in self.jobs if j["status"] in ("queued", "running")]
        if not active:
            n_done = sum(j["status"] in ("done", "partial") for j in self.jobs)
            self.queue_label.setText(f"Queue empty · {n_done} finished" if self.jobs else "Queue empty.")
            return
        cur = self.current
        eta = self.eta_seconds()
        now = f"now {cur['series']} phase {cur['done'] + 1}/{cur['n']} ({cur.get('phase_label', '')})" if cur else ""
        self.queue_label.setText(f"{len(active)} stud{'y' if len(active) == 1 else 'ies'} in the queue · {now} · "
                                 f"about {int(eta // 60)} min left")

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    # ------------------------------------------------------------------ queue
    def add(self, entries: list[StudyEntry]) -> None:
        queued = {j["study_uid"] for j in self.jobs if j["status"] in ("queued", "running", "paused")}
        for e in entries:
            if e.study_uid in queued:
                continue
            # the functional series: the multiphase series with the most phases (the CLI applies the same rule)
            mp = max(e.multiphase, key=lambda m: m.n_phases) if e.multiphase else None
            uid = mp.series_uid if mp else None
            self.jobs.append({
                "study_uid": e.study_uid, "entry": e, "series_uid": uid, "status": "queued",
                "series": f"#{mp.number} {mp.description}" if mp else "", "n": mp.n_phases if mp else 0,
                "done": 0, "summary": {}, "t0": None, "seconds": None, "message": "",
            })
            st = next((x for x in fourd_status(e) if x.series_uid == uid), None)
            self.jobs[-1]["done"] = st.n_done if st else 0  # saved phases are reused, not segmented again
        self._render()
        if not self.is_running():
            self.start()

    def start(self) -> None:
        if self.is_running():
            return
        if not any(j["status"] == "queued" for j in self.jobs):
            return
        from cardiac_cta.segmentation import totalseg
        from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES

        try:
            ready = totalseg.availability(HEARTCHAMBERS_HIGHRES).state(HEARTCHAMBERS_HIGHRES) == totalseg.ModelState.READY
        except Exception:  # noqa: BLE001
            ready = False
        if not ready:
            QMessageBox.information(self, "Batch", "The chamber model is not ready: enter the licence and install the "
                                                   "weights in the Segmentation tab first.")
            return
        if self.host.worker is not None and self.host.worker.is_running() or self.host.fourd.is_running():
            QMessageBox.information(self, "Batch", "A segmentation is running in the viewer. The batch starts when you "
                                                   "press Start batch again after it finishes.")
            return
        self._stopping = False
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._next()

    def stop(self) -> None:
        self._stopping = True
        self.stop_button.setEnabled(False)
        self.host._status("Batch will stop after the current study.", busy=False)

    def _next(self) -> None:
        job = next((j for j in self.jobs if j["status"] == "queued"), None)
        if job is None or getattr(self, "_stopping", False):
            self.current = None
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self._write_summary()
            self.host.seg_progress.note("Batch finished") if job is None else None
            self.page.refresh()
            return
        from cardiac_cta.segmentation import totalseg

        e: StudyEntry = job["entry"]
        out = self.out_dir() / f"{e.pseudonym()}_series{job['series'].split()[0].lstrip('#') if job['series'] else ''}"
        job["out"] = str(out)
        args = ["--analyze", e.source_path, "--all-phases", "--out", str(out),
                "--device", self.host.device_combo.currentData() or "auto"]
        if job["series_uid"]:
            args += ["--series-uid", job["series_uid"]]
        threads = self.host.threads_spin.value()
        if threads:
            args += ["--threads", str(threads)]
        cmd = totalseg.cli_command(*args)
        self.current = job
        st = next((x for x in fourd_status(e) if x.series_uid == job["series_uid"]), None)
        job["done"] = st.n_done if st else 0
        job["status"], job["t0"] = "running", time.time()
        self._render()
        self.proc = QProcess(self)
        env = totalseg.worker_environment(threads or None)
        from PySide6.QtCore import QProcessEnvironment

        penv = QProcessEnvironment()
        for k, v in env.items():
            penv.insert(k, v)
        self.proc.setProcessEnvironment(penv)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self._buf = ""
        self._log = []
        n_q = sum(j["status"] == "queued" for j in self.jobs)
        self.host.seg_progress.start(f"Batch {e.pseudonym()}", len(self.jobs) - n_q, len(self.jobs))
        self.proc.start(cmd[0], cmd[1:])

    def _read(self) -> None:
        self._buf += bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip("\r")
            self._log.append(line)
            if line.startswith("@@BATCH "):
                try:
                    self._event(json.loads(line[8:]))
                except ValueError:
                    pass

    def _event(self, ev: dict) -> None:
        job = self.current
        if job is None:
            return
        kind = ev.get("event")
        if kind == "series":
            job["series"] = f"#{ev.get('number')} {ev.get('description', '')}"
            job["n"] = ev.get("n_phases", job["n"])
        elif kind == "phase_start":
            job["message"] = f"segmenting {ev.get('label', '')}"
            job["phase_label"] = ev.get("label", "")
            self.host.seg_progress.stage(f"{ev.get('label', '')} ({job['done'] + 1}/{job['n']})",
                                         int(100 * job["done"] / max(job["n"], 1)))
        elif kind == "phase":
            if ev.get("status") == "done":
                job["done"] = min(job["n"], job["done"] + 1)
                if ev.get("seconds"):
                    self._phase_secs.append(float(ev["seconds"]))
            elif ev.get("status") == "failed":
                job["message"] = f"{ev.get('label')}: {ev.get('text', '')[:80]}"
        elif kind == "function":
            job["summary"] = ev.get("summary") or {}
            job["provisional"] = bool(ev.get("provisional"))
            if ev.get("run_dir"):
                job["run_dir"] = ev.get("run_dir")
        elif kind == "error":
            job["message"] = ev.get("text", "")
        self._render()
        self.page.update_progress(job["study_uid"])

    def _finished(self, code: int, _status=None) -> None:
        job = self.current
        if job is not None:
            job["seconds"] = time.time() - (job["t0"] or time.time())
            s = job["summary"]
            interrupt = job.pop("_interrupt", None)
            if interrupt:
                job["status"], job["message"] = interrupt, f"{interrupt} by user; finished phases kept"
            elif code == 0 and s:
                job["status"] = "done" if s.get("n_done") == s.get("n_phases") else "partial"
            else:
                job["status"] = "failed"
                if not job["message"]:
                    job["message"] = next((ln for ln in reversed(self._log) if ln.strip()), f"exit code {code}")[:160]
            try:
                Path(job["out"]).mkdir(parents=True, exist_ok=True)
                (Path(job["out"]) / "batch_log.txt").write_text("\n".join(self._log), encoding="utf-8")
            except OSError:
                pass
            self.host.seg_progress.finish(job["status"] not in ("failed",), f"{job['status']}: {job['series']}",
                                          last=not any(j["status"] == "queued" for j in self.jobs))
        self._render()
        self.page.refresh()
        self._next()

    # ------------------------------------------------------------------ table / output
    def _row_values(self, j: dict) -> list[str]:
        s = j["summary"] or {}
        lv, rv = s.get("LV") or {}, s.get("RV") or {}
        mass = (s.get("LV_mass_g") or {}).get("at_ed")
        status = j["status"]
        if status == "running":
            status = f"running {j['done']}/{j['n']}" + (" · EF provisional" if j.get("provisional") and s else "")
        elif j["message"] and status in ("failed", "partial"):
            status += f": {j['message']}"

        def f(v, fmt="{:.0f}"):
            return "" if v is None else fmt.format(v)

        return [
            j["entry"].pseudonym() if not self.page.show_ids.isChecked() else j["entry"].patient_name.replace("^", ", "),
            j["series"], status, f"{j['done']}/{j['n']}" if j["n"] else "",
            f(lv.get("EDV")), f(lv.get("ESV")), f(lv.get("EF"), "{:.1f}%"),
            f(rv.get("EDV")), f(rv.get("ESV")), f(rv.get("EF"), "{:.1f}%"),
            f((s.get("regurgitation") or {}).get("volume_ml")), f((s.get("regurgitation") or {}).get("fraction_percent"), "{:.0f}%"),
            f(mass), "" if j["seconds"] is None else f"{int(j['seconds']) // 60}:{int(j['seconds']) % 60:02d}",
        ]

    def _render(self) -> None:
        self.table.setRowCount(len(self.jobs))
        colors = {"done": QColor(70, 200, 110), "partial": QColor(230, 170, 60), "failed": QColor(220, 90, 90),
                  "paused": QColor(150, 160, 175), "cancelled": QColor(150, 160, 175)}
        for r, j in enumerate(self.jobs):
            for c, v in enumerate(self._row_values(j)):
                item = QTableWidgetItem(v)
                if c >= 3:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 2:
                    key = j["status"]
                    if key in colors:
                        item.setForeground(colors[key])
                    item.setToolTip(j["message"])
                self.table.setItem(r, c, item)
        self._update_queue_label()
        n_done = sum(j["status"] in ("done", "partial") for j in self.jobs)
        if hasattr(self.page, "queue_button"):
            self.page.queue_button.setText(f"Batch queue ({n_done}/{len(self.jobs)})" if self.jobs else "Batch queue")

    def _write_summary(self) -> None:
        rows = [j for j in self.jobs if j["summary"]]
        if not rows:
            return
        out = self.out_dir()
        out.mkdir(parents=True, exist_ok=True)
        fields = ["study", "series", "status", "phases_done", "phases"]
        for k in ("LV", "RV"):
            fields += [f"{k}_ED_phase", f"{k}_ES_phase", f"{k}_EDV_ml", f"{k}_ESV_ml", f"{k}_SV_ml", f"{k}_EF_percent",
                       f"{k}_adjusted"]
        fields += ["regurgitant_volume_ml", "regurgitant_fraction_percent", "regurgitation_formula",
                   "LV_mass_at_ED_g", "LV_mass_mean_g", "export_folder"]
        with open(out / "batch_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for j in rows:
                s = j["summary"]
                d = {"study": j["entry"].pseudonym(), "series": j["series"], "status": j["status"],
                     "phases_done": s.get("n_done"), "phases": s.get("n_phases"),
                     "LV_mass_at_ED_g": (s.get("LV_mass_g") or {}).get("at_ed"),
                     "LV_mass_mean_g": (s.get("LV_mass_g") or {}).get("mean"), "export_folder": j.get("out")}
                reg = s.get("regurgitation") or {}
                d.update({"regurgitant_volume_ml": reg.get("volume_ml"),
                          "regurgitant_fraction_percent": reg.get("fraction_percent"),
                          "regurgitation_formula": reg.get("formula")})
                for k in ("LV", "RV"):
                    v = s.get(k) or {}
                    d.update({f"{k}_ED_phase": v.get("ED"), f"{k}_ES_phase": v.get("ES"), f"{k}_EDV_ml": v.get("EDV"),
                              f"{k}_ESV_ml": v.get("ESV"), f"{k}_SV_ml": v.get("SV"), f"{k}_EF_percent": v.get("EF"),
                              f"{k}_adjusted": v.get("adjusted")})
                w.writerow(d)

    def open_selected(self) -> None:
        self.open_row(self.table.currentRow())

    def open_row(self, r: int) -> None:
        if r < 0 or r >= len(self.jobs):
            return
        j = self.jobs[r]
        if j["status"] in ("queued", "running"):
            return
        self.page.openStudy.emit(j["entry"], ("4d", j["series_uid"]))
