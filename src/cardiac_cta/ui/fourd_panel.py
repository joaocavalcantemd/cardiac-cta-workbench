"""4D (multiphase) panel: segment every phase, plot volume-time curves, choose ED / ES per ventricle, report function.

Each phase is processed in turn: read the phase from DICOM, run the chamber model in the worker process, refine
with the auto-proposed annular planes and store the per-phase result in the run folder (so an interrupted run
resumes where it stopped). Only one phase's images are held in memory at a time.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import SimpleITK as sitk
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cardiac_cta import cine as cine_mod
from cardiac_cta import fourd, session_store
from cardiac_cta.dicom.loader import load_series
from cardiac_cta.labels import BY_CODE, BY_KEY
from cardiac_cta.logging_config import get_logger
from cardiac_cta.segmentation import totalseg
from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES
from cardiac_cta.ui.tasks import Task, WorkerProcess

log = get_logger("ui.fourd")
CURVE_COLORS = {k: QColor(*BY_KEY[k].color) for k in fourd.CURVE_KEYS}


class VolumeCurve(QWidget):
    """Volume (mL) against % R-R for LV, RV, LA, RA; ED / ES markers per ventricle; click selects a phase."""

    phaseClicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.phases: list[fourd.PhaseResult] = []
        self.functions: dict[str, fourd.VentricleFunction] = {}
        self.current: int | None = None
        self.setMinimumHeight(190)
        self._xy: list[tuple[int, float]] = []  # (phase index, x pixel)

    def set_data(self, phases, functions, current=None) -> None:
        self.phases, self.functions, self.current = phases, functions, current
        self.update()

    def _x_of(self, i: int, n: int) -> float:
        p = self.phases[i].percent
        return p if p is not None else 100.0 * i / max(n, 1)

    def paintEvent(self, _e) -> None:  # noqa: N802
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.fillRect(self.rect(), QColor(14, 16, 22))
        left, right, top, bottom = 44, 10, 18, 26
        plot = QRectF(left, top, max(10, self.width() - left - right), max(10, self.height() - top - bottom))
        done = [(i, p) for i, p in enumerate(self.phases) if p.status == "done"]
        qp.setPen(QColor(150, 155, 165))
        qp.setFont(QFont(self.font().family(), 8))
        if not done:
            qp.drawText(self.rect(), Qt.AlignCenter, "Volume-time curves appear here as phases finish")
            return
        n = len(self.phases)
        vals = [p.volumes.get(k) for _, p in done for k in fourd.CURVE_KEYS if p.volumes.get(k)]
        vmax = max(vals) * 1.08 if vals else 100.0
        vmin = 0.0
        xs = [self._x_of(i, n) for i in range(n)]
        xmin, xmax = (0.0, 100.0) if all(p.percent is not None for p in self.phases) else (min(xs), max(xs) or 1)

        def to_px(x, v):
            return QPointF(plot.left() + (x - xmin) / max(xmax - xmin, 1e-6) * plot.width(),
                           plot.bottom() - (v - vmin) / max(vmax - vmin, 1e-6) * plot.height())

        # axes and grid
        qp.setPen(QPen(QColor(55, 60, 70), 1))
        for frac in (0.25, 0.5, 0.75, 1.0):
            y = plot.bottom() - frac * plot.height()
            qp.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            qp.drawText(QRectF(0, y - 7, left - 4, 14), Qt.AlignRight | Qt.AlignVCenter, f"{vmin + frac * (vmax - vmin):.0f}")
        if all(p.percent is not None for p in self.phases):
            ticks = [(x, f"{x}%") for x in range(0, 101, 20)]
        else:  # no % R-R in the DICOM: phases in acquisition order
            ticks = [(xs[i], str(i + 1)) for i in range(0, n, max(1, n // 6))]
        for x, text in ticks:
            px = to_px(x, 0).x()
            qp.drawText(QRectF(px - 18, plot.bottom() + 4, 36, 14), Qt.AlignCenter, text)
        qp.drawText(QRectF(0, 0, left + 40, 14), Qt.AlignLeft, "mL")
        # current phase
        if self.current is not None and self.current < n:
            px = to_px(xs[self.current], 0).x()
            qp.setPen(QPen(QColor(200, 200, 200, 120), 1, Qt.DashLine))
            qp.drawLine(QPointF(px, plot.top()), QPointF(px, plot.bottom()))
        # curves
        for k in fourd.CURVE_KEYS:
            pts = [(xs[i], p.volumes[k]) for i, p in done if p.volumes.get(k)]
            if len(pts) < 1:
                continue
            path = QPainterPath()
            for j, (x, v) in enumerate(pts):
                (path.moveTo if j == 0 else path.lineTo)(to_px(x, v))
            qp.setPen(QPen(CURVE_COLORS[k], 2 if k in fourd.VENTRICLES else 1.3))
            qp.setBrush(Qt.NoBrush)
            qp.drawPath(path)
            qp.setBrush(CURVE_COLORS[k])
            for x, v in pts:
                qp.drawEllipse(to_px(x, v), 2.5, 2.5)
        # ED / ES markers
        for k, f in self.functions.items():
            for tag, idx in (("ED", f.ed_index), ("ES", f.es_index)):
                if idx is None or self.phases[idx].status != "done":
                    continue
                pt = to_px(xs[idx], self.phases[idx].volumes[k])
                qp.setPen(QPen(QColor(255, 255, 255), 1.5))
                qp.setBrush(CURVE_COLORS[k])
                qp.drawEllipse(pt, 5, 5)
                qp.setPen(CURVE_COLORS[k])
                # LV labels to the left of the point, RV to the right, so neighbouring markers do not overlap
                dx = -64 if k == "LV" else 6
                dy = -18 if tag == "ED" else 4
                align = (Qt.AlignRight if k == "LV" else Qt.AlignLeft) | Qt.AlignVCenter
                qp.drawText(QRectF(pt.x() + dx, pt.y() + dy, 58, 14), align, f"{k} {tag}")
        # legend
        lx = plot.right() - 150
        for j, k in enumerate(fourd.CURVE_KEYS):
            qp.setPen(QPen(CURVE_COLORS[k], 2))
            qp.drawLine(QPointF(lx + j * 38, 9), QPointF(lx + j * 38 + 12, 9))
            qp.setPen(QColor(200, 200, 205))
            qp.drawText(QPointF(lx + j * 38 + 15, 13), k)
        self._xy = [(i, to_px(xs[i], 0).x()) for i in range(n)]
        qp.end()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if not self._xy:
            return
        x = e.position().x()
        i, px = min(self._xy, key=lambda t: abs(t[1] - x))
        if abs(px - x) < 20 and self.phases[i].status == "done":
            self.phaseClicked.emit(i)


class FourDPanel(QWidget):
    """Lives in the right dock. ``host`` is the main window (task runner, device/threads settings, viewer)."""

    progressChanged = Signal(str)  # study UID: a phase started / finished (the study list shows it live)

    def __init__(self, host) -> None:
        super().__init__()
        self.host = host
        self.groups: dict[str, list] = {}
        self.infos: list = []
        self.phases: list[fourd.PhaseResult] = []
        self.functions: dict[str, fourd.VentricleFunction] = {}
        self.queue: list[int] = []
        self.out_dir: Path | None = None
        self.worker: WorkerProcess | None = None
        self.current_index: int | None = None
        self._t0 = 0.0
        self._phase_t0 = 0.0
        self._manual: dict[str, tuple[int | None, int | None]] = {k: (None, None) for k in fourd.VENTRICLES}
        self.cine: cine_mod.Cine | None = None
        self._cine_key: tuple | None = None
        self._cine_pos = 0
        self._play_t0, self._play_pos0 = 0.0, 0
        self._cine_shown = False  # the viewer currently shows cine frames
        self._cine_loading = False
        self.edited_phases: set[str] = set()
        self.cine_timer = QTimer(self)
        self.cine_timer.timeout.connect(self._cine_tick)

        lay = QVBoxLayout(self)
        about = (
            "Segments every phase of a multiphase series with the chamber model, limits each mask with the "
            "auto-proposed valve planes, and plots the volumes over the cardiac cycle. ED and ES are proposed per "
            "ventricle (largest / smallest volume) and can be changed. EF is shown only with adequate cycle "
            "coverage."
        )
        form = QFormLayout()
        self.series_combo = QComboBox()
        self.series_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.series_combo.setMinimumContentsLength(14)
        self.series_combo.currentIndexChanged.connect(self._series_changed)
        form.addRow("Series:", self.series_combo)
        lay.addLayout(form)
        # Cine: play the segmented phases through the cardiac cycle in the MPR and 3D views.
        row = QHBoxLayout()
        self.play_button = QPushButton("▶ Play")
        self.play_button.setToolTip("Play the segmentation through the cardiac cycle (all segmented phases)")
        self.play_button.setStyleSheet("font-weight:bold")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_play)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_slider.setToolTip("Phase shown (drag to step through the cycle)")
        self.frame_slider.valueChanged.connect(self._slider_moved)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 30)
        self.fps_spin.setValue(8)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.setToolTip("Cine speed (phases per second)")
        self.fps_spin.valueChanged.connect(self._fps_changed)
        row.addWidget(self.play_button)
        row.addWidget(self.frame_slider, 1)
        row.addWidget(self.fps_spin)
        lay.addLayout(row)
        self.cine_label = QLabel("")
        self.cine_label.setStyleSheet("color:#9aa3ad")
        lay.addWidget(self.cine_label)

        self.curve = VolumeCurve()
        self.curve.phaseClicked.connect(self._curve_clicked)
        self.curve.setToolTip(about)
        self.curve.setMinimumHeight(170)
        lay.addWidget(self.curve, 2)

        sel = QFormLayout()
        self.ed_es: dict[str, tuple[QComboBox, QComboBox]] = {}
        for k in fourd.VENTRICLES:
            r = QHBoxLayout()
            ed, es = QComboBox(), QComboBox()
            for c in (ed, es):
                c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                c.setMinimumContentsLength(6)
            ed.activated.connect(lambda _i, key=k: self._ed_es_chosen(key))
            es.activated.connect(lambda _i, key=k: self._ed_es_chosen(key))
            r.addWidget(QLabel("ED"))
            r.addWidget(ed, 1)
            r.addWidget(QLabel("ES"))
            r.addWidget(es, 1)
            sel.addRow(f"{k}:", r)
            self.ed_es[k] = (ed, es)
        lay.addLayout(sel)
        self.function_label = QLabel("")
        self.function_label.setWordWrap(True)
        self.function_label.setTextFormat(Qt.RichText)
        self.function_label.setToolTip(fourd.REGURG_NOTE)
        lay.addWidget(self.function_label)

        form2 = QFormLayout()
        self.selection_combo = QComboBox()
        self.selection_combo.addItem("All phases", "all")
        self.selection_combo.addItem("Every 10 % (faster)", "step10")
        self.selection_combo.addItem("Add neighbours of ED / ES", "extremes")
        form2.addRow("Phases:", self.selection_combo)
        lay.addLayout(form2)
        row = QHBoxLayout()
        self.run_button = QPushButton("Segment phases")
        self.run_button.setStyleSheet("font-weight:bold")
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Stop")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.stop)
        row.addWidget(self.run_button)
        row.addWidget(self.cancel_button)
        lay.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        lay.addWidget(self.progress)
        self.status = QLabel("Scan a study with a multiphase series to begin.")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Phase", "ED/ES", "LV", "RV", "LA", "RA", "MYO", "Mass"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        # Fixed widths that always hold 4-digit numbers and "LV ED" (also with Windows display scaling); compact
        # ED / ES marks with the full text in the tooltip.
        hh.setSectionResizeMode(QHeaderView.Fixed)
        hh.setMinimumSectionSize(20)
        fm = self.table.fontMetrics()
        num_w = max(fm.horizontalAdvance("0000"), hh.fontMetrics().horizontalAdvance("Mass")) + 10
        self.table.setColumnWidth(0, fm.horizontalAdvance("100%") + 12)
        for c in range(2, 8):
            self.table.setColumnWidth(c, num_w)
        self.table.setColumnWidth(1, max(fm.horizontalAdvance("LV ED+"), hh.fontMetrics().horizontalAdvance("ED/ES")) + 14)
        self.table.horizontalHeaderItem(1).setToolTip("End-diastole / end-systole phase of each ventricle")
        self.table.verticalHeader().setDefaultSectionSize(fm.height() + 6)  # compact rows: more phases visible
        self.table.setTextElideMode(Qt.ElideRight)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.view_phase(r))
        self.table.setMinimumHeight(230)
        self.table.setToolTip('Volumes in mL; Mass = LV mass in g (myocardial volume x 1.05 g/mL)')
        lay.addWidget(self.table, 3)
        row = QHBoxLayout()
        view = QPushButton("View selected phase")
        view.clicked.connect(lambda: self.view_phase(self.table.currentRow()))
        export = QPushButton("Export 4D results…")
        export.clicked.connect(self.export)
        save = QPushButton("Save session")
        save.setToolTip("Save this 4D analysis (ED / ES choices, corrected phases, results); it is also saved "
                        "automatically after each change")
        save.clicked.connect(lambda: (self.save_session(), self.host._status("4D session saved.", busy=False)))
        view.setText("View phase")
        export.setText("Export…")
        row.addWidget(view)
        row.addWidget(save)
        row.addWidget(export)
        lay.addLayout(row)

    # ------------------------------------------------------------------ series
    def set_series(self, series: list) -> None:
        self.groups = fourd.multiphase_groups(series)
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        for uid, phases in self.groups.items():
            s = phases[0]
            self.series_combo.addItem(f"#{s.series_number} {s.description} ({len(phases)} phases)", uid)
        self.series_combo.blockSignals(False)
        if self.groups:
            self._series_changed()
        else:
            self.status.setText("No multiphase series in this study (a series with at least 3 phases is needed).")
            self.infos, self.phases = [], []
            self._refresh()

    def _series_changed(self) -> None:
        uid = self.series_combo.currentData()
        if uid is None or self.is_running():
            return
        self.stop_cine()
        self.cine, self._cine_key = None, None
        self.infos = self.groups[uid]
        self.out_dir = fourd.run_folder(self.infos[0].study_uid, uid)
        self.phases = []
        for info in self.infos:
            pr = fourd.PhaseResult(label=info.phase_label, percent=fourd.phase_percent(info.phase_label))
            cached = self._phase_dir(pr, len(self.phases)) / "phase_result.json"
            if cached.exists():
                try:
                    pr = fourd.PhaseResult(**json.loads(cached.read_text(encoding="utf-8")))
                except (ValueError, TypeError):
                    pass
            self.phases.append(pr)
        saved = session_store.load_fourd(self.out_dir)
        self._manual = {k: (None, None) for k in fourd.VENTRICLES}
        for k, v in (saved.get("manual_ed_es") or {}).items():
            if k in self._manual and isinstance(v, list) and len(v) == 2:
                self._manual[k] = (v[0], v[1])
        self.edited_phases = set(saved.get("edited_phases") or [])
        n_done = sum(p.status == "done" for p in self.phases)
        if n_done:
            self.status.setText(f"{n_done} of {len(self.phases)} phases already segmented (saved results loaded). "
                                "Segment phases only runs the ones that are missing.")
            if n_done == len(self.phases):
                self.progress.setValue(100)
        else:
            self.status.setText("Choose the phases and press Segment phases.")
        self._refresh()
        if n_done:
            self.save_session()

    def save_session(self) -> None:
        """Keep the 4D session (ED / ES choices, corrected phases, summary) so it can be reopened and edited."""
        if not self.infos or self.out_dir is None or not any(p.status == "done" for p in self.phases):
            return
        src = getattr(self.host, "source_path", None)
        try:
            session_store.save_fourd(
                self.out_dir, study_uid=self.infos[0].study_uid, series_uid=self.infos[0].series_uid,
                source_path=str(src or ""), series_number=self.infos[0].series_number,
                description=self.infos[0].description, manual=self._manual, edited_phases=sorted(self.edited_phases),
                summary=fourd.function_summary(self.phases, self.functions),
            )
        except OSError as exc:
            log.warning("4D session not saved: %s", exc)

    def save_phase_correction(self, run_dir: Path, session) -> bool:
        """The user edited one phase (landmarks / refinement): store it in the phase folder and update the curve."""
        i = next((n for n, p in enumerate(self.phases) if p.run_dir and Path(p.run_dir) == Path(run_dir)), None)
        if i is None or session.ai is None or session.refined is None:
            return False
        from cardiac_cta.landmarks.model import save_landmarks

        pdir = Path(run_dir)
        ref = pdir / "segmentation_refined_labels.nii.gz"
        auto = pdir / "segmentation_refined_labels_auto.nii.gz"
        if ref.exists() and not auto.exists():
            ref.replace(auto)  # keep the automatic result for comparison
        sitk.WriteImage(session.refined.labels, str(ref), useCompression=True)
        save_landmarks(pdir / "landmarks.json", session.landmarks, {"edited": True})
        old = self.phases[i]
        res = fourd.fill_phase_result(fourd.PhaseResult(label=old.label, percent=old.percent), session.ai, session.refined,
                                      session.landmarks)
        res.seconds, res.run_dir = old.seconds, old.run_dir
        res.message = (old.message + "; " if old.message and "edited" not in old.message else "") + "edited by user"
        (pdir / "phase_result.json").write_text(json.dumps(fourd.asdict(res), indent=2), encoding="utf-8")
        self.phases[i] = res
        self.edited_phases.add(old.label)
        self.cine, self._cine_key = None, None  # rebuilt with the corrected masks on the next Play
        self._refresh()
        self.save_session()
        self.status.setText(f"{old.label}: corrected masks saved; volumes and function updated.")
        return True

    def open_series(self, uid: str, segment_missing: bool = True) -> None:
        """One click from the Study panel: reuse saved phases and play them, or segment the missing ones
        (``segment_missing=False``: only show what is saved, e.g. when reopening a session)."""
        pos = self.series_combo.findData(uid)
        if pos < 0 or self.is_running():
            return
        if pos != self.series_combo.currentIndex():
            self.series_combo.setCurrentIndex(pos)  # loads saved results
        pct = [p.percent for p in self.phases]
        wanted = fourd.default_phase_selection(pct)
        if all(self.phases[i].status == "done" for i in wanted) and len(self._cine_items()) >= 2:
            if not self.cine_timer.isActive():
                self.toggle_play()
        elif segment_missing:
            self.start()
        elif len(self._cine_items()) >= 2 and not self.cine_timer.isActive():
            self.toggle_play()

    def live_progress(self) -> dict | None:
        """The running 4D segmentation (for the study list): study / series, phases done, current phase."""
        if not self.infos or not self.phases:
            return None
        return {
            "study_uid": self.infos[0].study_uid,
            "series_uid": self.series_combo.currentData(),
            "done": sum(p.status == "done" for p in self.phases),
            "n": len(self.phases),
            "running": self.is_running(),
            "label": next((p.label for p in self.phases if p.status == "running"), ""),
        }

    def _emit_progress(self) -> None:
        if self.infos:
            self.progressChanged.emit(self.infos[0].study_uid)

    def _phase_dir(self, pr: fourd.PhaseResult, idx: int) -> Path:
        return fourd.phase_dir(self.out_dir, pr.percent, idx)

    # ------------------------------------------------------------------ running
    def is_running(self) -> bool:
        return bool(self.queue) or (self.worker is not None and self.worker.is_running())

    def start(self) -> None:
        if not self.infos:
            return
        if self.host.worker is not None and self.host.worker.is_running():
            QMessageBox.warning(self, "4D", "A segmentation is already running. Wait for it or cancel it first.")
            return
        if self.host.studies.batch.is_running():
            QMessageBox.information(self, "4D", "Batch analysis is using the GPU. Add this study to the batch "
                                                "(Studies page), or segment it when the batch has finished.")
            return
        spec = HEARTCHAMBERS_HIGHRES
        if totalseg.availability(spec).state(spec) != totalseg.ModelState.READY:
            QMessageBox.information(self, "4D", "The chamber model is not ready: enter the licence and install the weights in the Segmentation tab.")
            return
        mode = self.selection_combo.currentData()
        pct = [p.percent for p in self.phases]
        if mode == "all":
            idx = list(range(len(self.phases)))
        elif mode == "extremes":
            done = {i: p.volumes.get("LV") for i, p in enumerate(self.phases) if p.status == "done" and p.volumes.get("LV")}
            analysed = [i for i, p in enumerate(self.phases) if p.status == "done"]
            idx = []
            for k in fourd.VENTRICLES:
                vols = {i: self.phases[i].volumes.get(k) for i in done if self.phases[i].volumes.get(k)}
                idx += [i for i in fourd.neighbours_of_extremes(pct, analysed, vols) if i not in idx]
            if not idx:
                self.status.setText("No unanalysed neighbours of ED / ES left.")
                return
        else:
            idx = fourd.default_phase_selection(pct)
        self.queue = [i for i in idx if self.phases[i].status != "done"]
        if not self.queue:
            self.status.setText("All selected phases are already segmented (results are kept in the run folder).")
            self._refresh()
            return
        self.stop_cine()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._n_total = len(self.queue)
        self._t0 = time.time()
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.host.auto_chain = []
        self._next()

    def stop(self) -> None:
        self.queue = []
        if self.worker is not None and self.worker.is_running():
            self.worker.kill()
        self.status.setText("Stopped. Finished phases are kept; press Segment phases to continue.")
        self._finish()
        self._emit_progress()

    def _finish(self) -> None:
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.host.seg_progress.finish(True, "4D run finished", last=True) if self.host.seg_progress.isVisible() else None

    def _next(self) -> None:
        if not self.queue:
            el = int(time.time() - self._t0)
            self.status.setText(f"Finished in {el // 60}:{el % 60:02d}. Press Play to see the segmentation through the cycle.")
            self.progress.setValue(100)
            self._finish()
            self._refresh()
            self.save_session()
            self._emit_progress()
            return
        # ED / ES first: the phases that decide EDV / ESV / EF, then the rest of the cycle
        done_vols = {n: p.volumes for n, p in enumerate(self.phases) if p.status == "done"}
        i = fourd.next_phase([p.percent for p in self.phases], self.queue, done_vols)
        self.queue.remove(i)
        pr = self.phases[i]
        pr.status = "running"
        self.current_index = i
        self._phase_t0 = time.time()
        done_n = self._n_total - len(self.queue) - 1
        self.progress.setValue(int(100 * done_n / max(self._n_total, 1)))
        self.status.setText(f"Phase {done_n + 1} of {self._n_total} ({pr.label}): reading images…")
        self.host.seg_progress.start(f"4D {pr.label}", done_n + 1, self._n_total)
        self._refresh()
        self._emit_progress()
        info = self.infos[i]
        pdir = self._phase_dir(pr, i)
        pdir.mkdir(parents=True, exist_ok=True)

        def job(progress, cancelled):
            vol = load_series(info, progress=progress, cancelled=cancelled)
            sitk.WriteImage(vol.image, str(pdir / "ct.nii.gz"), useCompression=True)
            return vol.image

        self.host._run_task(Task(job), lambda img: self._run_model(i, img), on_fail=lambda m: self._phase_failed(i, m))

    def _run_model(self, i: int, ct_image) -> None:
        if not self.cancel_button.isEnabled():
            return
        pr = self.phases[i]
        pdir = self._phase_dir(pr, i)
        self.status.setText(self.status.text().replace("reading images…", "AI segmentation…"))
        cmd = totalseg.worker_command(
            "run", "--model", HEARTCHAMBERS_HIGHRES.id, "--input", str(pdir / "ct.nii.gz"),
            "--output", str(pdir / "model_output.nii.gz"), "--threads", str(self.host.threads_spin.value()),
            "--device", self.host.device_combo.currentData(),
        )
        totalseg.ensure_config()
        self.worker = WorkerProcess(cmd, totalseg.worker_environment(self.host.threads_spin.value()), self)
        self.worker.steps.connect(self.host.seg_progress.on_steps)
        self.worker.event.connect(self._worker_event)
        self.worker.finished.connect(lambda code: self._model_done(i, ct_image, code))
        self._ct_image = ct_image
        self.worker.start()

    def _worker_event(self, ev: dict) -> None:
        if ev.get("event") == "versions":
            self.host.seg_progress.model_device = "GPU · " + str(ev.get("gpu")) if ev.get("device") == "gpu" else "CPU"
        elif ev.get("event") == "stage":
            self.host.seg_progress.stage(ev.get("text", "")[:60])

    def _model_done(self, i: int, ct_image, code: int) -> None:
        pr = self.phases[i]
        pdir = self._phase_dir(pr, i)
        errors = [e.get("text", "") for e in (self.worker.events if self.worker else []) if e.get("event") == "error"]
        done = next((e for e in (self.worker.events if self.worker else []) if e.get("event") == "done"), {})
        (pdir / "worker.log").write_text("\n".join(self.worker.output if self.worker else []), encoding="utf-8")
        if code != 0 or not (pdir / "model_output.nii.gz").exists():
            self._phase_failed(i, errors[-1] if errors else f"exit code {code}")
            return
        seconds = time.time() - self._phase_t0
        self.host.seg_progress.stage("valve planes and volumes", 97)

        def job(progress, cancelled):
            ai, refined, landmarks, _ = fourd.postprocess_phase(pdir / "model_output.nii.gz", ct_image, HEARTCHAMBERS_HIGHRES,
                                                                {"device": done.get("device")})
            res = fourd.fill_phase_result(fourd.PhaseResult(label=pr.label, percent=pr.percent), ai, refined, landmarks)
            sitk.WriteImage(refined.labels, str(pdir / "segmentation_refined_labels.nii.gz"), useCompression=True)
            return res

        def finished(res: fourd.PhaseResult):
            res.seconds = round(seconds, 1)
            res.run_dir = str(pdir)
            res.message = f"device {done.get('device', '?')}"
            (pdir / "ct.nii.gz").unlink(missing_ok=True)
            (pdir / "phase_result.json").write_text(json.dumps(fourd.asdict(res), indent=2), encoding="utf-8")
            self.phases[i] = res
            self.host.seg_progress.finish(True, f"LV {res.volumes.get('LV', 0):.0f} mL", last=not self.queue)
            self._refresh()
            self._next()

        self.host._run_task(Task(job), finished, on_fail=lambda m: self._phase_failed(i, m))

    def _phase_failed(self, i: int, msg: str) -> None:
        self.phases[i].status = "failed"
        self.phases[i].message = msg[:200]
        log.warning("4D phase %s failed: %s", self.phases[i].label, msg[:200])
        self.host.seg_progress.finish(False, msg)
        self._refresh()
        if self.cancel_button.isEnabled():
            self._next()

    # ------------------------------------------------------------------ results
    def _ed_es_chosen(self, key: str) -> None:
        ed, es = self.ed_es[key]
        self._manual[key] = (ed.currentData(), es.currentData())
        self._refresh()
        self.save_session()

    def _refresh(self) -> None:
        self.functions = {k: fourd.ventricular_function(self.phases, k, *self._manual[k]) for k in fourd.VENTRICLES}
        # ED / ES combos
        for k, (ed, es) in self.ed_es.items():
            f = self.functions[k]
            for combo, chosen, auto in ((ed, f.ed_index, f.ed_auto), (es, f.es_index, f.es_auto)):
                combo.blockSignals(True)
                combo.clear()
                for i, p in enumerate(self.phases):
                    if p.status == "done" and p.volumes.get(k):
                        combo.addItem(f"{p.label.replace(' R-R', '')}{' (auto)' if i == auto else ''}", i)
                if chosen is not None:
                    combo.setCurrentIndex(max(0, combo.findData(chosen)))
                combo.blockSignals(False)
        ok, why = fourd.coverage_check(self.phases)
        lines = []
        for k, f in self.functions.items():
            if ok and f.ef is not None:
                adj = " <span style='color:#e0a040'>(adjusted)</span>" if f.adjusted else ""
                lines.append(
                    f"<b>{k}</b>: EDV {f.edv:.0f} mL · ESV {f.esv:.0f} mL · SV {f.sv:.0f} mL · <b>EF {f.ef:.0f}%</b>{adj}"
                )
        reg = fourd.regurgitation(self.functions) if ok else None
        if reg is not None and reg["fraction_percent"] is not None:
            lines.append(
                f"<b>Regurgitant volume</b> {reg['volume_ml']:.0f} mL ({reg['larger']} SV − {reg['smaller']} SV) · "
                f"<b>RF {reg['fraction_percent']:.0f}%</b> (RVol / {reg['larger']} SV)"
            )
        mass = fourd.lv_mass_summary(self.phases, self.functions)
        if mass["at_ed"] is not None:
            lines.append(f"<b>LV mass</b> {mass['at_ed']:.0f} g at LV ED · mean {mass['mean']:.0f} g over {mass['n']} phases")
        if not ok:
            lines.append(f"<span style='color:#9aa3ad'>Function not reported: {why}</span>")
        lines.append("<small style='color:#9aa3ad'>Research use only. Refined volumes (auto-proposed valve planes).</small>")
        self.function_label.setText("<br>".join(lines))
        # table
        self.table.setRowCount(len(self.phases))
        marks = {}
        for k, f in self.functions.items():
            for tag, idx in (("ED", f.ed_index), ("ES", f.es_index)):
                if idx is not None:
                    marks.setdefault(idx, []).append(f"{k} {tag}")
        for r, p in enumerate(self.phases):
            label = p.label.replace(" R-R", "")
            tags = marks.get(r, [])
            full = ", ".join(tags)
            kinds = {t.split()[1] for t in tags}
            # compact: "ED" / "ES" when both ventricles share the phase, else e.g. "LV ED" (+ when more; tooltip has all)
            if p.status != "done":
                mark = p.status
            elif len(tags) == 2 and len(kinds) == 1:
                mark = kinds.pop()
            else:
                mark = tags[0] + ("+" if len(tags) > 1 else "") if tags else ""
            if p.label in self.edited_phases:
                mark = ("✎ " + mark).strip()
            vals = [label, mark] + [("" if p.volumes.get(k) is None else f"{p.volumes[k]:.0f}") for k in fourd.VOLUME_KEYS]
            vals.append("" if p.lv_mass_g is None else f"{p.lv_mass_g:.0f}")
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 1 and v:
                    item.setToolTip(full or v)
                if c >= 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if 2 <= c < 2 + len(fourd.VOLUME_KEYS):
                    if p.volumes.get(fourd.VOLUME_KEYS[c - 2]) is not None:
                        item.setToolTip(f"{p.volumes[fourd.VOLUME_KEYS[c - 2]]:.1f} mL")
                if p.status == "failed":
                    item.setToolTip(p.message)
                    item.setForeground(QColor(220, 90, 90))
                elif p.status in ("pending", "skipped"):
                    item.setForeground(QColor(130, 130, 130))
                self.table.setItem(r, c, item)
        self.curve.set_data(self.phases, self.functions, self.current_index)
        n_done = len(self._cine_items())
        self.play_button.setEnabled(n_done >= 2 and not self.is_running() and not self._cine_loading)
        if not self._cine_shown and not self._cine_loading:
            self.cine_label.setText(f"Press Play to see the segmentation through the cycle ({n_done} phases)."
                                    if n_done >= 2 else "")

    def view_phase(self, i: int) -> None:
        if i is None or i < 0 or i >= len(self.phases):
            return
        pr = self.phases[i]
        if pr.status != "done":
            return
        self.stop_cine()
        self._cine_shown = False
        self.current_index = i
        self.curve.set_data(self.phases, self.functions, i)
        self.host.load_phase_result(self.infos[i], Path(pr.run_dir))

    # ------------------------------------------------------------------ cine
    def _cine_items(self) -> list[tuple[int, str, object, Path]]:
        return [
            (i, p.label, self.infos[i], Path(p.run_dir))
            for i, p in enumerate(self.phases)
            if p.status == "done" and p.run_dir and i < len(self.infos)
        ]

    def _curve_clicked(self, i: int) -> None:
        if self._cine_shown and self.cine is not None:
            pos = next((n for n, f in enumerate(self.cine.frames) if f.index == i), None)
            if pos is not None:
                self.show_cine_frame(pos)
                return
        self.view_phase(i)

    def toggle_play(self) -> None:
        if self.cine_timer.isActive():
            self.stop_cine()
            return
        self.ensure_cine(self._start_playing)

    def ensure_cine(self, then) -> None:
        """Prepare the cine if needed (reading every segmented phase), then call ``then()``."""
        items = self._cine_items()
        key = (self.series_combo.currentData(), tuple(str(it[3]) for it in items))
        if self.cine is not None and key == self._cine_key:
            then()
            return
        if self.host.worker is not None and self.host.worker.is_running():
            QMessageBox.warning(self, "4D", "Wait for the running segmentation to finish first.")
            return
        self._cine_loading = True
        self.play_button.setEnabled(False)
        self.play_button.setText("Loading…")
        self.cine_label.setText(f"Preparing the cine: reading {len(items)} phases and their segmentations…")
        surfaces = None
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            from cardiac_cta.ui.view3d import label_surfaces

            codes = sorted(BY_CODE)

            def surfaces(lab, grid):
                return label_surfaces(lab, grid.origin, grid.spacing, codes, smooth_iterations=10)

        def job(progress, cancelled):
            return cine_mod.build_cine(
                items, lambda info: load_series(info).image, surfaces=surfaces, progress=progress, cancelled=cancelled
            )

        def done(c: cine_mod.Cine):
            self._cine_loading = False
            self.play_button.setText("▶ Play")
            self.cine, self._cine_key = c, key
            log.info("Cine ready: %d frames, %.0f MB", len(c.frames), c.nbytes() / 1e6)
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(0, len(c.frames) - 1)
            self.frame_slider.blockSignals(False)
            self.frame_slider.setEnabled(True)
            self._cine_pos = 0
            self._refresh()
            then()

        def failed(msg: str):
            self._cine_loading = False
            self.play_button.setText("▶ Play")
            self.cine_label.setText(f"Cine could not be prepared: {msg[:120]}")
            self._refresh()

        self.host._run_task(Task(job), done, on_fail=failed, on_progress=self.host._progress)

    def _start_playing(self) -> None:
        self.show_cine_frame(self._cine_pos)
        self._play_t0, self._play_pos0 = time.monotonic(), self._cine_pos
        # Ticks follow the wall clock: if drawing is slower than the chosen speed, frames are skipped instead of
        # the cine slowing down; ticks never queue up.
        self.cine_timer.start(max(15, int(1000 / self.fps_spin.value()) // 2))
        self.play_button.setText("❚❚ Pause")

    def _fps_changed(self, _v: int) -> None:
        if self.cine_timer.isActive():
            self._start_playing()

    def stop_cine(self) -> None:
        self.cine_timer.stop()
        self.play_button.setText("▶ Play")

    def detach_cine(self) -> None:
        """The viewer shows something else now (another series or a full phase)."""
        self.stop_cine()
        self._cine_shown = False

    def _cine_tick(self) -> None:
        if self.cine is None or not self.cine.frames:
            self.stop_cine()
            return
        n = len(self.cine.frames)
        pos = (self._play_pos0 + int((time.monotonic() - self._play_t0) * self.fps_spin.value())) % n
        if pos != self._cine_pos:
            self.show_cine_frame(pos)

    def _slider_moved(self, pos: int) -> None:
        if self.cine is not None:
            self.show_cine_frame(pos)

    def show_cine_frame(self, pos: int) -> None:
        if self.cine is None or not self.cine.frames:
            return
        pos = max(0, min(pos, len(self.cine.frames) - 1))
        f = self.cine.frames[pos]
        state = self.host.state
        new_grid = state.grid is not self.cine.grid
        state.show_frame(f.ct, f.labels, self.cine.grid)
        if new_grid:
            # Open the cine on the heart: crosshair at the LV centre (else the centre of all chambers).
            centre = cine_mod.heart_centre(f.labels, BY_KEY["LV"].code)
            if centre is not None:
                state.set_cursor_lps(self.cine.grid.index_to_lps(centre))
        self._cine_shown = True
        self._cine_pos = pos
        if f.surfaces:
            view3d = self.host.view3d
            if new_grid:  # the CT volume rendering is rebuilt first (deferred); add the surfaces after it
                QTimer.singleShot(0, lambda s=f.surfaces: view3d.render_surfaces(s))
            else:
                view3d.render_surfaces(f.surfaces)
        self.current_index = f.index
        self.curve.current = f.index
        self.curve.update()
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(pos)
        self.frame_slider.blockSignals(False)
        self.table.selectRow(f.index)
        lv = self.phases[f.index].volumes.get("LV") if f.index < len(self.phases) else None
        extra = f" · LV {lv:.0f} mL" if lv else ""
        self.cine_label.setText(f"{f.label}{extra}  ({pos + 1}/{len(self.cine.frames)}, cropped to the heart)")

    def export(self) -> None:
        if not any(p.status == "done" for p in self.phases):
            return
        folder = QFileDialog.getExistingDirectory(self, "Export 4D results to folder")
        if not folder:
            return
        meta = {"series": self.series_combo.currentText(), "model": HEARTCHAMBERS_HIGHRES.id}
        written = fourd.save_fourd(Path(folder), self.phases, self.functions, meta)
        self.status.setText(f"Exported {len(written)} files to {folder}.")
