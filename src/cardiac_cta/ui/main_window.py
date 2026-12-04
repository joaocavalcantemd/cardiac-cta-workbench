"""Main window: study/series panel, three synchronised MPR views, segmentation, landmarks and results."""

from __future__ import annotations

import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QBrush, QColor, QDesktopServices, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QScrollArea,
    QSizePolicy,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cardiac_cta.dicom.loader import CTVolume, load_series
from cardiac_cta.dicom.scanner import STATUS_LOCALIZER, STATUS_SUPPORTED, SeriesInfo, default_series, scan_path
from cardiac_cta.labels import BY_KEY, STRUCTURES
from cardiac_cta.landmarks.model import (
    KINDS,
    KINDS_BY_ID,
    STATUS_MANUAL,
    STATUS_VALIDATED,
    Landmark,
    load_landmarks,
    save_landmarks,
)
from cardiac_cta.logging_config import get_logger
from cardiac_cta.paths import log_dir, runs_dir
from cardiac_cta.quant.export import MASS_NOTE, VOLUME_NOTE, export_results
from cardiac_cta.quant.volumes import compute_measurements, lv_mass_g, quality_flags
from cardiac_cta.segmentation import totalseg
from cardiac_cta.segmentation.models import MODELS, MODELS_BY_ID, ModelSpec
from cardiac_cta.segmentation.result import load_model_output, write_run_manifest
from cardiac_cta import session_store
from cardiac_cta.session import OVERLAY_AI, OVERLAY_AI_AUX, OVERLAY_AUX, OVERLAY_REFINED, Session
from cardiac_cta.ui.dialogs import HELP_HTML, LicenseDialog, TextDialog, about_html
from cardiac_cta.ui.slice_view import SliceView
from cardiac_cta.ui.tasks import Task, WorkerProcess, start_task
from cardiac_cta.ui.viewer_state import WL_PRESETS, ViewerState
from cardiac_cta.version import APPLICATION_NAME, CREATED_BY, RESEARCH_DISCLAIMER, __version__

log = get_logger("ui.main")

STATE_COLORS = {
    totalseg.ModelState.UNAVAILABLE: "#d98c00",
    totalseg.ModelState.LICENSE_UNAVAILABLE: "#d98c00",
    totalseg.ModelState.DOWNLOADING: "#3a8fd9",
    totalseg.ModelState.READY: "#2e9d55",
    totalseg.ModelState.RUNNING: "#3a8fd9",
    totalseg.ModelState.COMPLETED: "#2e9d55",
    totalseg.ModelState.FAILED: "#d23c3c",
    totalseg.ModelState.LOADED: "#2e9d55",
}


def _swatch(color: tuple[int, int, int]) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor(*color))
    return QIcon(pix)


class SegmentationProgress(QWidget):
    """Status-bar progress for AI segmentation: overall percentage, model n of m, stage and elapsed time.

    The worker prints tqdm bars: the first is the coarse model that finds the heart (crop), the next ones the
    full-resolution model. Each bar fills a share of the overall range; a new bar starts when the step counter
    resets. Elapsed time is measured here; the remaining time is an estimate from the current bar's rate.
    """

    PREP_END = 5
    PRED_END = 94

    def __init__(self) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel("")
        # Long stage text must never widen the window: let the label shrink (text is clipped, full text in tooltip).
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.label.setMinimumWidth(80)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setMinimumWidth(120)
        self.bar.setMaximumWidth(220)
        self.bar.setTextVisible(True)
        self.bar.setFormat("%p%")
        lay.addWidget(self.label)
        lay.addWidget(self.bar, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.t0 = 0.0
        self.model = ""
        self.n = self.m = 1
        self.bar_idx = 0
        self.last_done = -1
        self.bar_start = 0.0
        self.bar_lo, self.bar_hi = self.PREP_END, self.PRED_END
        self.stage_text = ""
        self.model_device = ""
        self.remaining_s: float | None = None
        self.setVisible(False)

    def start(self, model: str, n: int, m: int) -> None:
        self.model, self.n, self.m = model, n, m
        self.model_device = ""
        self.t0 = time.time()
        self.bar_idx = 0
        self.last_done = -1
        self.remaining_s = None
        self.bar_lo, self.bar_hi = self.PREP_END, self.PREP_END
        self.stage("preparing", 1)
        self.setVisible(True)
        self.timer.start(1000)

    def stage(self, text: str, value: int | None = None) -> None:
        self.stage_text = text
        if value is not None:
            self.bar.setValue(max(self.bar.value(), value))
        self._tick()

    def on_steps(self, done: int, total: int) -> None:
        if done < self.last_done or self.last_done < 0:
            # A new progress bar: first = heart localisation (crop), later = full-resolution prediction.
            self.bar_idx += 1
            self.bar_lo = max(self.bar.value(), self.PREP_END)
            self.bar_hi = 25 if self.bar_idx == 1 else self.bar_lo + (self.PRED_END - self.bar_lo) * (0.85 if self.bar_idx == 2 else 0.5)
            self.bar_start = time.time()
            self.stage_text = "locating the heart" if self.bar_idx == 1 else "segmenting (full resolution)"
        self.last_done = done
        frac = done / max(total, 1)
        self.bar.setValue(int(self.bar_lo + (self.bar_hi - self.bar_lo) * frac))
        rate = (time.time() - self.bar_start) / max(done, 1)
        self.remaining_s = rate * (total - done) if done else None
        if done >= total:
            self.stage_text = "post-processing" if self.bar_idx >= 2 else "preparing full-resolution model"
            self.remaining_s = None
            if self.bar_idx >= 2:
                self.bar.setValue(max(self.bar.value(), 90))
        self._tick()

    def note(self, text: str) -> None:
        self.label.setText(text)

    def finish(self, ok: bool, text: str = "", last: bool = True) -> None:
        el = int(time.time() - self.t0)
        if ok:
            self.bar.setValue(100)
            self.label.setText(f"Segmentation {self.n}/{self.m} done in {el // 60}:{el % 60:02d} · {self.model} · {text}")
        else:
            self.label.setText(f"Segmentation failed after {el // 60}:{el % 60:02d}: {text[:80]}")
        if last or not ok:
            self.timer.stop()

    def _tick(self) -> None:
        el = int(time.time() - self.t0)
        eta = ""
        if self.remaining_s is not None and self.remaining_s > 0:
            r = int(self.remaining_s)
            eta = f" · this step ~{r // 60}:{r % 60:02d} left"
        self.label.setToolTip(self.label.text())
        dev = f" [{self.model_device}]" if self.model_device else ""
        self.label.setText(f"AI segmentation {self.n}/{self.m} · {self.model}{dev} · {self.stage_text} · {el // 60}:{el % 60:02d} elapsed{eta}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APPLICATION_NAME} {__version__}  —  research use only  ·  {CREATED_BY}")
        self.settings = QSettings("CardiacCTAWorkbench", "Workbench")
        self.session = Session()
        self.state = ViewerState()
        self.series: list[SeriesInfo] = []
        self._tasks: set[Task] = set()
        self.worker: WorkerProcess | None = None
        self.worker_kind = ""
        self.run_started = 0.0
        self.run_dir: Path | None = None
        self.model_state: totalseg.ModelState | None = None
        self.versions: dict = {}
        self.source_path: Path | None = None  # folder or ZIP of the scanned study
        self.current_info: SeriesInfo | None = None  # series shown in the viewer
        self.current_fourd_run: Path | None = None  # set when the viewer shows one phase of a 4D run
        self._after_scan = None

        self.views = {p: SliceView(p, self.state) for p in ("axial", "coronal", "sagittal")}
        for v in self.views.values():
            v.landmarkEdited.connect(self._landmarks_edited)
        self._build_central()
        self._build_study_dock()
        self._build_right_dock()
        self._build_results_dock()
        self._build_fourd_dock()
        self._build_menus()
        self.status_label = QLabel("Ready. Import a DICOM folder or ZIP to begin.")
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_progress = QProgressBar()
        self.status_progress.setMaximumWidth(240)
        self.status_progress.setVisible(False)
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.status_progress)
        self.seg_progress = SegmentationProgress()
        self.statusBar().addPermanentWidget(self.seg_progress, 2)
        self.statusBar().addPermanentWidget(self.cursor_label)
        disclaimer = QLabel("<span style='color:#d98c00'>Research use only</span>")
        disclaimer.setToolTip(RESEARCH_DISCLAIMER)
        self.statusBar().addPermanentWidget(disclaimer)
        self.state.cursorChanged.connect(self._cursor_changed)
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.timeout.connect(self._tick)
        self._refresh_model_status()
        for combo in self.seg_dock.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(16)
            combo.setMinimumWidth(120)
            combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.resizeDocks([self.study_dock, self.seg_dock], [270, 340], Qt.Horizontal)
        self._restore_or_fit_geometry()
        self.auto_chain: list[str] = []  # model ids still to run automatically for the loaded series
        self.run_spec: ModelSpec | None = None

    # ------------------------------------------------------------------ layout
    def _restore_or_fit_geometry(self) -> None:
        """Restore the last window geometry only if it fits on a current screen; otherwise fill the screen."""
        from PySide6.QtGui import QGuiApplication

        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        geometry = self.settings.value("geometry_v2")
        if geometry is not None and self.restoreGeometry(geometry):
            fits = any(sc.availableGeometry().adjusted(-16, -16, 16, 16).contains(self.frameGeometry())
                       for sc in QGuiApplication.screens())
            if fits:
                return
        if avail is not None:
            self.resize(int(avail.width() * 0.96), int(avail.height() * 0.94))
            self.move(avail.x() + (avail.width() - self.width()) // 2, avail.y() + (avail.height() - self.height()) // 2)
        self._start_maximized = True

    def show_initial(self) -> None:
        """Show the window maximized on first start (or when the saved size no longer fits), on the Studies page."""
        self.show_page("studies")
        if getattr(self, "_start_maximized", False):
            self.showMaximized()
        else:
            self.show()

    def _build_central(self) -> None:
        from cardiac_cta.ui.view3d import View3D

        self.view3d = View3D(self.state)
        self.view_grid_host = QWidget()
        self.view_grid = QGridLayout(self.view_grid_host)
        self.view_grid.setContentsMargins(0, 0, 0, 0)
        self.view_grid.setSpacing(3)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.layout_combo = QComboBox()
        self.layout_combo.addItems(["2 × 2 with 3D", "1 × 3 MPR"])
        self.layout_combo.setToolTip("View layout")
        self.layout_combo.currentTextChanged.connect(self._apply_layout)
        bar.addWidget(self.layout_combo)
        self.wl_combo = QComboBox()
        self.wl_combo.addItems(list(WL_PRESETS))
        self.wl_combo.setToolTip("Window / level preset (right-drag in a view to adjust)")
        self.wl_combo.currentTextChanged.connect(lambda t: self.state.set_window(*WL_PRESETS[t]))
        bar.addWidget(self.wl_combo)
        reset = QPushButton("Fit")
        reset.setToolTip("Reset zoom and pan in all views (key R)")
        reset.clicked.connect(lambda: [v.reset_view() for v in self.views.values()])
        bar.addWidget(reset)
        orient = QPushButton("Reset rot.")
        orient.setToolTip("Return to standard axial / coronal / sagittal planes (key O)")
        orient.clicked.connect(lambda: self.state.reset_orientation())
        bar.addWidget(orient)
        save = QPushButton("Save")
        save.setToolTip("Save session: masks, valve planes, volumes and 4D choices to reopen and edit later (Ctrl+Shift+S)")
        save.clicked.connect(lambda: self.save_session(edited=True))
        bar.addWidget(save)
        video = QPushButton("Video…")
        video.setToolTip("Save the 4D cine as MP4 or AVI: one view (axial, sagittal, coronal, 3D) or all four together")
        video.clicked.connect(self.save_video)
        bar.addWidget(video)
        for combo, width in ((self.layout_combo, 105), (self.wl_combo, 150)):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setFixedWidth(width)
        bar.addStretch(1)
        # Big X at the top right: save and close the study, back to the study list
        close = QPushButton("✕")
        close.setToolTip("Close the study (it is saved first) and return to the study list (Ctrl+W)")
        close.setFixedSize(40, 30)
        close.setStyleSheet(
            "QPushButton{font-size:20px; font-weight:bold; color:#e8e8e8; background:#5a2a2a; border:1px solid #7a3a3a;"
            " border-radius:4px; padding:0}"
            "QPushButton:hover{background:#c0392b; color:white}"
        )
        close.clicked.connect(self.close_study)
        self.close_button = close
        bar.addWidget(close)
        layout.addLayout(bar)
        self.view_grid_host.setToolTip("")
        layout.addWidget(self.view_grid_host, 1)
        self._apply_layout("2 × 2 with 3D")
        from cardiac_cta.ui.library_page import StudiesPage

        self.studies = StudiesPage(self)
        self.studies.openStudy.connect(self.open_study)
        self.pages = QStackedWidget()
        studies_scroll = QScrollArea()  # the directory needs ~850 px; never let it widen the viewer's minimum size
        studies_scroll.setWidgetResizable(True)
        studies_scroll.setFrameShape(QScrollArea.NoFrame)
        studies_scroll.setWidget(self.studies)
        self.studies_scroll = studies_scroll
        self.pages.addWidget(studies_scroll)
        self.pages.addWidget(container)
        self.viewer_page = container
        self.pages.setCurrentWidget(container)  # matches self._page below; show_initial() opens on Studies
        self.setCentralWidget(self.pages)
        bar = QToolBar("Pages")
        bar.setObjectName("pages_bar")
        bar.setMovable(False)
        self.page_actions = {}
        for key, text, tip in (("studies", "Studies", "Study directory: import, catalogue, batch analysis, saved sessions"),
                               ("viewer", "Viewer", "MPR / 3D viewer with segmentation, landmarks and 4D")):
            act = QAction(text, self)
            act.setCheckable(True)
            act.setToolTip(tip)
            act.triggered.connect(lambda _c=False, k=key: self.show_page(k))
            bar.addAction(act)
            self.page_actions[key] = act
        self.addToolBar(Qt.TopToolBarArea, bar)
        self._page = "viewer"
        self._dock_visible: dict = {}
        self.cursor_label = QLabel("")
        self.cursor_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

    def _apply_layout(self, name: str) -> None:
        for w in (*self.views.values(), self.view3d):
            self.view_grid.removeWidget(w)
            w.hide()
        for i in range(3):
            self.view_grid.setRowStretch(i, 0)
            self.view_grid.setColumnStretch(i, 0)
        if name.startswith("1"):
            for col, p in enumerate(("axial", "sagittal", "coronal")):
                self.view_grid.addWidget(self.views[p], 0, col)
                self.view_grid.setColumnStretch(col, 1)
            self.view_grid.setRowStretch(0, 1)
            shown = list(self.views.values())
        else:
            # Equal quadrants: axial | sagittal / coronal | 3D
            self.view_grid.addWidget(self.views["axial"], 0, 0)
            self.view_grid.addWidget(self.views["sagittal"], 0, 1)
            self.view_grid.addWidget(self.views["coronal"], 1, 0)
            self.view_grid.addWidget(self.view3d, 1, 1)
            for i in range(2):
                self.view_grid.setRowStretch(i, 1)
                self.view_grid.setColumnStretch(i, 1)
            shown = [*self.views.values(), self.view3d]
        for w in shown:
            w.show()

    def _build_study_dock(self) -> None:
        dock = QDockWidget("A · Study and series", self)
        dock.setObjectName("study_dock")
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        b1 = QPushButton("Import folder…")
        b1.clicked.connect(self.import_folder)
        b2 = QPushButton("Import ZIP…")
        b2.clicked.connect(self.import_zip)
        row.addWidget(b1)
        row.addWidget(b2)
        lay.addLayout(row)
        self.show_phi = QCheckBox("Show patient identifiers")
        self.show_phi.setToolTip("Identifiers are hidden by default and are never written to logs or exports.")
        self.show_phi.toggled.connect(self._update_study_info)
        lay.addWidget(self.show_phi)
        self.study_info = QLabel("No study imported.")
        self.study_info.setWordWrap(True)
        self.study_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.study_info)
        self.series_table = QTableWidget(0, 5)
        self.series_table.setHorizontalHeaderLabels(["#", "Description", "Slices", "Thk", "Status"])
        self.series_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.series_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.series_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.series_table.verticalHeader().setVisible(False)
        hh = self.series_table.horizontalHeader()
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for c in (0, 2, 3, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.series_table.itemSelectionChanged.connect(self._series_selected)
        self.series_table.doubleClicked.connect(lambda _i: self.load_selected_series())
        lay.addWidget(self.series_table, 2)
        self.series_details = QPlainTextEdit()
        self.series_details.setReadOnly(True)
        self.series_details.setMaximumHeight(190)
        lay.addWidget(self.series_details, 1)
        self.load_button = QPushButton("Load selected series")
        self.load_button.setEnabled(False)
        self.load_button.clicked.connect(self.load_selected_series)
        lay.addWidget(self.load_button)
        # A phase of a multiphase series: open the whole series in the 4D tab (segment all phases, then play).
        self.open4d_button = QPushButton("Open as 4D (all phases)")
        self.open4d_button.setStyleSheet("font-weight:bold")
        self.open4d_button.setToolTip("Segment every phase of this multiphase series (or reuse saved results) and play the cycle")
        self.open4d_button.hide()
        self.open4d_button.clicked.connect(self.open_selected_as_4d)
        lay.addWidget(self.open4d_button)
        dock.setWidget(w)
        dock.setMinimumWidth(220)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.study_dock = dock

    def _build_right_dock(self) -> None:
        dock = QDockWidget("C · Segmentation", self)
        dock.setObjectName("seg_dock")
        tabs = QTabWidget()
        for page, title in ((self._build_segmentation_tab(), "Segmentation"), (self._build_landmark_tab(), "Landmarks / refinement")):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            tabs.addTab(scroll, title)
        dock.setWidget(tabs)
        dock.setMinimumWidth(270)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.seg_dock = dock
        self.right_tabs = tabs

    def _build_segmentation_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g1 = QGroupBox("1 · Model")
        f1 = QVBoxLayout(g1)
        self.model_combo = QComboBox()
        for m in MODELS:
            self.model_combo.addItem(m.name, m.id)
        self.model_combo.currentIndexChanged.connect(self._refresh_model_status)
        f1.addWidget(self.model_combo)
        self.model_desc = QLabel()
        self.model_desc.setWordWrap(True)
        self.model_desc.setStyleSheet("color:#9aa3ad")
        f1.addWidget(self.model_desc)
        self.model_status = QLabel()
        self.model_status.setWordWrap(True)
        f1.addWidget(self.model_status)
        row = QHBoxLayout()
        self.license_button = QPushButton("Licence…")
        self.license_button.clicked.connect(self.configure_license)
        self.install_button = QPushButton("Install model weights…")
        self.install_button.clicked.connect(self.install_weights)
        row.addWidget(self.license_button)
        row.addWidget(self.install_button)
        f1.addLayout(row)
        lay.addWidget(g1)

        g2 = QGroupBox("2 · Inference device")
        f2 = QFormLayout(g2)
        self.device_combo = QComboBox()
        self.device_combo.addItem("GPU (CPU only if the GPU can't run it)", "auto")
        self.device_combo.addItem("CPU only", "cpu")
        self.device_combo.setCurrentIndex(max(0, self.device_combo.findData(self.settings.value("device", "auto"))))
        self.device_combo.currentIndexChanged.connect(lambda _i: self.settings.setValue("device", self.device_combo.currentData()))
        f2.addRow("Device:", self.device_combo)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, max(1, os.cpu_count() or 1))
        self.threads_spin.setValue(max(1, (os.cpu_count() or 2) - 1))
        f2.addRow("CPU threads:", self.threads_spin)
        cpu_note = QLabel(
            "<small>Inference runs in a separate process. CPU: several minutes per phase; NVIDIA GPU (CUDA build): "
            "well under a minute. Out of GPU memory falls back to the CPU automatically.</small>"
        )
        cpu_note.setWordWrap(True)
        f2.addRow(cpu_note)
        lay.addWidget(g2)

        g3 = QGroupBox("3 · Run")
        f3 = QVBoxLayout(g3)
        row = QHBoxLayout()
        self.run_button = QPushButton("Run segmentation")
        self.run_button.setStyleSheet("font-weight:bold")
        self.run_button.clicked.connect(self.run_segmentation)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_worker)
        row.addWidget(self.run_button)
        row.addWidget(self.cancel_button)
        f3.addLayout(row)
        self.auto_run_check = QCheckBox("Run automatically after loading")
        self.auto_run_check.setToolTip(
            "Runs the chamber model, then the vessel/appendage model if installed, then proposes the valve and ostial planes."
        )
        self.auto_run_check.setChecked(self.settings.value("auto_run", True, type=bool))
        self.auto_run_check.toggled.connect(lambda on: self.settings.setValue("auto_run", on))
        f3.addWidget(self.auto_run_check)
        self.stage_label = QLabel("Idle")
        self.stage_label.setWordWrap(True)
        f3.addWidget(self.stage_label)
        self.run_progress = QProgressBar()
        self.run_progress.setRange(0, 100)
        self.run_progress.setValue(0)
        f3.addWidget(self.run_progress)
        self.run_log = QPlainTextEdit()
        self.run_log.setReadOnly(True)
        self.run_log.setMaximumBlockCount(4000)
        self.run_log.setPlaceholderText("Processing log")
        self.run_log.setMinimumHeight(90)
        self.run_log.setMaximumHeight(170)
        f3.addWidget(self.run_log, 1)
        lay.addWidget(g3, 1)

        g4 = QGroupBox("4 · Overlay review")
        f4 = QVBoxLayout(g4)
        self.overlay_combo = QComboBox()
        self.overlay_combo.addItems([OVERLAY_AI, OVERLAY_REFINED, OVERLAY_AUX, OVERLAY_AI_AUX])
        self.overlay_combo.currentTextChanged.connect(self._update_overlay)
        f4.addWidget(self.overlay_combo)
        grid = QGridLayout()
        self.structure_checks: dict[str, QCheckBox] = {}
        for idx, s in enumerate(STRUCTURES):
            cb = QCheckBox(s.key)
            cb.setToolTip(s.name)
            cb.setIcon(_swatch(s.color))
            cb.setChecked(True)
            cb.toggled.connect(lambda on, code=s.code: self.state.set_code_visible(code, on))
            grid.addWidget(cb, idx // 3, idx % 3)
            self.structure_checks[s.key] = cb
        f4.addLayout(grid)
        row = QHBoxLayout()
        row.addWidget(QLabel("Opacity"))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(int(self.state.opacity * 100))
        self.opacity_slider.valueChanged.connect(lambda v: self.state.set_opacity(v / 100))
        row.addWidget(self.opacity_slider)
        self.outline_check = QCheckBox("Outline")
        self.outline_check.toggled.connect(self.state.set_outline)
        row.addWidget(self.outline_check)
        f4.addLayout(row)
        lay.addWidget(g4)

        g5 = QGroupBox("5 · Export")
        f5 = QVBoxLayout(g5)
        self.include_ct_check = QCheckBox("Include CT volume (NIfTI)")
        self.include_ct_check.setToolTip("Adds the CT as NIfTI (no DICOM header) to the export")
        f5.addWidget(self.include_ct_check)
        self.export_button = QPushButton("Export results…")
        self.export_button.clicked.connect(self.export)
        f5.addWidget(self.export_button)
        lay.addWidget(g5)
        return w

    def _build_landmark_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        info = QLabel(
            "Annular and ostial planes limit the chamber masks. Proposals come from the AI mask interfaces and "
            "<b>must be reviewed</b>. Refinement writes a separate mask; raw AI masks are never changed."
        )
        info.setWordWrap(True)
        lay.addWidget(info)
        b = QPushButton("Propose from AI masks")
        b.clicked.connect(self.propose_landmarks)
        lay.addWidget(b)
        row = QHBoxLayout()
        self.new_kind = QComboBox()
        for k in KINDS:
            self.new_kind.addItem(k.name, k.kind)
        row.addWidget(self.new_kind)
        b = QPushButton("New")
        b.clicked.connect(self.new_landmark)
        row.addWidget(b)
        lay.addLayout(row)
        self.landmark_tree = QTreeWidget()
        self.landmark_tree.setHeaderLabels(["Landmark", "Status", "Pts", "Conf.", "Use"])
        self.landmark_tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.landmark_tree.itemSelectionChanged.connect(self._landmark_selected)
        self.landmark_tree.itemChanged.connect(self._landmark_item_changed)
        lay.addWidget(self.landmark_tree, 1)
        self.edit_check = QCheckBox("Edit points in views")
        self.edit_check.setToolTip("Drag points in the MPR views; Shift+click adds a point to the selected landmark")
        self.edit_check.toggled.connect(self._toggle_edit)
        lay.addWidget(self.edit_check)
        grid = QGridLayout()
        buttons = [
            ("Add point at crosshair", self.add_point_at_cursor),
            ("Delete last point", self.delete_last_point),
            ("Jump to", self.jump_to_landmark),
            ("Mark validated", self.validate_landmark),
            ("Delete landmark", self.delete_landmark),
            ("Clear all", self.clear_landmarks),
            ("Save landmarks…", self.save_landmarks),
            ("Load landmarks…", self.load_landmarks),
        ]
        for idx, (text, fn) in enumerate(buttons):
            btn = QPushButton(text)
            btn.clicked.connect(fn)
            grid.addWidget(btn, idx // 2, idx % 2)
        lay.addLayout(grid)
        self.subtract_aux_check = QCheckBox("Also remove LAA, PV, SVC, IVC")
        self.subtract_aux_check.setToolTip("Subtract the vessel / appendage labels of the auxiliary model from LA and RA")
        lay.addWidget(self.subtract_aux_check)
        apply = QPushButton("Apply refinement → refined mask")
        apply.setStyleSheet("font-weight:bold")
        apply.clicked.connect(self.apply_refinement)
        lay.addWidget(apply)
        self.refine_log = QPlainTextEdit()
        self.refine_log.setReadOnly(True)
        self.refine_log.setMaximumHeight(160)
        lay.addWidget(self.refine_log)
        return w

    def _build_results_dock(self) -> None:
        dock = QDockWidget("D · Results", self)
        dock.setObjectName("results_dock")
        w = QWidget()
        lay = QVBoxLayout(w)
        left = QVBoxLayout()
        self.results_table = QTableWidget(0, 5)
        self.results_table.setHorizontalHeaderLabels(["Structure", "AI raw", "Refined", "Unit", "Voxels (AI)"])
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        left.addWidget(self.results_table, 1)
        note = QLabel(
            f"<small>{VOLUME_NOTE}<br>{MASS_NOTE}<br><b>EF, EDV, ESV and stroke volume require multiphase analysis and "
            "are not reported.</b></small>"
        )
        note.setWordWrap(True)
        left.addWidget(note)
        lay.addLayout(left, 3)
        right = QVBoxLayout()
        right.addWidget(QLabel("<b>Quality control</b>"))
        self.qc_list = QListWidget()
        right.addWidget(self.qc_list, 1)
        lay.addLayout(right, 2)
        dock.setWidget(w)
        # Tabbed with the segmentation panel on the right, so the four views keep the full height.
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.tabifyDockWidget(self.seg_dock, dock)
        self.results_dock = dock

    def _build_fourd_dock(self) -> None:
        from cardiac_cta.ui.fourd_panel import FourDPanel

        dock = QDockWidget("4D · Cardiac cycle", self)
        dock.setObjectName("fourd_dock")
        self.fourd = FourDPanel(self)
        self.fourd.progressChanged.connect(self.studies.update_progress)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self.fourd)
        dock.setWidget(scroll)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        # 4D is the first tab on the right and raised by default; per-structure Results are hidden (View menu).
        self.tabifyDockWidget(self.seg_dock, dock)
        self.results_dock.hide()
        dock.raise_()
        self.fourd_dock = dock

    def close_study(self) -> None:
        """Save, unload the study (views, masks, 4D panel, cine memory) and go back to the study list."""
        if not self.series and self.state.volume is None:  # nothing open (e.g. a repeated Ctrl+W)
            self.show_page("studies")
            return
        study_uid = self.series[0].study_uid if self.series else None
        if not self.unload_study():
            return
        self.show_page("studies")
        if study_uid:
            self.studies.select_study(study_uid)
        self._status("Study closed.", busy=False)

    def unload_study(self) -> bool:
        """Save and unload whatever study is open (one study at a time in the viewer). False if the user declines."""
        if not self.series and self.state.volume is None:
            return True
        busy = (self.worker is not None and self.worker.is_running()) or self.fourd.is_running()
        if busy:
            ans = QMessageBox.question(
                self, APPLICATION_NAME,
                "A segmentation is running for the open study. Stop it and close that study?\n\n"
                "Phases already finished are kept; to segment several studies one after another use Batch.",
            )
            if ans != QMessageBox.Yes:
                return False
            if self.fourd.is_running():
                self.fourd.stop()
            if self.worker is not None and self.worker.is_running():
                self.cancel_worker()
        # keep the work: single-phase session or the 4D session (both are also saved after each change)
        if self.session.ai is not None and self.current_fourd_run is None and self.current_info is not None:
            try:
                session_store.save_single(self.session, self.current_info, self.source_path or "",
                                          overlay=self.overlay_combo.currentText())
            except Exception as exc:  # noqa: BLE001
                log.warning("Session not saved on close: %s", exc)
        self.fourd.save_session()
        self.fourd.detach_cine()
        self.fourd.cine, self.fourd._cine_key = None, None
        self.fourd.set_series([])
        self.auto_chain = []
        self.session = Session()
        self.series = []
        self.current_info = self.current_fourd_run = None
        self.source_path = None
        self.series_table.setRowCount(0)
        self.series_details.clear()
        self.study_info.setText("No study imported.")
        self.open4d_button.hide()
        self.load_button.setEnabled(False)
        self.state.clear()
        self._sync_landmarks()
        self._update_results()
        self.seg_progress.note("")
        import gc

        gc.collect()
        return True

    def save_video(self) -> None:
        from cardiac_cta.ui.video_export import save_video_dialog

        save_video_dialog(self)

    # ------------------------------------------------------------------ pages
    def _docks(self) -> list:
        return [self.study_dock, self.seg_dock, self.results_dock, self.fourd_dock]

    def show_page(self, key: str) -> None:
        """Studies (directory, full width) or Viewer (views with the side panels)."""
        for k, act in self.page_actions.items():
            act.setChecked(k == key)
        if key == self._page:
            return
        if key == "studies":
            self._dock_visible = {d: not d.isHidden() for d in self._docks()}
            for d in self._docks():
                d.hide()
            self.pages.setCurrentWidget(self.studies_scroll)
            self.studies.refresh()
        else:
            self.pages.setCurrentWidget(self.viewer_page)
            for d, vis in (self._dock_visible or {d: d is not self.results_dock for d in self._docks()}).items():
                d.setVisible(vis)
            self.fourd_dock.raise_() if self.fourd.groups else None
        self._page = key

    # ------------------------------------------------------------------ studies and saved sessions
    def open_study(self, entry, action=None) -> None:
        """From the directory: scan the study, then open the 4D analysis, a series, or a saved session."""
        path = Path(entry.source_path)
        if not path.exists():
            QMessageBox.warning(self, APPLICATION_NAME, f"The study folder is not available:\n{path}\n\n"
                                "(Drive disconnected or folder moved? Import it again.)")
            return
        if not self.unload_study():  # one study at a time: the previous one is saved and closed first
            return
        if isinstance(action, session_store.SessionRecord):
            rec = action
            if rec.kind == session_store.KIND_4D:
                self._after_scan = lambda: self._open_fourd(rec.series_uid)
            else:
                self._after_scan = lambda: self._open_single_session(rec)
        elif action and action[0] == "4d":
            self._after_scan = lambda: self._open_fourd(action[1])
        elif action and action[0] == "series":
            self._after_scan = lambda: self._select_and_load(action[1])
        else:
            self._after_scan = None
        self.scan(path)

    def _open_fourd(self, series_uid: str | None) -> None:
        from cardiac_cta import fourd as fourd_mod

        uid = series_uid if series_uid in self.fourd.groups else fourd_mod.functional_group(self.fourd.groups)
        if uid is None:
            return
        self.fourd_dock.show()
        self.fourd_dock.raise_()
        self.fourd.open_series(uid, segment_missing=False)
        info = self.fourd.groups[uid][0]
        if info in self.series:
            self.series_table.selectRow(self.series.index(info))

    def _select_and_load(self, key: str) -> None:
        s = next((x for x in self.series if x.key == key), None)
        if s is not None:
            self.series_table.selectRow(self.series.index(s))
            self.load_selected_series()

    def _open_single_session(self, rec) -> None:
        s = next((x for x in self.series if x.key == rec.series_key), None) or next(
            (x for x in self.series if x.series_uid == rec.series_uid and x.phase_label == rec.phase_label), None
        )
        if s is None:
            QMessageBox.warning(self, APPLICATION_NAME, "The series of this session was not found in the study folder.")
            return
        self.series_table.selectRow(self.series.index(s))
        self._status(f"Opening saved session of {s.display_name()} …", busy=True)

        def job(progress, cancelled):
            ct = load_series(s, progress=progress, cancelled=cancelled)
            session = Session()
            session.set_ct(ct)
            data = session_store.load_single(rec, ct.image)
            session.ai, session.refined, session.auxiliary = data.get("ai"), data.get("refined"), data.get("auxiliary")
            session.landmarks = data.get("landmarks", [])
            session.log_lines += data.get("log", [])[-50:]
            session.log(f"Reopened saved session (saved {rec.modified} UTC)")
            return ct, session

        def done(result):
            self.current_info, self.current_fourd_run = s, None
            self._series_loaded(result, auto=False)
            self.overlay_combo.setCurrentText(OVERLAY_REFINED if self.session.refined is not None else OVERLAY_AI)
            self._sync_landmarks()
            self._update_overlay()
            self._update_results()
            self.view3d.render_surfaces()
            self._status("Saved session reopened: edit landmarks and apply refinement; changes are saved automatically.",
                         busy=False)

        self._run_task(Task(job), done, on_progress=self._progress)

    def save_session(self, edited: bool = True, quiet: bool = False) -> None:
        """Save the dataset shown (masks, landmarks, volumes) so it can be reopened from the Studies page."""
        if self.current_fourd_run is None and (self.session.ai is None or self.fourd._cine_shown) and any(
            p.status == "done" for p in self.fourd.phases
        ):
            self.fourd.save_session()
            self._status("4D session saved (ED / ES choices, corrected phases, results). Reopen it from the Studies page.",
                         busy=False)
            return
        if self.session.ai is None:
            if not quiet:
                QMessageBox.information(self, APPLICATION_NAME, "Nothing to save yet: run the segmentation first.")
            return
        if self.current_fourd_run is not None:
            if self.session.refined is not None and self.fourd.save_phase_correction(self.current_fourd_run, self.session):
                self._status("Phase correction saved in the 4D session; volumes and function updated.", busy=False)
            return
        info, src = self.current_info, self.source_path
        if info is None or src is None:
            return
        session, overlay = self.session, self.overlay_combo.currentText()

        def job(progress, cancelled):
            return session_store.save_single(session, info, src, overlay=overlay, edited=edited)

        def done(rec):
            self._status(f"Session saved ({rec.title()}). Reopen it from the Studies page.", busy=False)

        self._run_task(Task(job), done, on_fail=lambda m: log.warning("Session not saved: %s", m))

    def load_phase_result(self, info, run_dir: Path) -> None:
        """Show one analysed phase of a 4D run: its CT, AI masks and refined masks (no new segmentation)."""
        if self.worker is not None and self.worker.is_running():
            QMessageBox.warning(self, APPLICATION_NAME, "Wait for the running job to finish first.")
            return
        from cardiac_cta.landmarks.model import ANNULUS_KINDS
        from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES
        from cardiac_cta.segmentation.result import MASK_KIND_REFINED, labels_from_array

        self._status(f"Loading {info.display_name()} with its 4D segmentation …", busy=True)

        def job(progress, cancelled):
            ct = load_series(info, progress=progress, cancelled=cancelled)
            session = Session()
            session.set_ct(ct)
            ai = load_model_output(run_dir / "model_output.nii.gz", ct.image, HEARTCHAMBERS_HIGHRES, {"run_folder": str(run_dir)})
            session.ai = ai
            ref_path = run_dir / "segmentation_refined_labels.nii.gz"
            if ref_path.exists():
                arr = sitk.GetArrayFromImage(sitk.ReadImage(str(ref_path)))
                session.refined = labels_from_array(arr, ct.image, ai, MASK_KIND_REFINED)
            lm_file = run_dir / "landmarks.json"
            if lm_file.exists():  # corrected earlier by the user
                from cardiac_cta.landmarks.model import load_landmarks

                session.landmarks = load_landmarks(lm_file)
            else:
                session.landmarks = [lm for lm in session.propose_landmarks() if lm.kind in ANNULUS_KINDS]
            return ct, session

        def done(result):
            self.current_info, self.current_fourd_run = info, Path(run_dir)
            self._series_loaded(result, auto=False)
            self.overlay_combo.setCurrentText(OVERLAY_REFINED if self.session.refined is not None else OVERLAY_AI)
            self._update_overlay()
            self._update_results()
            self.view3d.render_surfaces()

        self._run_task(Task(job), done, on_progress=self._progress)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        for text, fn, key in (
            ("Import DICOM folder…", self.import_folder, QKeySequence.Open),
            ("Import DICOM ZIP…", self.import_zip, None),
            ("Load synthetic phantom (test data)", self.load_phantom, None),
            ("Export results…", self.export, QKeySequence.Save),
            ("Save session", lambda: self.save_session(edited=True), QKeySequence("Ctrl+Shift+S")),
            ("Close study", self.close_study, QKeySequence("Ctrl+W")),
            ("Studies page (directory, batch, sessions)", lambda: self.show_page("studies"), QKeySequence("Ctrl+H")),
        ):
            act = QAction(text, self)
            if key is not None:
                act.setShortcut(key)
            act.triggered.connect(fn)
            file_menu.addAction(act)
        file_menu.addSeparator()
        act = QAction("Open log folder", self)
        act.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir()))))
        file_menu.addAction(act)
        act = QAction("Delete temporary segmentation runs", self)
        act.triggered.connect(self.clean_runs)
        file_menu.addAction(act)
        file_menu.addSeparator()
        act = QAction("Exit", self)
        act.triggered.connect(self.close)
        file_menu.addAction(act)
        view_menu = self.menuBar().addMenu("&View")
        for dock in (self.study_dock, self.seg_dock, self.results_dock, self.fourd_dock):
            view_menu.addAction(dock.toggleViewAction())
        view_menu.addSeparator()
        act = QAction("Centre crosshair in volume", self)
        act.setShortcut(QKeySequence("C"))
        act.triggered.connect(lambda: self.state.grid and self.state.set_cursor_lps(self.state.grid.center_lps()))
        view_menu.addAction(act)
        help_menu = self.menuBar().addMenu("&Help")
        act = QAction("User guide", self)
        act.triggered.connect(lambda: TextDialog("User guide", HELP_HTML, self).exec())
        help_menu.addAction(act)
        act = QAction("About / licences", self)
        act.triggered.connect(lambda: TextDialog("About", about_html(self.versions), self).exec())
        help_menu.addAction(act)

    # ------------------------------------------------------------------ helpers
    def _status(self, text: str, busy: bool | None = None) -> None:
        self.status_label.setText(text)
        if busy is not None:
            self.status_progress.setVisible(busy)
            if busy:
                self.status_progress.setRange(0, 0)

    def _run_task(self, task: Task, on_done, on_fail=None, on_progress=None) -> None:
        self._tasks.add(task)

        def done(result):
            self._tasks.discard(task)
            on_done(result)

        def fail(msg):
            self._tasks.discard(task)
            self._status("Error: " + msg, busy=False)
            if on_fail:
                on_fail(msg)
            else:
                QMessageBox.critical(self, APPLICATION_NAME, msg)

        task.signals.finished.connect(done)
        task.signals.failed.connect(fail)
        if on_progress:
            task.signals.progress.connect(on_progress)
        start_task(task)

    def _progress(self, done: int, total: int) -> None:
        self.status_progress.setVisible(True)
        self.status_progress.setRange(0, max(total, 1))
        self.status_progress.setValue(done)

    def _cursor_changed(self) -> None:
        if self.state.grid is None:
            return
        from cardiac_cta.geometry.coords import lps_to_ras

        lps = self.state.cursor_lps
        ras = lps_to_ras(lps)
        hu = self.state.value_at_cursor()
        self.cursor_label.setText(
            f"RAS ({ras[0]:.1f}, {ras[1]:.1f}, {ras[2]:.1f}) mm   "
            f"{'' if hu is None else f'{hu:.0f} HU'}"
        )
        self.cursor_label.setToolTip(f"LPS ({lps[0]:.1f}, {lps[1]:.1f}, {lps[2]:.1f}) mm")

    # ------------------------------------------------------------------ import
    def _ready_for_new_study(self) -> bool:
        return self.unload_study()

    def import_folder(self) -> None:
        start = str(self.settings.value("last_dir", str(Path.home())))
        path = QFileDialog.getExistingDirectory(self, "Select DICOM folder", start)
        if path and self._ready_for_new_study():
            self.settings.setValue("last_dir", path)
            self.scan(Path(path))

    def import_zip(self) -> None:
        start = str(self.settings.value("last_dir", str(Path.home())))
        path, _ = QFileDialog.getOpenFileName(self, "Select ZIP archive with DICOM files", start, "ZIP archives (*.zip)")
        if path and self._ready_for_new_study():
            self.settings.setValue("last_dir", str(Path(path).parent))
            self.scan(Path(path))

    def load_phantom(self) -> None:
        import tempfile

        from cardiac_cta.synthetic import write_demo_study

        folder = write_demo_study(Path(tempfile.mkdtemp(prefix="cctawb_phantom_")))
        self.scan(folder)

    def scan(self, path: Path) -> None:
        self.source_path = Path(path)
        self.show_page("viewer")
        self._status(f"Scanning {path.name} …", busy=True)
        self.series_table.setRowCount(0)
        self.load_button.setEnabled(False)
        self._run_task(Task(scan_path, path), self._scan_done, on_progress=self._progress)

    def _scan_done(self, series: list[SeriesInfo]) -> None:
        self.series = series
        self.series_table.setRowCount(len(series))
        best = default_series(series)
        for row, s in enumerate(series):
            status = {STATUS_SUPPORTED: "CT stack", STATUS_LOCALIZER: "localizer"}.get(s.status, "not supported")
            values = [
                "" if s.series_number is None else str(s.series_number),
                s.description + (f"  [{s.phase_label}]" if s.phase_label else ""),
                str(s.n_slices),
                "" if not s.slice_thickness else f"{s.slice_thickness:g}",
                status,
            ]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                if s.status != STATUS_SUPPORTED:
                    item.setForeground(QBrush(QColor(140, 140, 140)))
                if s is best:
                    item.setBackground(QBrush(QColor(40, 90, 60)))
                self.series_table.setItem(row, col, item)
        self._update_study_info()
        self.fourd.set_series(series)
        if self.fourd.groups:
            self.fourd_dock.show()
            self.fourd_dock.raise_()
        n_ok = sum(s.is_loadable for s in series)
        self._status(f"Found {len(series)} series ({n_ok} loadable CT stacks). Suggested series highlighted.", busy=False)
        if best is not None:
            self.series_table.selectRow(series.index(best))
        if self.source_path is not None:
            try:
                self.studies.add_scan(series, self.source_path)
            except OSError as exc:
                log.warning("Study directory not updated: %s", exc)
        action, self._after_scan = self._after_scan, None
        if action is not None:
            action()

    def _update_study_info(self) -> None:
        if not self.series:
            return
        s = self.series[0]
        from cardiac_cta.dicom.loader import pseudonym_for

        if self.show_phi.isChecked():
            who = f"Patient: {s.patient_name or '-'} · ID {s.patient_id or '-'} · {s.patient_sex or '-'} · {s.patient_age or '-'}"
        else:
            who = f"Patient identifiers hidden · study pseudonym {pseudonym_for(s).split('-')[0]}-{s.study_uid[-6:] and pseudonym_for(s)[2:8]}"
        self.study_info.setText(
            f"{who}<br>Study: {s.study_description or '-'} · {s.study_date[:4] + '-…' if s.study_date and not self.show_phi.isChecked() else s.study_date or '-'}"
            f"<br>Scanner: {s.manufacturer} {s.model_name}"
        )

    def _selected_series(self) -> SeriesInfo | None:
        rows = self.series_table.selectionModel().selectedRows()
        if not rows:
            return None
        return self.series[rows[0].row()]

    def _series_selected(self) -> None:
        s = self._selected_series()
        if s is None:
            return
        lines = [s.display_name(), *s.summary_lines()]
        if s.reasons:
            lines += ["", "Cannot be loaded:", *s.reasons]
        if s.warnings:
            lines += ["", "Warnings:", *s.warnings]
        self.series_details.setPlainText("\n".join(lines))
        self.load_button.setEnabled(s.is_loadable)
        group = self.fourd.groups.get(s.series_uid) if s.phase_label else None
        if group:
            self.open4d_button.setText(f"Open as 4D ({len(group)} phases)")
            self.load_button.setText("Load this phase only")
        else:
            self.load_button.setText("Load selected series")
        self.open4d_button.setVisible(bool(group))

    def open_selected_as_4d(self) -> None:
        s = self._selected_series()
        if s is None or s.series_uid not in self.fourd.groups:
            return
        self.fourd_dock.show()
        self.fourd_dock.raise_()
        self.fourd.open_series(s.series_uid)

    def load_selected_series(self) -> None:
        s = self._selected_series()
        if s is None or not s.is_loadable:
            return
        if self.worker is not None and self.worker.is_running():
            QMessageBox.warning(self, APPLICATION_NAME, "Wait for the running job to finish or cancel it first.")
            return
        self._status(f"Loading {s.display_name()} …", busy=True)
        self.current_info, self.current_fourd_run = s, None

        def job(progress, cancelled):
            ct = load_series(s, progress=progress, cancelled=cancelled)
            session = Session()
            session.set_ct(ct)
            return ct, session

        self._run_task(Task(job), self._series_loaded, on_progress=self._progress)

    def _series_loaded(self, result, auto: bool = True) -> None:
        ct, session = result
        self.session = session
        self.fourd.detach_cine()
        self.state.set_volume(np.asarray(session.display_array()), session.grid, owner=session.display_image)
        self._sync_landmarks()
        self._update_results()
        self.run_log.clear()
        warn = "" if not ct.warnings else "  Warnings: " + " ".join(ct.warnings)
        size = ct.image.GetSize()
        sp = ct.image.GetSpacing()
        self._status(
            f"Loaded {ct.description}: {size[0]}×{size[1]}×{size[2]} voxels, {sp[0]:.3f}×{sp[1]:.3f}×{sp[2]:.3f} mm.{warn}",
            busy=False,
        )
        if ct.warnings:
            self.series_details.appendPlainText("\nLoaded with warnings:\n" + "\n".join(ct.warnings))
        self._refresh_model_status()
        if auto and self.auto_run_check.isChecked() and not self.fourd.is_running():
            self._start_auto_chain()

    # ------------------------------------------------------------------ automatic pipeline
    def _start_auto_chain(self) -> None:
        """Chamber model, then (if installed) the vessel/appendage model, then landmark proposal."""
        chain = []
        for spec in MODELS:
            try:
                ready = totalseg.availability(spec).state(spec) == totalseg.ModelState.READY
            except Exception:  # noqa: BLE001
                ready = False
            if ready:
                chain.append(spec.id)
        if not chain:
            self.stage_label.setText(
                "Automatic segmentation skipped: no model is ready. Enter the licence and install the weights above."
            )
            self.right_tabs.setCurrentIndex(0)
            return
        self.auto_chain = chain
        self._auto_total = len(chain)
        self._status("Running AI segmentation automatically (CPU, several minutes)…", busy=False)
        self._run_next_auto()

    def _run_next_auto(self) -> None:
        if not self.auto_chain:
            if self.session.ai is not None:
                self.propose_landmarks(then_refine=True)
            return
        model_id = self.auto_chain.pop(0)
        self.run_segmentation(MODELS_BY_ID[model_id])

    # ------------------------------------------------------------------ model management
    def current_model(self) -> ModelSpec:
        return MODELS_BY_ID[self.model_combo.currentData()]

    def _set_model_state(self, state: totalseg.ModelState, detail: str = "") -> None:
        self.model_state = state
        color = STATE_COLORS.get(state, "#cccccc")
        self.model_status.setText(f"<b style='color:{color}'>● {state.value}</b> {detail}")

    def _refresh_model_status(self) -> None:
        spec = self.current_model()
        self.model_desc.setText(spec.description)
        if self.worker is not None and self.worker.is_running():
            return
        try:
            avail = totalseg.availability(spec)
        except Exception as exc:  # noqa: BLE001
            self._set_model_state(totalseg.ModelState.UNAVAILABLE, f"({type(exc).__name__})")
            return
        state = avail.state(spec)
        detail = ""
        if state == totalseg.ModelState.UNAVAILABLE:
            detail = f"— weights not installed (tasks {', '.join(map(str, avail.weights_missing))})"
        elif state == totalseg.ModelState.LICENSE_UNAVAILABLE:
            detail = "— enter a licence number (free for non-commercial use)"
        elif spec.requires_license:
            detail = f"— licence {avail.license_masked}"
        self._set_model_state(state, detail)
        self.license_button.setVisible(spec.requires_license)
        self.install_button.setEnabled(bool(avail.weights_missing))
        self.run_button.setEnabled(state == totalseg.ModelState.READY and self.session.ct is not None)

    def configure_license(self) -> None:
        spec = self.current_model()
        dlg = LicenseDialog(spec, need_key=True, parent=self)
        if dlg.exec() != LicenseDialog.Accepted:
            return
        self._start_worker("license", totalseg.worker_command("set-license", "--key", dlg.license_key()))

    def install_weights(self) -> None:
        spec = self.current_model()
        avail = totalseg.availability(spec)
        if spec.requires_license and not avail.license_ok:
            self.configure_license()
            return
        dlg = LicenseDialog(spec, need_key=False, parent=self)
        if dlg.exec() != LicenseDialog.Accepted:
            return
        self._set_model_state(totalseg.ModelState.DOWNLOADING)
        self._start_worker("download", totalseg.worker_command("download", "--model", spec.id))

    # ------------------------------------------------------------------ worker process
    def _start_worker(self, kind: str, command: list[str]) -> None:
        if self.worker is not None and self.worker.is_running():
            QMessageBox.warning(self, APPLICATION_NAME, "Another job is running.")
            return
        totalseg.ensure_config()
        self.worker_kind = kind
        self.worker = WorkerProcess(command, totalseg.worker_environment(self.threads_spin.value()), self)
        self.worker.event.connect(self._worker_event)
        self.worker.line.connect(self._worker_line)
        self.worker.percent.connect(self.run_progress.setValue)
        if kind == "run":
            self.worker.steps.connect(self.seg_progress.on_steps)
        self.worker.finished.connect(self._worker_finished)
        self.run_started = time.time()
        self.elapsed_timer.start(1000)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.install_button.setEnabled(False)
        self.run_progress.setRange(0, 100)
        self.run_progress.setValue(0)
        self.stage_label.setText({"license": "Validating licence…", "download": "Downloading model weights…", "run": "Starting inference…"}[kind])
        self.run_log.appendPlainText(f"--- {kind} started {datetime.now():%Y-%m-%d %H:%M:%S}")
        self.session.log(f"Worker '{kind}' started")
        self.worker.start()

    def _tick(self) -> None:
        if self.worker is not None and self.worker.is_running():
            el = int(time.time() - self.run_started)
            self.statusBar().showMessage(f"{self.worker_kind}: {el // 60:d}:{el % 60:02d} elapsed", 1500)

    def _worker_event(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "stage":
            self.stage_label.setText(ev.get("text", ""))
            if self.worker_kind == "run":
                self.seg_progress.stage("starting model", 4)
            self.run_log.appendPlainText("» " + ev.get("text", ""))
            if self.worker_kind == "run":
                self.run_progress.setRange(0, 0)
        elif kind == "versions":
            self.versions = {k: v for k, v in ev.items() if k != "event"}
            if self.worker_kind == "run":
                dev = "GPU · " + str(ev.get("gpu")) if ev.get("device") == "gpu" else "CPU"
                self.seg_progress.model_device = dev
            self.run_log.appendPlainText("Versions: " + ", ".join(f"{k} {v}" for k, v in self.versions.items()))
        elif kind == "error":
            self.run_log.appendPlainText("ERROR: " + ev.get("text", ""))
        elif kind == "done":
            self.run_log.appendPlainText("✓ " + ev.get("text", ""))

    def _worker_line(self, text: str) -> None:
        self.run_log.appendPlainText(text)
        self.session.log(text)
        low = text.lower()
        if self.worker_kind == "run" and any(k in low for k in ("predicting", "resampling", "saving", "cropping", "rough")):
            self.stage_label.setText(text[:160])

    def cancel_worker(self) -> None:
        if self.worker is not None and self.worker.is_running():
            self.auto_chain = []
            self.worker.kill()
            self.run_log.appendPlainText("Cancelled by user.")

    def _worker_finished(self, code: int) -> None:
        self.elapsed_timer.stop()
        self.cancel_button.setEnabled(False)
        self.run_progress.setRange(0, 100)
        kind = self.worker_kind
        errors = [e.get("text", "") for e in (self.worker.events if self.worker else []) if e.get("event") == "error"]
        elapsed = time.time() - self.run_started
        self.session.log(f"Worker '{kind}' finished with exit code {code} after {elapsed:.0f} s")
        if code == 0:
            self.run_progress.setValue(100)
            if kind == "run":
                self.seg_progress.stage("loading masks", 96)
                self._set_model_state(totalseg.ModelState.COMPLETED, f"in {elapsed / 60:.1f} min")
                self.stage_label.setText("Inference completed. Loading masks…")
                self._load_inference_output(elapsed)
                return
            self.stage_label.setText("Licence accepted." if kind == "license" else "Model weights installed.")
        else:
            msg = errors[-1] if errors else f"exit code {code}"
            self.auto_chain = []
            if kind == "run":
                self.seg_progress.finish(False, msg)
                self._set_model_state(totalseg.ModelState.FAILED, "")
                self.stage_label.setText("Inference failed: " + msg)
            else:
                self.stage_label.setText(f"{kind.capitalize()} failed: {msg}")
            QMessageBox.critical(self, APPLICATION_NAME, f"{kind.capitalize()} failed:\n\n{msg}\n\nSee the processing log for details.")
        self._refresh_model_status()

    # ------------------------------------------------------------------ inference
    def run_segmentation(self, spec: ModelSpec | None = None) -> None:
        if self.studies.batch.is_running():
            self.auto_chain = []
            self._status("Batch analysis is using the GPU: segmentation of this series was not started. "
                         "Add the study to the batch, or run it when the batch has finished.", busy=False)
            return
        if self.session.ct is None:
            QMessageBox.information(self, APPLICATION_NAME, "Load a CT series first.")
            return
        if not isinstance(spec, ModelSpec):  # button clicks pass a bool
            spec = self.current_model()
            self.auto_chain = []
            self._auto_total = 0
        self.run_spec = spec
        self.stage_label.setText(f"{spec.name}: preparing…")
        total_models = getattr(self, "_auto_total", 0) or 1
        this_model = total_models - len(self.auto_chain) if getattr(self, "_auto_total", 0) else 1
        self.seg_progress.start(spec.name, this_model, total_models)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = runs_dir() / f"{self.session.ct.pseudonym}_{spec.task}_{stamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        ct = self.session.ct
        self._set_model_state(totalseg.ModelState.RUNNING)
        self.stage_label.setText("Writing CT as NIfTI (LPS geometry preserved)…")
        run_dir = self.run_dir

        def write(progress, cancelled):
            path = run_dir / "ct.nii.gz"
            sitk.WriteImage(ct.image, str(path), useCompression=True)
            return path

        def written(path: Path):
            self._start_worker(
                "run",
                totalseg.worker_command(
                    "run",
                    "--model",
                    spec.id,
                    "--input",
                    str(path),
                    "--output",
                    str(run_dir / "model_output.nii.gz"),
                    "--threads",
                    str(self.threads_spin.value()),
                    "--device",
                    self.device_combo.currentData(),
                ),
            )

        self._run_task(Task(write), written)

    def _load_inference_output(self, elapsed: float) -> None:
        spec = self.run_spec or self.current_model()
        ct = self.session.ct
        out = self.run_dir / "model_output.nii.gz"
        prov = {
            "versions": self.versions,
            "inference_seconds": round(elapsed, 1),
            "threads": self.threads_spin.value(),
            "device": self.versions.get("device", "cpu"),
            "run_folder": str(self.run_dir),
        }
        write_run_manifest(self.run_dir, {"model": spec.id, "task": spec.task, **prov, "ct_geometry": ct.geometry_dict()})

        def job(progress, cancelled):
            return load_model_output(out, ct.image, spec, prov)

        def done(result):
            if "LV" in spec.expected_keys:
                self.session.ai = result
                self.session.refined = None
                self.overlay_combo.setCurrentText(OVERLAY_AI if self.session.auxiliary is None else OVERLAY_AI_AUX)
            else:
                self.session.auxiliary = result
                self.overlay_combo.setCurrentText(OVERLAY_AUX if self.session.ai is None else OVERLAY_AI_AUX)
            self.session.log(f"Segmentation loaded ({spec.id}): " + "; ".join(result.geometry_notes))
            self._update_overlay()
            self._update_results()
            self._set_model_state(totalseg.ModelState.LOADED, f"— {len(result.present_keys())} structures")
            self.stage_label.setText("Segmentation loaded. " + " ".join(result.geometry_notes))
            self.run_button.setEnabled(True)
            self.view3d.render_surfaces()
            self.seg_progress.finish(True, f"{len(result.present_keys())} structures", last=not self.auto_chain)
            self._run_next_auto()

        def fail(msg):
            self.seg_progress.finish(False, msg)
            self.auto_chain = []
            self._set_model_state(totalseg.ModelState.FAILED, "")
            self.stage_label.setText("Could not load the model output: " + msg)
            QMessageBox.critical(self, APPLICATION_NAME, "Could not load the model output:\n\n" + msg)

        self._run_task(Task(job), done, on_fail=fail)

    # ------------------------------------------------------------------ overlay and results
    def _update_overlay(self) -> None:
        if self.session.ct is None:
            return
        self.state.set_labels(self.session.overlay_labels(self.overlay_combo.currentText()))

    def _update_results(self) -> None:
        s = self.session
        self.results_table.setRowCount(0)
        self.qc_list.clear()
        if s.ai is None and s.auxiliary is None:
            return
        rows: list[list[str]] = []
        if s.ai is not None:
            keys = tuple(k for k in ("LV", "RV", "LA", "RA", "MYO", "AO", "PA") if k in s.ai.model.label_map.values())
            ai_m = {m.key: m for m in compute_measurements(s.ai.labels, keys)}
            ref_m = {m.key: m for m in compute_measurements(s.refined.labels, keys)} if s.refined else {}
            for k in keys:
                rows.append(
                    [
                        BY_KEY[k].name,
                        f"{ai_m[k].volume_ml:.1f}",
                        f"{ref_m[k].volume_ml:.1f}" if k in ref_m else "—",
                        "mL",
                        str(ai_m[k].voxels),
                    ]
                )
            mass = lv_mass_g(list(ai_m.values()))
            mass_r = lv_mass_g(list(ref_m.values())) if ref_m else None
            if mass is not None:
                rows.append(
                    [
                        "Estimated LV myocardial mass (×1.05 g/mL)",
                        f"{mass:.1f}",
                        "—" if mass_r is None else f"{mass_r:.1f}",
                        "g",
                        "",
                    ]
                )
        if s.auxiliary is not None:
            keys = tuple(dict.fromkeys(s.auxiliary.model.label_map.values()))
            for m in compute_measurements(s.auxiliary.labels, keys):
                rows.append([f"{m.name} (auxiliary model)", f"{m.volume_ml:.1f}", "—", "mL", str(m.voxels)])
        self.results_table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c in (1, 2, 4):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.results_table.setItem(r, c, item)
        target = s.ai or s.auxiliary
        flags = quality_flags(target.labels, target.model.expected_keys, target.geometry_notes)
        if s.refined is not None:
            flags += [f for f in quality_flags(s.refined.labels, s.refined.model.expected_keys) if f.code != "ok"]
        colors = {"error": QColor(220, 70, 70), "warning": QColor(230, 160, 40), "info": QColor(120, 190, 130)}
        for f in flags:
            item = QListWidgetItem(f"[{f.severity.upper()}] {f.message}")
            item.setForeground(QBrush(colors.get(f.severity, QColor(200, 200, 200))))
            self.qc_list.addItem(item)

    # ------------------------------------------------------------------ landmarks
    def _sync_landmarks(self) -> None:
        self.state.landmarks = self.session.landmarks
        self.landmark_tree.blockSignals(True)
        self.landmark_tree.clear()
        for lm in self.session.landmarks:
            item = QTreeWidgetItem(
                [lm.title, lm.status, str(len(lm.points_lps)), "" if lm.confidence is None else f"{lm.confidence:.2f}", ""]
            )
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(4, Qt.Checked if lm.enabled else Qt.Unchecked)
            item.setData(0, Qt.UserRole, lm.uid)
            color = {"validated": QColor(0, 200, 110), "auto-proposed": QColor(240, 160, 0)}.get(lm.status)
            if color:
                item.setForeground(1, QBrush(color))
            self.landmark_tree.addTopLevelItem(item)
            if lm is self.state.active_landmark:
                item.setSelected(True)
        self.landmark_tree.blockSignals(False)
        self.state.landmarksChanged.emit()

    def _landmarks_edited(self) -> None:
        self._sync_landmarks()

    def _current_landmark(self) -> Landmark | None:
        items = self.landmark_tree.selectedItems()
        if not items:
            return None
        uid = items[0].data(0, Qt.UserRole)
        return next((lm for lm in self.session.landmarks if lm.uid == uid), None)

    def _landmark_selected(self) -> None:
        self.state.active_landmark = self._current_landmark()
        self.state.landmarksChanged.emit()

    def _landmark_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 4:
            return
        uid = item.data(0, Qt.UserRole)
        for lm in self.session.landmarks:
            if lm.uid == uid:
                lm.enabled = item.checkState(4) == Qt.Checked

    def _toggle_edit(self, on: bool) -> None:
        self.state.edit_landmarks = on

    def propose_landmarks(self, then_refine: bool = False) -> None:
        if self.session.ai is None:
            QMessageBox.information(self, APPLICATION_NAME, "Run or load an AI chamber segmentation first.")
            return
        self._status("Proposing landmarks from mask interfaces…", busy=True)

        def job(progress, cancelled):
            return self.session.propose_landmarks()

        def done(props: list[Landmark]):
            kinds = {p.kind for p in props}
            self.session.landmarks = [lm for lm in self.session.landmarks if lm.kind not in kinds or lm.status == STATUS_VALIDATED] + props
            self._sync_landmarks()
            missing = [KINDS_BY_ID[k].name for k in ("mitral", "tricuspid", "aortic", "pulmonary") if k not in kinds]
            msg = f"Proposed {len(props)} landmark(s)."
            if missing:
                msg += " Not found (place manually): " + ", ".join(missing) + "."
            self._status(msg, busy=False)
            self.seg_progress.note(msg)
            if then_refine:
                self.apply_refinement(auto=True)

        self._run_task(Task(job), done)

    def new_landmark(self) -> None:
        if self.session.ct is None:
            return
        kind = self.new_kind.currentData()
        n = sum(1 for lm in self.session.landmarks if lm.kind == kind) + 1
        lm = Landmark(kind=kind, status=STATUS_MANUAL, label=f"{KINDS_BY_ID[kind].name} {n}" if KINDS_BY_ID[kind].multiple else "")
        self.session.landmarks.append(lm)
        self.state.active_landmark = lm
        self.edit_check.setChecked(True)
        self._sync_landmarks()
        self._status("New landmark: Shift+click in any view (or 'Add point at crosshair') to add at least 3 points on the annulus/ostium.")

    def add_point_at_cursor(self) -> None:
        lm = self._current_landmark()
        if lm is None:
            return
        lm.points_lps.append(self.state.cursor_lps.copy())
        lm.mark_edited()
        self._sync_landmarks()

    def delete_last_point(self) -> None:
        lm = self._current_landmark()
        if lm and lm.points_lps:
            lm.points_lps.pop()
            lm.mark_edited()
            self._sync_landmarks()

    def jump_to_landmark(self) -> None:
        lm = self._current_landmark()
        if lm is None or not lm.points_lps:
            return
        plane = lm.plane()
        self.state.set_cursor_lps(plane.point if plane else lm.points_lps[0])

    def validate_landmark(self) -> None:
        lm = self._current_landmark()
        if lm is None:
            return
        if lm.plane() is None:
            QMessageBox.information(self, APPLICATION_NAME, "A landmark needs at least 3 non-collinear points.")
            return
        lm.status = STATUS_VALIDATED
        self._sync_landmarks()

    def delete_landmark(self) -> None:
        lm = self._current_landmark()
        if lm is None:
            return
        self.session.landmarks.remove(lm)
        self.state.active_landmark = None
        self._sync_landmarks()

    def clear_landmarks(self) -> None:
        if self.session.landmarks and QMessageBox.question(self, APPLICATION_NAME, "Delete all landmarks?") == QMessageBox.Yes:
            self.session.landmarks = []
            self.state.active_landmark = None
            self._sync_landmarks()

    def save_landmarks(self) -> None:
        if not self.session.landmarks or self.session.ct is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save landmarks", f"{self.session.ct.pseudonym}_landmarks.json", "JSON (*.json)")
        if path:
            save_landmarks(Path(path), self.session.landmarks, {"study_pseudonym": self.session.ct.pseudonym})

    def load_landmarks(self) -> None:
        if self.session.ct is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load landmarks", "", "JSON (*.json)")
        if path:
            try:
                self.session.landmarks += load_landmarks(Path(path))
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, APPLICATION_NAME, f"Could not read landmarks: {exc}")
                return
            self._sync_landmarks()

    def apply_refinement(self, auto: bool = False) -> None:
        """Landmark planes (and, if available, the vessel/appendage labels) limit the chamber masks.

        ``auto`` (after an automatic run): no confirmation; uses the auto-proposed planes and subtracts the auxiliary
        labels when that model ran. The result is labelled as refined from unvalidated proposals until reviewed.
        """
        if self.session.ai is None:
            if not auto:
                QMessageBox.information(self, APPLICATION_NAME, "An AI chamber segmentation is required.")
            return
        unvalidated = [lm.title for lm in self.session.landmarks if lm.enabled and lm.status != STATUS_VALIDATED]
        if auto:
            self.subtract_aux_check.setChecked(self.session.auxiliary is not None)
        elif unvalidated:
            ans = QMessageBox.question(
                self,
                APPLICATION_NAME,
                "These landmarks have not been marked as validated:\n\n" + "\n".join(unvalidated) + "\n\nApply them anyway?",
            )
            if ans != QMessageBox.Yes:
                return
        subtract = self.subtract_aux_check.isChecked()
        if subtract and self.session.auxiliary is None:
            QMessageBox.information(
                self, APPLICATION_NAME, "Run the auxiliary model (TotalSegmentator total, cardiac structures) first, or untick the option."
            )
            return
        self._status("Applying refinement…", busy=True)

        def job(progress, cancelled):
            return self.session.apply_refinement(subtract)

        def done(_res):
            lines = [
                f"{st.landmark} → {st.structure}: removed {st.removed_voxels} voxels ({st.removed_ml:.1f} mL) {st.note}"
                for st in self.session.refinement_log
            ]
            self.refine_log.setPlainText("\n".join(lines) or "Nothing to refine (no enabled landmark with ≥3 points).")
            self.overlay_combo.setCurrentText(OVERLAY_REFINED)
            self._update_overlay()
            self._update_results()
            note = " (from auto-proposed planes: review them in the Landmarks tab)" if auto and unvalidated else ""
            self._status("Refined mask created" + note + ". Raw AI masks are unchanged.", busy=False)
            self.seg_progress.note("Done: AI masks, landmarks and refined volumes ready" + note)
            self.save_session(edited=not auto, quiet=True)

        self._run_task(Task(job), done)

    # ------------------------------------------------------------------ export
    def export(self) -> None:
        s = self.session
        if s.ct is None or (s.ai is None and s.auxiliary is None):
            QMessageBox.information(self, APPLICATION_NAME, "Nothing to export yet: load a series and run segmentation.")
            return
        base = QFileDialog.getExistingDirectory(self, "Choose export folder", str(self.settings.value("export_dir", str(Path.home()))))
        if not base:
            return
        self.settings.setValue("export_dir", base)
        out = Path(base) / f"{s.ct.pseudonym}_{datetime.now():%Y%m%d_%H%M%S}"
        self._status("Exporting…", busy=True)

        def job(progress, cancelled):
            return export_results(
                out,
                pseudonym=s.ct.pseudonym,
                ct=s.ct.image,
                ai=s.ai or s.auxiliary,
                refined=s.refined,
                auxiliary=s.auxiliary if s.ai is not None else None,
                landmarks=s.landmarks,
                refinement_log=s.refinement_log,
                processing_log="\n".join(s.log_lines),
                include_ct=self.include_ct_check.isChecked(),
            )

        def done(written):
            self._status(f"Exported {len(written)} files to {out}", busy=False)
            box = QMessageBox(self)
            box.setWindowTitle(APPLICATION_NAME)
            box.setText(f"Exported {len(written)} files to:\n{out}")
            open_btn = box.addButton("Open folder", QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Close)
            box.exec()
            if box.clickedButton() is open_btn:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))

        self._run_task(Task(job), done)

    def clean_runs(self) -> None:
        root = runs_dir()
        runs = [p for p in root.iterdir() if p.is_dir()]
        if not runs:
            QMessageBox.information(self, APPLICATION_NAME, "No temporary runs to delete.")
            return
        if QMessageBox.question(
            self, APPLICATION_NAME, f"Delete {len(runs)} temporary run folder(s) (CT NIfTI copies and raw model outputs) in\n{root}?"
        ) == QMessageBox.Yes:
            for p in runs:
                shutil.rmtree(p, ignore_errors=True)
            from cardiac_cta.dicom.scanner import clear_scan_cache

            clear_scan_cache()  # cached DICOM header index (may hold identifiers) goes too

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker is not None and self.worker.is_running():
            if QMessageBox.question(self, APPLICATION_NAME, "A job is running. Stop it and quit?") != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.kill()
        self.settings.setValue("geometry_v2", self.saveGeometry())
        super().closeEvent(event)
