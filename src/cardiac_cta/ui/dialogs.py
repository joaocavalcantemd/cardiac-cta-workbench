"""Dialogs: model licence entry/acceptance, About, and help."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QTextBrowser,
    QVBoxLayout,
)

from cardiac_cta.segmentation.models import ModelSpec
from cardiac_cta.segmentation.totalseg import license_format_ok
from cardiac_cta.version import APPLICATION_NAME, CREATED_BY, RESEARCH_DISCLAIMER, __version__


class LicenseDialog(QDialog):
    """Shows the model licence and collects explicit acceptance (and a licence number when needed)."""

    def __init__(self, spec: ModelSpec, need_key: bool, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Model licence: {spec.name}")
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        text = QLabel(
            f"<b>{spec.name}</b><br><br>{spec.license_summary}<br><br>"
            f"Licence information: <a href='{spec.license_url}'>{spec.license_url}</a><br><br>"
            f"<i>Please cite:</i> {spec.citation}<br><br>"
            "Only model weights are downloaded. No images or patient data leave this computer. "
            "TotalSegmentator's optional anonymous usage statistics are switched off by this application."
        )
        text.setWordWrap(True)
        text.setOpenExternalLinks(True)
        text.setTextInteractionFlags(Qt.TextBrowserInteraction)
        layout.addWidget(text)
        self.key_edit: QLineEdit | None = None
        if need_key:
            layout.addWidget(QLabel("TotalSegmentator licence number (18 characters, e.g. aca_XXXXXXXXXXXXXX):"))
            self.key_edit = QLineEdit()
            self.key_edit.setPlaceholderText("aca_...")
            self.key_edit.setEchoMode(QLineEdit.PasswordEchoOnEdit)
            layout.addWidget(self.key_edit)
        self.accept_box = QCheckBox(
            "I have read the licence terms and my use complies with them (non-commercial use for the academic licence)."
        )
        layout.addWidget(self.accept_box)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.accept_box.toggled.connect(self._update)
        if self.key_edit:
            self.key_edit.textChanged.connect(self._update)
        self._update()

    def _update(self) -> None:
        ok = self.accept_box.isChecked()
        if self.key_edit is not None:
            ok = ok and license_format_ok(self.key_edit.text())
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def license_key(self) -> str:
        return self.key_edit.text().strip() if self.key_edit else ""


HELP_HTML = """
<h3>Workflow</h3>
<ol>
<li><b>Import</b> a DICOM folder or ZIP (File menu or Study panel). Series are classified; localizers,
enhanced multi-frame and non-CT objects are listed but cannot be loaded. Multiphase series are split by phase.</li>
<li><b>Select</b> the CTA series (the best candidate is pre-selected; always confirm it) and click <i>Load series</i>.</li>
<li><b>Review</b> the volume in the synchronised axial, coronal and sagittal views.</li>
<li><b>Segmentation</b> panel: choose the model, enter/accept the licence, install weights once, then <i>Run segmentation</i>
(CPU; typically several minutes).</li>
<li><b>Inspect</b> the masks in all three planes; toggle structures, opacity and outline mode.</li>
<li><b>Landmarks</b> panel: propose annular/ostial planes from the masks, edit and validate them, then <i>Apply refinement</i>
to create a refined mask (raw AI masks are kept unchanged).</li>
<li><b>Export</b>: masks (NIfTI), measurements (CSV/Excel), QC, landmarks and provenance.</li>
</ol>
<h3>Mouse and keys</h3>
<ul>
<li>Left drag up/down on the image: scroll through slices. Left click: move the crosshair there (all views follow). Drag the crosshair centre or a line to move it.</li>
<li>Press the wheel button down and drag: zoom all three views together about the crosshair (drag up = zoom in). Rolling the wheel, Up / Down / PgUp / PgDn: scroll slices.</li>
<li>Right drag: window (horizontal) and level (vertical). Ctrl+left drag: pan. R: reset view.</li>
<li>Landmark edit mode: drag points; Shift+click adds a point to the selected landmark.</li>
</ul>
<h3>Conventions</h3>
<p>Radiological display: patient right on screen left (axial, coronal); sagittal viewed with anterior on the left.
Coordinates are shown in RAS millimetres (x+ right, y+ anterior, z+ superior); exports also give DICOM LPS.</p>
"""


class TextDialog(QDialog):
    def __init__(self, title: str, html: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(640, 560)
        layout = QVBoxLayout(self)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(html)
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


def about_html(versions: dict | None = None) -> str:
    from cardiac_cta.segmentation.models import MODELS

    rows = "".join(
        f"<li><b>{m.name}</b>: {m.license_summary} <a href='{m.license_url}'>{m.license_url}</a></li>" for m in MODELS
    )
    vers = "".join(f"<li>{k}: {v}</li>" for k, v in (versions or {}).items())
    return (
        f"<h2>{APPLICATION_NAME} {__version__}</h2><p>{CREATED_BY}</p><p><b>{RESEARCH_DISCLAIMER}</b></p>"
        "<p>All processing runs locally. Patient images are never uploaded. Network access is used only to download "
        "model weights and to validate a TotalSegmentator licence number, when you ask for it.</p>"
        f"<h3>Models</h3><ul>{rows}</ul>"
        + (f"<h3>Versions</h3><ul>{vers}</ul>" if vers else "")
        + "<p>TotalSegmentator: Wasserthal J. et al., Radiology: AI 2023. nnU-Net: Isensee F. et al., Nature Methods 2021.</p>"
    )
