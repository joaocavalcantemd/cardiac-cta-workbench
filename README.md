# Cardiac CTA Workbench

Research desktop application for Windows. It loads clinical cardiac CTA DICOM studies, shows them in synchronised
double-oblique MPR views in true patient space, runs actual AI chamber segmentation on the CPU
(TotalSegmentator `heartchambers_highres`), lets you review and refine the masks against valve-plane and
ostial landmarks, and exports volumes, LV mass, quality-control flags and NIfTI masks.

> **Research use only.** Not a medical device. Not validated for clinical decision making.

## Install (end users)

1. Download `CardiacCTAWorkbench-Setup.exe` from the latest successful run of the
   **Windows build, tests and installer** workflow (Actions tab → run → Artifacts), or from a release.
2. Double-click it and follow the installer. No Python or administrator rights are needed.
3. Start **Cardiac CTA Workbench** from the Start menu or the desktop shortcut.
4. On first use of a model: **Segmentation → Licence…** (enter your TotalSegmentator licence number; it is free
   for non-commercial use: <https://backend.totalsegmentator.com/license-academic/>), then
   **Install model weights…**. Weights are downloaded once (about 0.5–1 GB) to
   `%LOCALAPPDATA%\CardiacCTAWorkbench\models`.

See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for the full workflow.

## What works (v0.2)

| Area | Status |
|---|---|
| DICOM folder / ZIP import, series detection, localizer and unsupported-object exclusion | implemented, tested |
| Multiphase series split by cardiac phase (Siemens ScanOptions / ImageComments, trigger time, temporal index) | implemented, tested |
| Slice sorting by physical position, rescale slope/intercept, LPS geometry, gantry tilt / missing slice detection | implemented, tested |
| Synchronised axial/coronal/sagittal MPR, crosshair, wheel scroll, zoom, pan, W/L, orientation letters | implemented, tested |
| Rotatable crosshairs (double-oblique MPR with grab handles) | implemented, tested |
| TotalSegmentator heartchambers_highres CPU inference in a separate worker process | implemented; real inference validated per [docs/TEST_REPORT.md](docs/TEST_REPORT.md) |
| Licence entry, weight download with progress, model status states | implemented |
| Overlays with per-structure toggles, opacity, outline mode | implemented |
| Volumes (LV, RV, LA, RA, LV myocardium), LV mass ×1.05 g/mL, QC flags | implemented, tested |
| CSV / Excel / NIfTI / JSON export with provenance | implemented, tested |
| Annular & ostial landmarks (auto-proposed from mask interfaces, editable, validated) and plane-based refinement | implemented, tested on geometric fixtures; clinical behaviour to be validated |
| Windows installer via GitHub Actions (windows-2022, PyInstaller + Inno Setup) with launch and install tests | implemented |
| Multiphase / 4D functional analysis (EF, EDV, ESV) | **not implemented** (roadmap) |

## Developer setup

```bash
python -m venv .venv && .venv\Scripts\activate     # Python 3.11
pip install -r requirements-dev.txt && pip install -e . --no-deps
python -m pytest -q
python -m cardiac_cta                                 # run the app from source
python -m cardiac_cta --smoke-test --check-worker     # headless launch test
```

Packaging: `pyinstaller packaging/CardiacCTAWorkbench.spec`, then `iscc packaging/installer.iss`.
The CI workflow is `.github/workflows/windows-build.yml`.

## Architecture

```
src/cardiac_cta/
  dicom/scanner.py      series discovery & classification (metadata only)
  dicom/loader.py       single-frame CT stack -> SimpleITK volume in LPS, HU
  geometry/mpr.py       identity-LPS display grid, exact reorientation or resampling, plane conventions
  segmentation/models.py    model registry (ModelSpec); add new models here
  segmentation/totalseg.py  TotalSegmentator home, licence, weight checks, worker command (no torch import)
  worker.py             out-of-process inference / download / licence validation (JSON events on stdout)
  segmentation/result.py    load model output, verify geometry vs CT, map to structure codes
  quant/volumes.py, quant/export.py   volumes, mass, QC flags, exports
  landmarks/            landmark model, plane fit, proposal from mask interfaces, refinement
  session.py            loaded study state (no Qt)
  ui/                   PySide6 main window, MPR views, dialogs
```

Model weights are never bundled or redistributed. Patient data never leave the computer.

## Licence

Application source: Apache-2.0. Model weights are governed by their own licences (see the About dialog).
