# Test report: Cardiac CTA Workbench 0.2.0

Research use only. Nothing in this report is a clinical validation. The categories below are kept separate on purpose: passing unit tests says nothing about the installer, and a working installer says nothing about the AI model on real data.

Status keys: **PASS** (observed), **FAIL** (observed), **NOT RUN** (not attempted), **PENDING** (in progress at the time of writing).

## 1. Automated tests (pytest)

| Environment | Result |
|---|---|
| Linux container, Python 3.11, Qt offscreen | 55 passed, 0 failed |
| GitHub Actions windows-2022, Python 3.11 | all passed (every CI run since run 3) |
| Joao's Windows PC, Python 3.12.5, from source | 52 passed, 0 failed (before the 3 tests added with the real-data fixes) |

Coverage by area: DICOM import (series splitting, multiphase, localizers, multi-frame, ZIP, tiny stacks, tilt/gaps, diastolic preference, pseudonyms), geometry (LPS/RAS, reorientation, oblique resampling, nearest-neighbour labels), MPR viewer (slice sampling, crosshair rotation, scroll direction, orientation letters, VTK surfaces), segmentation layer (label mapping, geometry checks, worker protocol with a stub model), quantification and QC, export (CSV/XLSX/NIfTI/provenance), landmarks and refinement, headless CLI, application smoke test.

These tests use synthetic phantoms and a stub model. They do not test the AI model's accuracy.

## 2. Windows packaging validation (GitHub Actions, windows-2022)

| Step | Result |
|---|---|
| PyInstaller build (GUI exe + console worker exe) | PASS |
| Frozen smoke test: launch, import a DICOM series, three MPR views render, crosshair click and double-oblique rotation, worker imports torch + torchvision ops + nnU-Net + TotalSegmentator | PASS (run 6) |
| Inno Setup installer `CardiacCTAWorkbench-Setup.exe` (about 360 MB) | PASS |
| Silent per-user install, installed smoke test, GUI kept running 25 s, uninstall | PASS (runs 4 and 6) |

Runner: Windows Server 2022 (10.0.20348), Python 3.11.9, torch 2.15.0+cpu, torchvision 0.29.2+cpu, TotalSegmentator 2.18.0, nnU-Net 2.8.1.

## 3. Real DICOM import validation

| Data | Where | Result |
|---|---|---|
| 3D Slicer CTACardio sample (public, SHA256-verified), written as DICOM | Windows CI | PASS: pixels and geometry identical to the source volume |
| Batman-MAC de-identified study (multi-series, incl. a 3060-image multiphase TAVR series) | Joao's PC | PASS after fixes: all phases split (Siemens phase tags), one-image blocks rejected, default series = diastolic recon |

## 4. Actual AI segmentation validation

Real TotalSegmentator inference on CPU, from source, on Joao's PC (Batman-MAC). Weights were downloaded by the app under Joao's own licence; they are not distributed with the app.

| Run | Model | Series | Result |
|---|---|---|---|
| 1 | heartchambers_highres | #21, 330 ms | PASS, 233 s. LV 74.9, RV 68.9, LA 124.8, RA 113.4, MYO 146.8 mL; LV mass 154.1 g; no QC flags |
| 2 | heartchambers_highres | #12, 75% R-R | PASS. LV 113.0, RV 117.4, LA 112.3, RA 94.1, MYO 152.2 mL; LV mass 159.8 g |
| 3 | total (cardiac subset) | #21 | PASS. Heart 653, LAA 11.9, PV 34.7, SVC 21.9, IVC 21.7 mL |
| 4 | landmark proposal (annulus diameters) | #12, 75% R-R | PASS. Aortic 20.3, mitral 32.3, tricuspid 41.6, pulmonary 23.4 mm |

These numbers show the pipeline runs end to end on real data. They have not been compared with expert manual segmentation, so they are not evidence of accuracy. Runs 1 and 2 are different series and phases, so their differences are not a reproducibility measure. No EF, EDV, ESV or stroke volume is reported.

## 5. AI inference inside the packaged (frozen) application

| CI run | Result |
|---|---|
| Run 4 | FAIL: `operator torchvision::nms does not exist` (torchvision compiled ops were not bundled; chain nnU-Net, then dynamic_network_architectures, then timm, then torchvision) |
| Run 5 | FAIL: same error. torchvision 0.29 names its ops library `_C_stable` and loads it with `torch.ops.load_library`, so PyInstaller never saw it |
| Run 6 | PASS. The ops library is copied explicitly. Frozen worker downloaded the weights (tasks 297 + 293) and segmented the CTACardio sample on CPU in 76 s; mask geometry matched the CT exactly. Heart 499.8, aorta 133.0, pulmonary veins 19.5, LAA 4.9, SVC 16.2, IVC 24.1 mL |

The licensed heartchambers_highres model is not run on CI because the licence key is not stored there. It has been run on real data from source (section 4); the frozen worker uses the same code path.

## 6. Not tested

- Manual-reference accuracy (Dice, volume agreement) on any dataset.
- Multiphase (4D) analysis: not implemented yet.
- GPU inference.
- Other vendors' DICOM beyond the data listed above.
