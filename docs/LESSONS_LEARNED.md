# Lessons learned: errors, corrections and improvements

A running log of what went wrong, how it was fixed, and what to do differently in future versions. **Add to it with
every change that fixes a bug or follows user feedback.** Newest entries go at the top of each section.

Research use only. No patient identifiers belong in this file: refer to studies by pseudonym (`S-xxxxxxxx`) or
by the name of the de-identified test set.

---

## 1. Working rules (from the user)

| Rule | Why |
|---|---|
| Never open app windows or test copies on the user's laptop without asking each time. Remote checks run headless only (`pytest`, CLI). | Extra windows got in the way of his work and overloaded the machine. |
| Fewer clarifying questions: build working software, not mockups. Say which reading of an ambiguous request was chosen. | He reviews by using the app. |
| Patient data stays local. No PHI in the repo, tests, docs, logs or commit messages. Never copy names or IDs from screenshots (the PACS screenshot had real PHI). | Privacy and research ethics. |
| The licence key is never stored in the repo or logs. | Licensing. |
| No EF, EDV, ESV or stroke volume from a single CT phase. Function needs a valid multiphase analysis with cycle coverage. | One phase cannot give function. |
| One study open at a time. Opening another study saves and closes the current one first. | Opening a second study used to overlap the first. |
| GPU by default (RTX 3050 Ti, 4 GB). Fall back to the CPU only after a GPU failure. One GPU job at a time: the batch and the viewer segmentation exclude each other. | 4 GB VRAM. |

## 2. Requirements that changed after the first try

Read each request literally, and check the wording when a control is described.

- **Zoom.** The first version zoomed when the wheel was **rolled**. He meant **press the wheel and drag**: drag up zooms in, synced across the views. Rolling the wheel scrolls slices.
- **Video export.** The first plan was a right-click menu. He wanted a **toolbar button** and a dialog to choose one view or all four, MP4 or AVI.
- **Close study.** The first version was a "Close" button. He wanted a **big ✕ at the top right**, like a window close.
- **Save session.** It was in the menu only, and he did not find it. It now has a visible **Save** toolbar button and a button in the 4D tab. Lesson: make every major action a visible button.
- **4D tab.** The Results tab was in front. The 4D tab must be in front and centre, with the Results tab hidden.
- **Study list.** It listed MRI studies. It must show **CT only**, and studies can be removed.
- **Regurgitation formula.** Regurgitant volume = |LV SV − RV SV|. Regurgitant fraction = RVol / the larger SV. Only shown with cycle coverage.

## 3. Bugs and their fixes

### Crashes and data
- **Access violation when opening a 4D cine whose heart filled the field of view.**
  - Cause: `np.ascontiguousarray(arr[box])` returned a **view** of a SimpleITK buffer that was freed later. When the crop covered the whole volume, slicing made no copy.
  - Fix: always `np.array(..., copy=True)` (`cine.build_cine`).
  - Lesson: never keep numpy views of `GetArrayViewFromImage` beyond the image's lifetime.
- **The study list lost entries when written from two places at once.** `Library.add_series` now reloads before it writes (merge, then save). Any shared JSON store should reload, then write to a temp file and replace.
- **LV mass showed on every row of the export.** It now appears only on the LV row. The regurgitation columns go on the larger ventricle's row.
- **Regurgitation columns were missing from the CSV.** A scripted string replace had failed silently. **Lesson:** every scripted edit must `assert old in text` before replacing.

### Viewer and UI
- **The cine opened at the edge of the volume.** It now centres on the LV (`cine.heart_centre`).
- **Cine playback was slower than real time.** The timer now follows the wall clock and skips frames instead of counting ticks.
- **The window was too wide for 1920×1080 at 125% (1536 logical px).**
  - The studies page sits in a `QScrollArea`, and the toolbars are compact.
  - A smoke test checks the minimum width (≤ 1400 offscreen; Qt fonts differ between Linux and Windows offscreen).
- **The ED/ES column stayed too wide.** `setColumnWidth` only works after the column's resize mode is set to `Fixed`.
- **The 4D dock was split under the Segmentation dock.** The order of the `tabifyDockWidget` calls matters.
- **Testing dock visibility in a window that was never shown.** Use `isHidden()`, not `isVisible()`.
- **Ctrl+W with no study open cleared the list selection.** `close_study` now does nothing when no study is open.

### Video export
- **At 125% display scaling, frames were drawn at 80% size and low resolution.** Capture in physical pixels (`setDevicePixelRatio(1)` on the grab).
- **Black first frames after a page switch.** Let the view settle and redraw first (`settle`). Check the frame with `is_blank`, and retry before refusing.
- **A blank video in tests.** The `pages` stack's current widget did not match the page state. Set the current widget explicitly.
- **The 3D quadrant needs `View3D.snapshot()`** (`vtkWindowToImageFilter`), because a widget grab of a VTK view is black.

### Packaging and environment
- **Frozen build: torchvision ops missing for timm and nnU-Net.**
  - Bundle the torchvision ops and the `_C_stable` library explicitly.
  - The smoke test imports the full inference chain.
- **imageio-ffmpeg in the frozen app.** Use `collect_data_files("imageio_ffmpeg", subdir="binaries")` plus the hidden import.
- **Dev launcher dependency drift.**
  - `run_latest.ps1` reinstalls requirements when the SHA256 of requirements.txt and pyproject.toml changes (stamp file in the venv).
  - It never touches torch: the CUDA build is installed separately.
- **numpy and scipy pins.** Keep versions compatible with Python 3.11 on Windows CI.

### DICOM
- **Stacks of fewer than 3 images were offered as series.** They are now rejected.
- **The default phase for single-phase work** is the diastolic one.
- **Pseudonyms are per study** (`S-` + 8 hex characters of the SHA-256 of the StudyInstanceUID).

### Dev and test environment
- **A cloud container reset lost the installed packages** (PySide6, TotalSegmentator). After a reset, reinstall from requirements.
- **A stray `/tmp/.../dl` directory shadowed a module named `dl`.** Keep scratch scripts out of the working directory and run untrusted paths with `python -I`.
- **Synthetic test studies use "trigger N ms" phase labels, not % R-R.** Tests must not assume % labels. `next_phase` falls back to plain order without them.

## 4. Design decisions worth keeping

- **One run folder per multiphase series**, shared by the app, the batch and the CLI. Results from any of them show up everywhere, and finished phases are reused (resumable).
- **The batch runs one study at a time in a subprocess** (`python -m cardiac_cta.cli` or the frozen CLI) and reports through `@@BATCH {json}` lines.
  - The UI never runs inference in-process for the batch.
  - Killing the process is a safe pause, because finished phases are already saved.
- **ED/ES-first order** (`fourd.next_phase`).
  - First the phases nearest 0, 35, 90, 70 and 20% R-R, then the neighbours of the current volume extremes, then the rest.
  - EF is provisional after about 5 phases, about 2–3 minutes per study on the 3050 Ti.
- **Functional series = the multiphase series with the most phases.**
- **The cine is cropped to the heart with a 30 mm margin.** 20 phases then fit in about 2 GB of RAM.
- **Closing a study runs `gc`.** Measured: 2.2 GB with a 4D study open, 0.85 GB after close.

## 5. Validation on real (de-identified) data

| Study | Result |
|---|---|
| Batman-MAC | LV EF 50.1%, RV EF 52.3%, LV mass 162 g at ED |
| S-59350 | LV EDV 245 / ESV 126 mL, EF 49%; RV EF 32%; RVol 45.5 mL, RF 38.1% (known AR); LV mass 238 g |
| Catalogue of the test folder | 4 studies in 321 s |
| Video, all four views | 1142×844, 60 frames |

## 6. Known open items and ideas for future versions

- **About 0.6–0.8 GB of memory remains after several open/close cycles.** Profile VTK actors and the cine caches.
- **Pause/resume of a GPU batch has only been tested with the fake worker.** Confirm on the laptop that killing the process frees VRAM.
- **The time-remaining estimate** uses the median of recent phase times (55 s default). Calibrate it per device.
- **Possible next steps:**
  - per-phase QC flags (for example, a volume jump between neighbouring phases);
  - a nightly batch;
  - export of the provisional versus final EF difference.
- **Keep the user guide and this file in step with every feature change.**
