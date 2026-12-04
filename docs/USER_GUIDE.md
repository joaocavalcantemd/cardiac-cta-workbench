# Cardiac CTA Workbench — User guide (v0.2, research use only)

## 1. Installation

1. Run `CardiacCTAWorkbench-Setup.exe`. Installation is per user by default (no administrator rights);
   choose *Install for all users* in the first dialog if you prefer `C:\Program Files`.
2. Optionally tick *Create a desktop shortcut*.
3. Launch **Cardiac CTA Workbench** from the Start menu or desktop.

No Python, command prompt or server is needed. Application data (settings, logs, model weights, temporary runs)
lives in `%LOCALAPPDATA%\CardiacCTAWorkbench`.

## 2. First-time model setup

The installer does **not** contain AI weights (licensing).

1. Right panel → **Segmentation** tab → model *TotalSegmentator heartchambers_highres*.
2. **Licence…** → read the terms, enter your TotalSegmentator licence number (free academic licence:
   <https://backend.totalsegmentator.com/license-academic/>), tick the acceptance box → OK. The number is validated
   online with the TotalSegmentator licence server and stored locally.
3. **Install model weights…** → accept → the weights for the cropping model (task 297, open licence) and the
   chamber model (task 301, licensed) are downloaded with progress shown in the log (about 0.5–1 GB in total).
4. The status line turns green: **● Model ready**.

The optional second model *TotalSegmentator total (heart, LAA, pulmonary veins, SVC, IVC)* uses open weights and is
used for atrial boundary refinement (it does not divide the heart into chambers).

Status values shown: *Model unavailable*, *Licence unavailable*, *Model downloading*, *Model ready*,
*Inference running*, *Inference completed*, *Inference failed*, *Segmentation loaded*.

## 3. Loading a study

1. **Import folder…** (a DICOM folder, sub-folders included) or **Import ZIP…**.
2. The series table lists every series with its status:
   * *CT stack* — loadable single-frame CT series. Multiphase series are split per phase (e.g. `[75% R-R]`).
   * *localizer* — scout/topogram, excluded.
   * *not supported* — enhanced multi-frame, secondary capture, non-CT, gantry-tilted or incomplete stacks. The
     details box explains why.
3. The most likely CTA series (thin, ECG-gated, cardiac description) is highlighted and pre-selected. **Always
   confirm the series yourself**, then **Load selected series** (or double-click).
4. Patient identifiers are hidden by default (a pseudonym is shown); tick *Show patient identifiers* to display them.
   Identifiers are never written to logs or exports.

## 3a. Studies page (directory)

The app opens on **Studies** (toolbar: *Studies* | *Viewer*; File → *Studies page*, Ctrl+H). It lists every study
imported or catalogued on this computer: patient (pseudonym unless *Show identifiers* is ticked), sex, birth date,
accession, study date, description, modality, series and image counts, import date, the **functional (multiphase)
series**, and **4D analysis** (*Done · LV EF xx%*, *Partial n/m*, *edited* when ED / ES or a phase was corrected).

- *Import folder…* / *Import ZIP…* scan a study, add it to the list and open it in the viewer.
- *Catalogue a drive / folder…* scans every sub-folder (and ZIP) below the chosen folder, e.g. `D:\`, and adds the
  studies found. Nothing is copied; the list is a local file in the application data folder.
- Search box and *All / Today / Last week / Last month / Last year* (study date) filter the list. While identifiers
  are hidden the search does not look at names, IDs or accession numbers.
- Below the list: series thumbnails of the selected study (a multiphase series is one tile with its phase count),
  its **saved sessions**, and the **batch** queue.
- Double-click a study to open it; an analysed study opens in the 4D tab with its saved session.

## 3b. Saved sessions

Every processed dataset is saved automatically and can be reopened from the *Sessions* tab of the Studies page:

- single phase: AI, refined and auxiliary masks, landmarks (valve planes), volumes and LV mass; saved when the
  refinement is applied and with File → *Save session* (Ctrl+Shift+S).
- 4D: per-phase results stay in the 4D run folder; the session adds your ED / ES choices and corrected phases.
  To correct a phase: in the 4D tab double-click it (or *View selected phase*), edit the valve planes in the
  Landmarks tab and *Apply refinement*. The corrected masks replace that phase's refined masks (the automatic
  ones are kept as `segmentation_refined_labels_auto.nii.gz`), the curve, EDV / ESV / EF and LV mass update, and
  the phase is marked ✎ in the table.

The CT is not copied into a session: it is read again from the original folder or ZIP, which must still be there.

## 3c. Batch 4D analysis

Select several studies on the Studies page (Ctrl / Shift + click) and press **Batch 4D analysis of selected**. For
each study the multiphase series with the most phases is used, every phase is segmented (GPU when available),
limited by the auto-proposed valve planes, and EDV / ESV / SV / EF and LV mass are computed. The *Batch* tab shows
each study as queued, running (phase n of m), done, partial or failed, with LV / RV EDV, ESV, EF and LV mass.
Phases already analysed are reused. Exports go to one folder per study under the batch output folder, with
`batch_summary.csv` for all studies. Double-click a finished row (or *Open selected for review*) to check the
curve and phases and correct them if needed. Headless equivalent: `--analyze <study> --all-phases --out <folder>`
(the functional series is chosen automatically unless `--series-uid` / `--series-number` is given).

**ED / ES first.** Phases are not segmented in cycle order: the phases nearest 0 %, 35 %, 90 %, 70 % and 20 % R-R
go first, then the neighbours of the current largest and smallest volumes, then the rest. EF, volumes and the
regurgitant volume therefore appear after about five phases (marked *provisional* until every phase is done) and
are refined as the remaining phases fill in. The same order is used in the viewer's 4D tab.

**Queue.** Studies can be added while the batch runs. Above the table: what is running (study, phase n/m) and the
estimated time left (median of the recent phase times × phases still to do). Select a row and use *Pause / resume*
(a running study stops; finished phases are kept and reused when it is resumed), *Cancel*, *Move up* / *Move down*.

**Progress on the study list.** The *4D analysis* column shows a bar with the % of phases segmented, coloured from
red (0 %) through amber to green (100 %), live while the batch runs or while a 4D segmentation runs in the viewer.

**Bottom tabs (for the selected study).** *Series* (thumbnails), *Functional series* (the study's multiphase
series with their 4D progress bar, LV / RV EF, regurgitant volume and fraction and LV mass; double-click opens one in
the 4D tab) and *Sessions* (saved sessions). The batch queue is for all studies, so it is not one of these tabs: it
appears below them when a batch is started, and the *Batch queue* button at the top shows or hides it.

## 4. Viewing (MPR)

Default layout: four equal quadrants, axial and sagittal on top, coronal and 3D below (*Layout* → *1 × 3 MPR* for
three large panels). The window opens maximized and always fits the screen.

| Action | Mouse / key |
|---|---|
| Scroll slices | **hold the left button and drag up/down** on the image; also **roll the wheel**, ↑/↓, PgUp/PgDn |
| Move crosshair (all views follow) | left click, or grab the crosshair centre or a line and drag |
| Rotate crosshair (double-oblique) | drag a **round handle** on a crosshair line |
| Zoom (all three MPR views together, centred on the crosshair) | **press the wheel button down, hold it and drag**: up zooms in, down zooms out |
| Pan | Ctrl + left drag (or Ctrl + wheel-button drag) |
| Window / level | right drag (horizontal = width, vertical = level) or *Window preset* |
| Reset zoom/pan · reset rotation · centre crosshair | R · O · C (or *Fit*, *Reset rotation*, *View* menu) |

Double-oblique MPR: dragging a handle in one view rotates the **other two** planes about that view's normal through
the crosshair point. The view you are dragging in does not rotate; only its crosshair lines turn. The three planes
always remain mutually orthogonal. This is how short-axis, two-, three- and four-chamber style planes are built for
checking chamber borders.

Displayed coordinates are RAS millimetres (x+ patient right, y+ anterior, z+ superior); exports also give DICOM LPS.
Orientation letters update for oblique planes (e.g. *AL*, *PR*).

## 5. Running segmentation

With *Run automatically after loading* ticked (the default), loading a series starts the chamber model, then the
vessel/appendage model if its weights are installed, then proposes the valve and ostial planes. The colour overlay
appears in the MPR views and the surfaces in the 3D view as soon as each model finishes. To run by hand:

1. Choose CPU threads (default: all but one core).
2. **Run segmentation**. The CT is written as NIfTI (geometry preserved) to a temporary run folder and the model
   runs in a separate process; progress and the log appear in the panel. Typical CPU time is several minutes.
3. When finished the masks are loaded, checked against the CT geometry (size, spacing, origin, direction) and shown.
   If the geometry differs they are resampled with nearest-neighbour interpolation and this is reported in QC.

**Cancel** stops the worker process. *File → Delete temporary segmentation runs* removes the run folders.

## 6. Reviewing masks

* Overlay source: *AI segmentation (raw)*, *Refined segmentation*, *Auxiliary vessels / appendage* or *AI + auxiliary*.
* Toggle structures (LV, RV, LA, RA, MYO, AO, PA, …), opacity, and *Outline* mode.
* The 3D panel shows a volume rendering of the CT as soon as a series loads (*HU* slider sets the threshold) and the
  segmentation surfaces once masks exist; tick *CT volume* / *Segmentation* to choose. Rotate with the left mouse
  button, zoom with the wheel; *A / L / P / S* presets. Rendering is downsampled and smoothed for display only.

## 7. Landmarks and refinement

Landmarks tab:

1. **Propose from AI masks** — mitral, tricuspid, aortic and pulmonary annular planes are fitted to the interfaces
   LA–LV, RA–RV, LV–aorta and RV–pulmonary artery. If the auxiliary model has been run, pulmonary vein ostia,
   LAA ostium and SVC/IVC junctions are proposed too. Proposals are *auto-proposed* (orange) with a heuristic
   confidence (planarity and interface size; not a calibrated probability).
2. Review each landmark: select it, **Jump to**, rotate the crosshair to look along the plane, tick *Edit points in
   views* and drag points; Shift+click adds a point; at least 3 points define the plane. The plane trace is shown
   as a dashed line in every view.
3. **Mark validated** (green). **New** creates a landmark of the chosen type for manual placement (e.g. a variant
   pulmonary vein ostium or a common trunk).
4. **Apply refinement → refined mask**. Each enabled plane removes voxels of the structures it limits on the far side
   of the plane, within a local cylinder around the annulus/ostium (1.5 × radius, 60 mm deep), then each structure
   keeps its largest connected part:
   * mitral plane limits LV, LV myocardium and LA; tricuspid limits RV and RA;
   * aortic plane limits LV; pulmonary plane limits RV;
   * pulmonary vein ostia and LAA ostium limit LA; SVC and IVC junctions limit RA.
   Optionally *subtract LAA / pulmonary vein / SVC / IVC labels* of the auxiliary model.
5. Raw AI masks are never modified; refined masks are stored and exported separately.

## 8. Quantification and QC

*D · Results* panel (hidden by default; open it from the *View* menu): volumes (mL) of LV, RV, LA, RA cavities and LV myocardium for raw and refined masks, and estimated
LV mass = LV myocardial volume × 1.05 g/mL. Volumes are voxel count × voxel volume on the original CT grid.
These are single-phase segmentation volumes; EF, EDV, ESV and stroke volume are deliberately not reported.

QC flags: empty segmentation, missing structure, geometry mismatch (resampled), volume outside a generous review
range, fragmented mask (>5 % outside the largest component), structure touching the scan edge (possible incomplete
coverage).

## 8a. Multiphase (4D) function

Tab *4D · Cardiac cycle* (right side, the first tab, raised automatically when a study has a multiphase series).
It lists every multiphase series (at least three phases).

Quickest route: select any phase of the multiphase series in the Study panel and press **Open as 4D (N phases)**.
If the phases were segmented before, the cine starts playing straight away; otherwise *Segment phases* starts.
(*Load this phase only* still opens a single phase.)

1. Choose the series and the phases: *Every 10 %* (default, faster), *All phases*, or *Add neighbours of ED / ES*
   to refine the extremes after a first pass.
2. **Segment phases**. Each phase is read, segmented with the chamber model, limited by its auto-proposed valve
   planes, and its volumes stored in the run folder; an interrupted run resumes where it stopped. Progress (phase
   n of m, model stage, device) is shown in the panel and in the status bar.
3. The curve shows LV, RV, LA and RA volume against % R-R. End-diastole and end-systole are proposed **separately
   for each ventricle** (largest / smallest volume) and can be changed in the ED / ES selectors; changed choices
   are marked *adjusted* and exported as such.
4. EDV, ESV, SV = EDV − ESV and EF = SV / EDV are shown per ventricle only when at least 5 phases spanning at
   least 60 % of R-R are analysed. Click a point on the curve, or double-click a row, to review that phase's masks
   in the MPR views.
5. **▶ Play** plays the segmentation through the cardiac cycle in the three MPR views and the 3D view
   (first use reads every segmented phase, about a few seconds per phase). The slider steps through the phases,
   the spin box sets the speed (phases per second), and the curve marks the phase shown. The cine is cropped
   to the heart; crosshair, rotation and zoom are kept while it plays. Clicking the curve while the cine is shown
   jumps to that phase; *View selected phase* opens the full phase for review and landmark editing.
6. LV mass (myocardial volume × 1.05 g/mL) is shown at LV end-diastole and averaged over the analysed phases,
   and per phase in the table (*Mass g*).
7. **Regurgitant volume** = larger minus smaller ventricular stroke volume, and **regurgitant fraction** =
   regurgitant volume / larger stroke volume (e.g. LV SV > RV SV in aortic or mitral regurgitation). Shown with
   EF when coverage is adequate, and exported. Valid only for a single regurgitant lesion without shunt, and it
   depends on the ED / ES phases chosen for each ventricle.
8. **Save video…** (viewer toolbar) records the cine as MP4 (H.264) or AVI (Motion-JPEG): choose one view
   (axial, sagittal, coronal, 3D) or all four together, the speed and the number of cycles.
9. **Save session** (viewer toolbar and 4D tab) stores the 4D analysis; it is also saved after every change.
   **Close** (toolbar, Ctrl+W) saves, unloads the study and returns to the study list.
10. **Export…** writes phase_volumes.csv, ventricular_function.csv, function_4d.xlsx and
   fourd_results.json. LV mass is in every file: per phase (*Phase volumes*), and at ED, at ES, mean and
   range (*Function*).

Headless: `CardiacCTAWorkbench-cli.exe --analyze <study> --out <folder> --series-number N --all-phases
[--phases "0,10,20"] [--device auto|gpu|cpu]`.

**Device.** *Auto* uses an NVIDIA GPU when the installation has CUDA support and falls back to the CPU if the GPU
runs out of memory. On CPU expect about 2 minutes per phase; on a GPU well under a minute.

## 9. Export

**Export results…** creates `<pseudonym>_<date>_<time>/` containing:

| File | Content |
|---|---|
| `model_output_original_<task>.nii.gz` | the model's output file, byte-identical |
| `segmentation_AI_labels.nii.gz`, `segmentation_refined_labels.nii.gz` | label maps in application codes (legend in provenance) |
| `masks_AI/*.nii.gz`, `masks_refined/*.nii.gz` | one binary mask per structure |
| `measurements.csv`, `measurements.xlsx` | volumes, LV mass, methods sheet |
| `quality_control.csv` | QC flags |
| `landmarks.json` | landmark points (LPS and RAS), planes, status, confidence |
| `provenance.json` | application/model versions, CT geometry, methods, refinement log, label legend |
| `processing_log.txt` | processing log without patient identifiers |
| `ct_HU.nii.gz` | optional CT volume (no DICOM header) |

All NIfTI files share the CT's physical geometry and open correctly in 3D Slicer, ITK-SNAP, etc.

## 10. Privacy

Processing is local. Network access happens only when you validate a licence or download weights.
TotalSegmentator's optional anonymous usage statistics are switched off by the application.

## 11. Example anonymised test workflow

1. Import a de-identified CTA folder; confirm the highlighted thin-slice gated series (e.g. 75 % phase).
2. Load; scroll through the heart in all three planes; check W/L.
3. Run *heartchambers_highres*; wait for *Segmentation loaded*.
4. Check LV/RV/LA/RA/MYO in axial, coronal and sagittal; rotate the crosshair to a 4-chamber and short-axis view.
5. Propose landmarks; validate the mitral and tricuspid planes; run the auxiliary model and propose PV/LAA/SVC/IVC
   planes; apply refinement; compare raw vs refined volumes.
6. Export and open `measurements.xlsx`.

The same analysis can be run headless:
`CardiacCTAWorkbench-cli.exe --analyze <folder> --out <folder> [--model ...] [--propose-landmarks]`.
