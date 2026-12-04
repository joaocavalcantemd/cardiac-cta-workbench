# Known limitations and development roadmap

## Limitations of v0.2

* **Research prototype.** No clinical validation, no regulatory clearance.
* **Single phase only.** Multiphase series are split into phases and each can be analysed separately, but there is
  no registration, propagation, temporal consistency or functional analysis yet. No EF/EDV/ESV/SV is reported.
* **DICOM:** classic single-frame CT only. Enhanced multi-frame CT, gantry-tilted stacks and stacks with missing
  slices are detected and refused with an explanation. Mildly non-uniform spacing is linearly resampled (warning).
  Values are stored as integer HU (rounded).
* **Model conventions:** LV cavity, LV myocardium, atria etc. follow TotalSegmentator's training conventions
  (papillary muscles / trabeculations not explicitly specified). heartchambers_highres has no separate LAA or
  pulmonary vein labels; exclusion relies on landmark planes or the auxiliary open model.
* **Landmark proposal** is a geometric heuristic from mask interfaces; confidence is not calibrated. Refinement planes
  act within a local cylinder; complex anatomy (e.g. very short common trunks) may need manual landmarks.
* **CPU inference time** depends on the machine (several minutes to tens of minutes per study).
* **3D view** needs OpenGL 3.2; on systems without it the panel shows a message and the rest of the app works.
* The installer is not code-signed, so Windows SmartScreen may warn on first run.

## Roadmap

**Milestone 6 — multiphasic CTA (next):**
1. Phase grouping (done at import level) and automatic phase identification from DICOM / vendor tags.
2. Reference-phase segmentation (ED ≈ 70–80 %, ES ≈ 30–40 %) with the AI model.
3. Deformable registration (SimpleITK / Elastix B-spline) and mask propagation to all phases; AI refinement of
   propagated masks; temporal consistency checks.
4. Volume–time curves; ED/ES detection; LV and RV EDV, ESV, SV, EF; LA/RA max/min volumes and emptying fractions.
5. BSA-indexed volumes and mass (height/weight entry).
6. Batch processing (the `--analyze` CLI is the foundation).

**Models:** CardiacCTExplorer (MIT; LAA and pulmonary veins), MONAI whole-body CT bundle (Apache-2.0) as
licence-free backup, CCT-FM when weights become public. New models are added through `segmentation/models.py`.

**Editing:** brush/eraser editing of masks; per-landmark plane display in 3D.
