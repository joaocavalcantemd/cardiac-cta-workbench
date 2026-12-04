# Real-data integration test procedure (de-identified cardiac CTA)

Purpose: verify on real data that DICOM import is correct and that the **actual** AI model runs and returns masks.
Synthetic masks are never used for this test.

## A. Automated (GitHub Actions, every build)

`packaging/ci_ai_test.py` on the windows-2022 runner:
1. downloads the public 3D Slicer sample *CTACardio* (cardiac CTA, SHA256 checked);
2. writes it as a single-frame DICOM series with shuffled file order and imports it with the application reader;
   pixels and geometry must be identical to the source;
3. runs the **frozen** worker executable to download open TotalSegmentator weights and perform CPU inference
   (`ts_total_cardiac`); if the repository secret `TOTALSEG_LICENSE` is set, also `ts_heartchambers_highres`;
4. loads masks with the application loader, verifies geometry, requires non-empty expected structures, and stores
   `ai_test_report.json` in the *test-reports* artifact.

## B. Manual, on a workstation with a clinical de-identified study

1. Install from `CardiacCTAWorkbench-Setup.exe`.
2. Configure the licence and install weights (User guide §2).
3. Import the study, record the series list (statuses and reasons) and confirm the selected series.
4. Load; verify orientation letters, anatomy left/right, coordinates against the PACS viewer at 2–3 landmarks
   (e.g. LM ostium, apex) — difference should be < 1 voxel.
5. Run *heartchambers_highres*; record runtime and the processing log.
6. Inspect masks in all planes and 3D; record visual grading per structure (good / minor edits / failed).
7. Export; check that NIfTI masks overlay correctly in 3D Slicer.
8. Headless equivalent: `CardiacCTAWorkbench-cli.exe --analyze <folder> --out <results> --propose-landmarks`.
