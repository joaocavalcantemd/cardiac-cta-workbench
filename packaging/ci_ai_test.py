"""CI real-data and real-AI test, run on the Windows runner after the build.

1. Downloads a public de-identified cardiac CTA volume (3D Slicer sample "CTACardio") and verifies its SHA256.
2. Writes it as a classic single-frame DICOM series (real pixels, generated headers), imports it with the
   application's DICOM reader and checks voxel values and patient geometry against the source volume.
3. Runs the *frozen* worker executable: downloads the open TotalSegmentator weights and runs actual CPU
   inference (model ts_total_cardiac: heart, aorta, LAA, pulmonary veins, SVC, IVC).
4. If TOTALSEG_LICENSE is set (repository secret), also runs heartchambers_highres.
5. Loads the masks with the application's loader, verifies geometry, and writes a JSON report.

No synthetic masks are used for any AI assertion.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CTA_URL = "https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/3b0d4eb1a7d8ebb0c5a89cc0504640f76a030b4e869e33ff34c564c3d3b88ad2"
CTA_SHA256 = "3b0d4eb1a7d8ebb0c5a89cc0504640f76a030b4e869e33ff34c564c3d3b88ad2"


def download(dest: Path) -> Path:
    if not dest.exists():
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(CTA_URL, dest)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"download attempt {attempt + 1} failed: {exc}")
                time.sleep(5 * (attempt + 1))
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != CTA_SHA256:
        raise SystemExit(f"SHA256 mismatch for CTA sample: {digest}")
    return dest


def write_dicom_series(image: sitk.Image, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    arr = sitk.GetArrayFromImage(image).astype(np.int32)
    direction = np.array(image.GetDirection()).reshape(3, 3)
    spacing = image.GetSpacing()
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    order = np.random.default_rng(0).permutation(arr.shape[0])
    for k in order:
        ipp = image.TransformIndexToPhysicalPoint((0, 0, int(k)))
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        path = folder / f"{meta.MediaStorageSOPInstanceUID}.dcm"
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality = "CT"
        ds.PatientName, ds.PatientID = "ANON", "ANON"
        ds.SeriesDescription = "CTACardio public sample"
        ds.SeriesNumber, ds.InstanceNumber = 2, int(k) + 1
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImagePositionPatient = [f"{v:.6f}" for v in ipp]
        ds.ImageOrientationPatient = [f"{v:.6f}" for v in (*direction[:, 0], *direction[:, 1])]
        ds.PixelSpacing = [f"{spacing[1]:.6f}", f"{spacing[0]:.6f}"]
        ds.SliceThickness = f"{spacing[2]:.6f}"
        ds.Rows, ds.Columns = arr.shape[1], arr.shape[2]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = "1", "-1024"
        ds.PixelData = np.clip(arr[k] + 1024, 0, 65535).astype(np.uint16).tobytes()
        ds.save_as(path, enforce_file_format=True)


def run(cmd: list[str], env: dict, log: Path) -> tuple[int, str]:
    print("RUN", " ".join(cmd[:4]), "...", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = proc.stdout + "\n" + proc.stderr
    log.write_text(out, encoding="utf-8")
    print(out[-3000:])
    print(f"exit {proc.returncode} after {time.time() - t0:.0f} s", flush=True)
    return proc.returncode, out


def main() -> int:
    exe = Path(sys.argv[1])  # path to CardiacCTAWorkbench-cli.exe
    work = Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    report: dict = {"executable": str(exe)}
    from cardiac_cta.dicom.loader import load_series
    from cardiac_cta.dicom.scanner import default_series, scan_path
    from cardiac_cta.quant.volumes import compute_measurements
    from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES, TOTAL_CARDIAC_VESSELS
    from cardiac_cta.segmentation.result import load_model_output

    src = sitk.ReadImage(str(download(work / "CTA-cardio.nrrd")))
    src = sitk.Cast(src, sitk.sitkInt16)
    write_dicom_series(src, work / "dicom")
    series = default_series(scan_path(work / "dicom"))
    vol = load_series(series)
    same_pixels = bool(np.array_equal(sitk.GetArrayViewFromImage(vol.image), np.clip(sitk.GetArrayViewFromImage(src), -1024, None)))
    geom_ok = bool(
        np.allclose(vol.image.GetOrigin(), src.GetOrigin(), atol=1e-3)
        and np.allclose(vol.image.GetSpacing(), src.GetSpacing(), atol=1e-4)
        and np.allclose(vol.image.GetDirection(), src.GetDirection(), atol=1e-5)
    )
    report["dicom_import"] = {"size": list(vol.image.GetSize()), "pixels_identical": same_pixels, "geometry_identical": geom_ok}
    ct_path = work / "ct.nii.gz"
    sitk.WriteImage(vol.image, str(ct_path))

    env = dict(os.environ)
    env["CARDIAC_CTA_HOME"] = str(work / "apphome")
    models = [TOTAL_CARDIAC_VESSELS]
    license_key = os.environ.get("TOTALSEG_LICENSE", "").strip()
    if license_key:
        code, _ = run([str(exe), "--worker", "set-license", "--key", license_key], env, work / "license.log")
        report["license_set_exit"] = code
        if code == 0:
            models.append(HEARTCHAMBERS_HIGHRES)
    ok = same_pixels and geom_ok
    for spec in models:
        entry: dict = {}
        code, _ = run([str(exe), "--worker", "download", "--model", spec.id], env, work / f"download_{spec.id}.log")
        entry["download_exit"] = code
        out = work / f"seg_{spec.id}.nii.gz"
        if code == 0:
            t0 = time.time()
            code, text = run(
                [str(exe), "--worker", "run", "--model", spec.id, "--input", str(ct_path), "--output", str(out), "--threads", "4"],
                env,
                work / f"run_{spec.id}.log",
            )
            entry["run_exit"] = code
            entry["seconds"] = round(time.time() - t0, 1)
        if out.exists():
            res = load_model_output(out, vol.image, spec)
            entry["geometry"] = res.geometry_notes
            entry["volumes_ml"] = {m.key: round(m.volume_ml, 1) for m in compute_measurements(res.labels, tuple(dict.fromkeys(spec.label_map.values())))}
            entry["structures_found"] = res.present_keys()
            entry["passed"] = all(entry["volumes_ml"].get(k, 0) > 1.0 for k in spec.expected_keys)
        else:
            entry["passed"] = False
        ok = ok and entry["passed"]
        report[spec.id] = entry
    (work / "ai_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
