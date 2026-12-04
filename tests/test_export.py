import csv

import numpy as np
import SimpleITK as sitk
from openpyxl import load_workbook

from cardiac_cta.quant.export import export_results
from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES
from cardiac_cta.segmentation.result import load_model_output
from tests.helpers import ct_like


def test_export_files_and_values(tmp_path):
    ct = ct_like()
    raw = np.zeros(sitk.GetArrayViewFromImage(ct).shape, dtype=np.uint8)
    raw[5:15, 5:15, 5:15] = 3  # model value 3 = LV
    raw[20:30, 5:15, 5:15] = 1  # myocardium
    img = sitk.GetImageFromArray(raw)
    img.CopyInformation(ct)
    model_out = tmp_path / "model_output.nii.gz"
    sitk.WriteImage(img, str(model_out))
    ai = load_model_output(model_out, ct, HEARTCHAMBERS_HIGHRES, {"versions": {"totalsegmentator": "test"}})
    written = export_results(tmp_path / "out", pseudonym="S-test", ct=ct, ai=ai, processing_log="log line")
    for name in (
        "measurements.csv",
        "measurements.xlsx",
        "quality_control.csv",
        "provenance.json",
        "segmentation_AI_labels.nii.gz",
        "model_output_original_heartchambers_highres.nii.gz",
        "masks_AI/LV.nii.gz",
        "processing_log.txt",
    ):
        assert name in written and written[name].exists(), name
    rows = list(csv.DictReader(open(written["measurements.csv"], encoding="utf-8")))
    lv = next(r for r in rows if r["structure_key"] == "LV" and r["quantity"] == "volume")
    assert float(lv["value"]) == round(1000 * 0.8 * 0.8 * 1.0 / 1000, 2)
    mass = next(r for r in rows if r["quantity"] == "mass")
    assert float(mass["value"]) == round(1000 * 0.64 / 1000 * 1.05, 1)
    wb = load_workbook(written["measurements.xlsx"])
    assert {"Measurements", "Quality control", "Landmarks", "Methods"} <= set(wb.sheetnames)
    mask = sitk.ReadImage(str(written["masks_AI/LV.nii.gz"]))
    np.testing.assert_allclose(mask.GetOrigin(), ct.GetOrigin(), atol=1e-4)
    assert int(sitk.GetArrayViewFromImage(mask).sum()) == 1000
    # original model output is byte-identical
    assert written["model_output_original_heartchambers_highres.nii.gz"].read_bytes() == model_out.read_bytes()
    text = written["provenance.json"].read_text()
    assert "PHANTOM" not in text and "S-test" in text
