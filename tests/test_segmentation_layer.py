import json

import numpy as np
import pytest
import SimpleITK as sitk

from cardiac_cta.errors import GeometryError
from cardiac_cta.labels import BY_KEY
from cardiac_cta.segmentation import totalseg
from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES, MODELS, TOTAL_CARDIAC_VESSELS
from cardiac_cta.segmentation.result import load_model_output, map_model_labels
from tests.helpers import ct_like


def _model_output(ct, values: dict):
    arr = np.zeros(sitk.GetArrayViewFromImage(ct).shape, dtype=np.uint8)
    for value, sl in values.items():
        arr[sl] = value
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ct)
    return img


def test_label_mapping_heartchambers():
    raw = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
    mapped = map_model_labels(raw, HEARTCHAMBERS_HIGHRES)
    expected = [0] + [BY_KEY[k].code for k in ("MYO", "LA", "LV", "RA", "RV", "AO", "PA")]
    assert mapped.tolist() == expected


def test_upstream_class_names_match():
    from totalsegmentator.map_to_binary import class_map

    for spec in MODELS:
        upstream = class_map[spec.task]
        for value, name in spec.output_names.items():
            assert upstream[value] == name, (spec.id, value)


def test_load_output_exact_geometry(tmp_path):
    ct = ct_like()
    out = _model_output(ct, {3: (slice(5, 10), slice(5, 10), slice(5, 10))})
    path = tmp_path / "seg.nii.gz"
    sitk.WriteImage(out, str(path))
    res = load_model_output(path, ct, HEARTCHAMBERS_HIGHRES)
    assert "matches the CT exactly" in res.geometry_notes[0]
    assert res.present_keys() == ["LV"]
    assert int((res.array == BY_KEY["LV"].code).sum()) == 125


def test_load_output_resampled_label_preserving(tmp_path):
    ct = ct_like()
    coarse = sitk.Image([30, 25, 20], sitk.sitkUInt8)
    coarse.SetSpacing((1.6, 1.6, 2.0))
    coarse.SetOrigin(ct.GetOrigin())
    arr = np.zeros((20, 25, 30), dtype=np.uint8)
    arr[5:10, 5:10, 5:10] = 5
    arr[12:15, 5:10, 5:10] = 2
    c2 = sitk.GetImageFromArray(arr)
    c2.CopyInformation(coarse)
    path = tmp_path / "seg.nii.gz"
    sitk.WriteImage(c2, str(path))
    res = load_model_output(path, ct, HEARTCHAMBERS_HIGHRES)
    assert "resampled with nearest neighbour" in res.geometry_notes[0]
    values = set(np.unique(res.array).tolist())
    assert values <= {0, BY_KEY["RV"].code, BY_KEY["LA"].code}  # no interpolated label values


def test_load_output_far_away_rejected(tmp_path):
    ct = ct_like()
    far = sitk.Image([10, 10, 10], sitk.sitkUInt8)
    far.SetOrigin((5000.0, 0.0, 0.0))
    path = tmp_path / "seg.nii.gz"
    sitk.WriteImage(far, str(path))
    with pytest.raises(GeometryError):
        load_model_output(path, ct, HEARTCHAMBERS_HIGHRES)


def test_config_disables_usage_statistics(isolated_home):
    cfg = totalseg.ensure_config()
    assert cfg["send_usage_stats"] is False
    on_disk = json.loads(totalseg.config_path().read_text())
    assert on_disk["send_usage_stats"] is False
    # even if someone switches it back on
    on_disk["send_usage_stats"] = True
    totalseg.config_path().write_text(json.dumps(on_disk))
    assert totalseg.ensure_config()["send_usage_stats"] is False


def test_model_states(isolated_home):
    a = totalseg.availability(HEARTCHAMBERS_HIGHRES)
    assert a.state(HEARTCHAMBERS_HIGHRES) == totalseg.ModelState.LICENSE_UNAVAILABLE
    cfg = totalseg.ensure_config()
    cfg["license_number"] = "aca_TESTTESTTEST12"[:14] + "ABCD"
    totalseg.config_path().write_text(json.dumps(cfg))
    a = totalseg.availability(HEARTCHAMBERS_HIGHRES)
    assert a.license_ok and a.state(HEARTCHAMBERS_HIGHRES) == totalseg.ModelState.UNAVAILABLE
    for tid in HEARTCHAMBERS_HIGHRES.weight_ids:
        folder = totalseg.weight_folder(tid) / "fold_0"
        folder.mkdir(parents=True)
        (folder / "checkpoint_final.pth").write_bytes(b"0")
    assert totalseg.availability(HEARTCHAMBERS_HIGHRES).state(HEARTCHAMBERS_HIGHRES) == totalseg.ModelState.READY
    assert totalseg.availability(TOTAL_CARDIAC_VESSELS).state(TOTAL_CARDIAC_VESSELS) == totalseg.ModelState.UNAVAILABLE


def test_worker_command_is_argument_list():
    cmd = totalseg.worker_command("run", "--model", "x", "--input", "C:/path with spaces/ct.nii.gz")
    assert isinstance(cmd, list)
    assert cmd[-1] == "C:/path with spaces/ct.nii.gz"
    assert cmd[1:3] == ["-m", "cardiac_cta.worker"]


def test_worker_refuses_without_license(isolated_home, capsys):
    from cardiac_cta import worker

    code = worker.main(["run", "--model", HEARTCHAMBERS_HIGHRES.id, "--input", "x.nii.gz", "--output", "y.nii.gz"])
    assert code == worker.EXIT_LICENSE
    assert "licence" in capsys.readouterr().out.lower()


def test_worker_refuses_without_weights(isolated_home, capsys):
    from cardiac_cta import worker

    code = worker.main(["run", "--model", TOTAL_CARDIAC_VESSELS.id, "--input", "x.nii.gz", "--output", "y.nii.gz"])
    assert code == worker.EXIT_DOWNLOAD


def test_worker_bad_arguments():
    from cardiac_cta import worker

    assert worker.main(["nonsense"]) == worker.EXIT_ARGS
