import numpy as np
import SimpleITK as sitk

from cardiac_cta.labels import BY_KEY
from cardiac_cta.landmarks.model import Landmark, fit_plane, load_landmarks, save_landmarks
from cardiac_cta.landmarks.refine import propose_landmarks, refine_labels
from tests.helpers import box_labels, ct_like


def test_plane_fit():
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-10, 10, 50), rng.uniform(-10, 10, 50), np.full(50, 5.0)]
    plane = fit_plane(pts)
    assert abs(abs(plane.normal[2]) - 1) < 1e-9
    assert plane.rms < 1e-9
    np.testing.assert_allclose(plane.point[2], 5.0)


def test_propose_mitral_plane_from_interface():
    ct = ct_like(spacing=(1.0, 1.0, 1.0))
    # LA on top (k 25..35) of LV (k 5..25): interface is the plane k = 24.5
    labels = sitk.GetArrayFromImage(box_labels(ct, {"LV": (5, 25, 10, 30, 10, 30), "LA": (25, 35, 12, 28, 12, 28)}))
    props = propose_landmarks(labels, ct)
    mitral = [p for p in props if p.kind == "mitral"]
    assert len(mitral) == 1
    plane = mitral[0].plane()
    assert abs(abs(plane.normal[2]) - 1) < 1e-6
    assert len(mitral[0].points_lps) >= 6
    assert mitral[0].status == "auto-proposed"
    assert 0 <= mitral[0].confidence <= 1


def test_refinement_clips_beyond_plane_and_keeps_raw():
    ct = ct_like(spacing=(1.0, 1.0, 1.0))
    labels = sitk.GetArrayFromImage(box_labels(ct, {"LV": (5, 30, 10, 30, 10, 30), "LA": (30, 38, 12, 28, 12, 28)}))
    raw = labels.copy()
    origin_z = ct.GetOrigin()[2]
    z = origin_z + 25.0  # plane at k = 25: LV voxels with k > 25 lie on the atrial side
    ring = [np.array([ct.GetOrigin()[0] + 20 + 8 * np.cos(a), ct.GetOrigin()[1] + 20 + 8 * np.sin(a), z]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    lm = Landmark(kind="mitral", points_lps=ring)
    refined, steps = refine_labels(labels, ct, [lm])
    lv = BY_KEY["LV"].code
    assert np.array_equal(labels, raw)  # input untouched
    assert (refined[26:30] == lv).sum() == 0
    assert (refined[5:26] == lv).sum() == (raw[5:26] == lv).sum()
    assert any(s.structure == "LV" and s.removed_voxels == 4 * 20 * 20 for s in steps)


def test_landmark_json_roundtrip(tmp_path):
    lm = Landmark(kind="tricuspid", points_lps=[np.array([1.0, 2, 3]), np.array([4.0, 5, 6]), np.array([7.0, 8, 10])], status="validated", confidence=0.8)
    path = tmp_path / "lm.json"
    save_landmarks(path, [lm])
    (back,) = load_landmarks(path)
    assert back.kind == "tricuspid" and back.status == "validated"
    np.testing.assert_allclose(np.array(back.points_lps), np.array(lm.points_lps))
