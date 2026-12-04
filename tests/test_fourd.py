import math
"""Multiphase (4D) logic: phase grouping, ED/ES selection, function and coverage rules."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cardiac_cta import fourd


def _cycle(n=10, edv=150.0, esv=60.0, es_at=3, shift=0.0):
    """Smooth synthetic volume curve with the minimum at index es_at."""
    pct = [100.0 * i / n for i in range(n)]
    vols = []
    for i in range(n):
        phase = 2 * np.pi * ((i - es_at) / n)
        vols.append(esv + (edv - esv) * (1 - np.cos(phase)) / 2 + shift)
    return pct, vols


def _phases(n=10, lv_es=3, rv_es=4):
    pct, lv = _cycle(n, 150, 60, lv_es)
    _, rv = _cycle(n, 170, 80, rv_es)
    out = []
    for i in range(n):
        out.append(fourd.PhaseResult(label=f"{pct[i]:g}% R-R", percent=pct[i], status="done",
                                     volumes={"LV": lv[i], "RV": rv[i], "LA": 80.0, "RA": 70.0, "MYO": 140.0}))
    return out


def test_ed_es_picked_per_ventricle_and_function():
    ph = _phases(lv_es=3, rv_es=4)
    lv = fourd.ventricular_function(ph, "LV")
    rv = fourd.ventricular_function(ph, "RV")
    assert lv.es_index == 3 and rv.es_index == 4  # different ES phase for each ventricle
    assert lv.ed_index == 8 and rv.ed_index == 9
    assert lv.edv == pytest.approx(150.0) and lv.esv == pytest.approx(60.0)
    assert lv.sv == pytest.approx(90.0) and lv.ef == pytest.approx(60.0)
    assert rv.ef == pytest.approx(100 * 90 / 170)
    assert not lv.adjusted


def test_regurgitant_volume_and_fraction():
    fns = {"LV": fourd.VentricleFunction("LV", sv=119.0), "RV": fourd.VentricleFunction("RV", sv=74.0)}
    r = fourd.regurgitation(fns)
    assert r["larger"] == "LV" and r["volume_ml"] == 45.0 and r["fraction_percent"] == pytest.approx(37.8, abs=0.1)
    fns["RV"].sv = 130.0
    assert fourd.regurgitation(fns)["larger"] == "RV"
    fns["RV"].sv = None
    assert fourd.regurgitation(fns) is None


def test_user_adjusted_phases_are_used_and_flagged():
    ph = _phases()
    f = fourd.ventricular_function(ph, "LV", ed=0, es=2)
    assert f.ed_index == 0 and f.es_index == 2 and f.adjusted
    assert f.edv == pytest.approx(ph[0].volumes["LV"]) and f.esv == pytest.approx(ph[2].volumes["LV"])


def test_no_function_without_cycle_coverage():
    ph = _phases()
    for p in ph[4:]:
        p.status = "pending"  # only 0..30 % analysed
    ok, why = fourd.coverage_check(ph)
    assert not ok and "phase" in why
    f = fourd.ventricular_function(ph, "LV")
    assert f.ef is None and f.edv is None  # ED/ES indices may be proposed, but no EF
    single = [fourd.PhaseResult(label="75% R-R", percent=75.0, status="done", volumes={"LV": 120.0})]
    assert fourd.ventricular_function(single, "LV").ef is None  # never from one phase


def test_narrow_span_is_rejected():
    ph = [fourd.PhaseResult(label=f"{p}%", percent=float(p), status="done", volumes={"LV": 100.0 + p})
          for p in (30, 35, 40, 45, 50, 55)]
    ok, why = fourd.coverage_check(ph)
    assert not ok and "span" in why


def test_grouping_and_default_selection():
    def info(uid, label, loadable=True):
        return SimpleNamespace(series_uid=uid, phase_label=label, is_loadable=loadable, series_number=12)

    series = [info("A", f"{p}% R-R") for p in (95, 0, 5, 10, 50, 20, 30, 40, 60, 70, 80, 90)]
    series += [info("B", None), info("C", "10% R-R"), info("C", "20% R-R")]
    groups = fourd.multiphase_groups(series)
    assert list(groups) == ["A"]
    pct = [fourd.phase_percent(s.phase_label) for s in groups["A"]]
    assert pct == sorted(pct) and pct[0] == 0.0
    sel = fourd.default_phase_selection(pct)
    assert [pct[i] for i in sel] == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    # ED at 0 % (wraps around to 95 %), ES at 30 %: the unanalysed neighbours of 0 % are 95 % and 5 %
    extra = fourd.neighbours_of_extremes(pct, sel, {sel[0]: 150.0, sel[3]: 50.0})
    assert {pct[i] for i in extra} == {95.0, 5.0}


def test_save_and_reload(tmp_path):
    ph = _phases()
    fns = {k: fourd.ventricular_function(ph, k) for k in fourd.VENTRICLES}
    written = fourd.save_fourd(tmp_path, ph, fns, {"series": "test"})
    assert {"phase_volumes.csv", "ventricular_function.csv", "function_4d.xlsx", "fourd_results.json"} <= set(written)
    data = json.loads((tmp_path / "fourd_results.json").read_text())
    assert data["coverage_ok"] and data["function"]["LV"]["ef"] == pytest.approx(60.0)
    loaded, _ = fourd.load_fourd(tmp_path / "fourd_results.json")
    assert len(loaded) == len(ph) and loaded[3].volumes["LV"] == pytest.approx(ph[3].volumes["LV"])


def test_postprocess_phase_refines_with_annulus_planes(tmp_path):
    """A phantom LV/LA/AO label image written as model output goes through the same path as a real phase."""
    import SimpleITK as sitk

    from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES

    n = 48
    ct = sitk.Image(n, n, n, sitk.sitkInt16)
    ct.SetSpacing((1.5, 1.5, 1.5))
    z, y, x = np.mgrid[:n, :n, :n]
    model = np.zeros((n, n, n), np.uint8)
    inv = {v: k for k, v in HEARTCHAMBERS_HIGHRES.label_map.items()}
    model[(x - 24) ** 2 + (y - 24) ** 2 + (z - 16) ** 2 < 100] = inv["LV"]
    model[(x - 24) ** 2 + (y - 24) ** 2 + (z - 31) ** 2 < 49] = inv["LA"]
    out = sitk.GetImageFromArray(model)
    out.CopyInformation(ct)
    path = tmp_path / "model_output.nii.gz"
    sitk.WriteImage(out, str(path))
    ai, refined, landmarks, steps = fourd.postprocess_phase(path, ct, HEARTCHAMBERS_HIGHRES)
    pr = fourd.fill_phase_result(fourd.PhaseResult(label="40% R-R", percent=40.0), ai, refined, landmarks)
    assert pr.status == "done"
    assert any(lm.kind == "mitral" for lm in landmarks)
    assert pr.volumes["LV"] <= pr.volumes_raw["LV"] and pr.volumes["LV"] > 0


def test_build_cine_crops_to_heart_and_aligns_phases(tmp_path):
    import SimpleITK as sitk

    from cardiac_cta.cine import build_cine, heart_box

    lab = np.zeros((20, 30, 40), np.uint8)
    lab[8:12, 10:20, 15:25] = 1
    box = heart_box(lab, (1.0, 1.0, 2.0), margin_mm=4)
    assert box == (slice(6, 14), slice(6, 24), slice(11, 29))
    items = []
    cts = {}
    for n in range(3):
        ct = sitk.GetImageFromArray(np.full((20, 30, 40), 100 * n, np.int16))
        ct.SetSpacing((1.0, 1.0, 2.0))
        ct.SetOrigin((-20.0, -15.0, 0.0))
        l = sitk.GetImageFromArray(np.roll(lab, n, axis=2))
        l.CopyInformation(ct)
        d = tmp_path / f"p{n}"
        d.mkdir()
        sitk.WriteImage(l, str(d / "segmentation_refined_labels.nii.gz"))
        cts[n] = ct
        items.append((n, f"{n * 10}%", n, d))
    seen = []
    c = build_cine(items, lambda info: cts[info], margin_mm=4, progress=lambda a, b: seen.append((a, b)))
    assert len(c.frames) == 3 and seen[-1] == (3, 3)
    assert c.grid.size == (18, 18, 8)
    assert np.allclose(c.grid.origin, (-20 + 11, -15 + 6, 0 + 2 * 6))
    assert all(f.ct.shape == f.labels.shape == (8, 18, 18) for f in c.frames)
    assert c.frames[2].ct[0, 0, 0] == 200 and c.frames[2].labels.sum() == c.frames[0].labels.sum()
    # heart filling the whole field of view (nothing to crop): frames must own their memory, not view SimpleITK's
    full = build_cine(items, lambda info: cts[info], margin_mm=500)
    assert full.grid.size == (40, 30, 20)
    for f in full.frames:
        assert f.ct.flags.owndata and f.labels.flags.owndata
    import gc

    gc.collect()
    assert int(full.frames[1].ct.sum()) == 100 * full.frames[1].ct.size


def test_fourd_panel_runs_all_phases_with_stub_worker(qapp, tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from PySide6.QtCore import QEventLoop, QThreadPool, QTimer

    from cardiac_cta.dicom.scanner import scan_path
    from cardiac_cta.segmentation import totalseg
    from cardiac_cta.synthetic import write_series
    from cardiac_cta.ui.main_window import MainWindow

    write_series(tmp_path / "mp", phases=tuple(float(t) for t in (0, 100, 200, 300, 400, 500)), n_slices=24)
    series = scan_path(tmp_path / "mp")

    class Ready:
        license_masked = "****"
        weights_missing: tuple = ()

        def state(self, spec):
            return totalseg.ModelState.READY

    fake = str(Path(__file__).with_name("fake_worker.py"))
    monkeypatch.setattr(totalseg, "availability", lambda spec: Ready())
    monkeypatch.setattr(totalseg, "worker_command", lambda *a: [sys.executable, fake, *a])
    win = MainWindow()
    win.auto_run_check.setChecked(False)
    win.fourd.set_series(series)
    assert win.fourd.series_combo.count() == 1 and len(win.fourd.phases) == 6
    win.fourd.selection_combo.setCurrentIndex(win.fourd.selection_combo.findData("all"))
    win.fourd.start()
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: (not win.fourd.is_running() and win.fourd.run_button.isEnabled()) and loop.quit())
    timer.start(100)
    QTimer.singleShot(120_000, loop.quit)
    loop.exec()
    QThreadPool.globalInstance().waitForDone(10_000)
    assert [p.status for p in win.fourd.phases] == ["done"] * 6, [p.message for p in win.fourd.phases]
    lv = win.fourd.functions["LV"]
    rv = win.fourd.functions["RV"]
    assert lv.ed_index == 0 and lv.es_index == 3
    assert rv.es_index != lv.es_index  # each ventricle has its own ES
    assert lv.ef is not None and 0 < lv.ef < 100
    assert "EF" in win.fourd.function_label.text()
    # user adjusts LV ES to phase 2: values follow and are flagged
    ed, es = win.fourd.ed_es["LV"]
    es.setCurrentIndex(es.findData(2))
    win.fourd._ed_es_chosen("LV")
    assert win.fourd.functions["LV"].es_index == 2 and win.fourd.functions["LV"].adjusted
    img = win.fourd.curve.grab().toImage()
    assert not img.isNull()
    # results survive a restart of the panel (resume from the run folder)
    win.fourd._series_changed()
    assert all(p.status == "done" for p in win.fourd.phases)

    # cine: Play prepares all phases on one cropped grid and steps through them, keeping the crosshair
    panel = win.fourd
    assert panel.play_button.isEnabled()
    panel.toggle_play()
    loop = QEventLoop()
    timer.timeout.disconnect()
    timer.timeout.connect(lambda: panel.cine is not None and loop.quit())
    QTimer.singleShot(60_000, loop.quit)
    loop.exec()
    assert panel.cine is not None and len(panel.cine.frames) == 6
    assert panel.cine_timer.isActive() and panel.play_button.text().endswith("Pause")
    state = win.state
    assert state.grid is panel.cine.grid and state.labels is not None
    assert state.labels.shape == state.volume.shape
    assert state.label_at_cursor() == 1  # the cine opens with the crosshair in the LV, not at the volume edge
    cursor = np.array(state.cursor_lps)
    state.set_zoom(2.0)
    lv_voxels = []
    for pos in range(6):
        panel.show_cine_frame(pos)
        assert panel.curve.current == panel.cine.frames[pos].index
        lv_voxels.append(int(np.count_nonzero(state.labels == 1)))
        assert np.allclose(state.cursor_lps, cursor) and state.zoom == 2.0
    assert lv_voxels[0] > lv_voxels[3]  # the LV shrinks towards ES in the stand-in worker
    import time as _time

    panel._play_t0, panel._play_pos0 = _time.monotonic() - 2.5 / panel.fps_spin.value(), 5
    panel._cine_tick()
    assert panel._cine_pos == 1  # follows the clock (skips frames when drawing is slow) and wraps around
    panel.toggle_play()  # pause
    assert not panel.cine_timer.isActive() and panel.play_button.text().endswith("Play")
    panel._curve_clicked(4)  # while the cine is shown, clicking the curve jumps to that frame
    assert panel._cine_pos == 4 and panel.frame_slider.value() == 4
    # cine video of all four quadrants and of one view, MP4 and AVI
    import imageio_ffmpeg

    from cardiac_cta.ui.video_export import export_cine_video, grab_quadrants, grab_widget

    win.resize(1200, 800)
    win.show()
    widgets = [*win.views.values(), win.view3d]
    mp4 = tmp_path / "all.mp4"
    n = export_cine_video(panel, mp4, lambda: grab_quadrants(win.view_grid_host, widgets), 8.0, win, cycles=2)
    assert n == 12 and imageio_ffmpeg.count_frames_and_secs(str(mp4))[0] == 12
    avi = tmp_path / "axial.avi"
    assert export_cine_video(panel, avi, lambda: grab_widget(win.views["axial"]), 8.0, win) >= 6
    assert avi.stat().st_size > 1000
    from cardiac_cta.ui.video_export import is_blank

    assert not is_blank(grab_quadrants(win.view_grid_host, widgets))
    # Study panel: a phase of the multiphase series offers "Open as 4D"
    win._scan_done(series)
    assert not win.fourd_dock.isHidden()
    assert win.seg_dock in win.tabifiedDockWidgets(win.fourd_dock)  # tabs sharing the right column, not split
    assert win.results_dock.isHidden()  # per-structure Results are hidden by default (View menu)
    win.series_table.selectRow(2)
    assert win.open4d_button.isVisibleTo(win) and "6 phases" in win.open4d_button.text()
    assert win.load_button.text() == "Load this phase only"
    win.open_selected_as_4d()  # all phases saved: goes straight to playing (after preparing the cine again)
    loop = QEventLoop()
    QTimer.singleShot(60_000, loop.quit)
    timer.start(100)
    loop.exec()
    assert panel.cine_timer.isActive()
    # Close study: saved, unloaded, back on the study list
    win.close_study()
    assert win.state.volume is None and win.state.labels is None and panel.cine is None
    assert not panel.phases and not win.series and win.session.ct is None
    assert win.pages.currentWidget() is win.studies_scroll and not panel.cine_timer.isActive()
    for v in win.views.values():
        assert not v.grab().isNull()  # placeholders paint without a volume
    win.close()


def test_next_phase_does_ed_es_first():
    from cardiac_cta import fourd

    percents = [float(p) for p in range(0, 100, 5)]  # 20 phases
    todo = list(range(20))
    order, vols = [], {}
    while todo:
        i = fourd.next_phase(percents, todo, vols)
        order.append(i)
        todo.remove(i)
        lv = 150 - 60 * math.sin(math.pi * percents[i] / 70) if percents[i] <= 70 else 150
        vols[i] = {"LV": lv, "RV": lv * 1.1}
    assert [percents[i] for i in order[:5]] == [0, 35, 90, 70, 20]
    assert sorted(order) == list(range(20))
    # without % R-R labels: plain order
    assert fourd.next_phase([None, None, None], [1, 2], {}) == 1
