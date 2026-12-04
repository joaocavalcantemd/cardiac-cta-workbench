"""Study directory, saved sessions, headless 4D batch (CLI) and the Studies page."""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from cardiac_cta import fourd, session_store
from cardiac_cta.library import Library, catalogue, fourd_status

PHASES = (0.0, 100.0, 200.0, 300.0, 400.0, 500.0)


def _studies(tmp_path):
    from cardiac_cta.synthetic import write_series

    write_series(tmp_path / "lib" / "study_a", phases=PHASES, n_slices=24, study_uid="1.2.3.100", description="TAVR func")
    write_series(tmp_path / "lib" / "study_b", n_slices=20, study_uid="1.2.3.200", description="CTA single")
    return tmp_path / "lib"


def test_catalogue_lists_studies_and_multiphase(tmp_path):
    root = _studies(tmp_path)
    lib = Library(tmp_path / "library.json")
    n, failed = catalogue(root, lib)
    assert n == 2 and not failed
    a, b = lib.studies["1.2.3.100"], lib.studies["1.2.3.200"]
    assert len(a.multiphase) == 1 and a.multiphase[0].n_phases == 6 and not b.multiphase
    assert Path(a.source_path).name == "study_a"
    assert all(Path(s.thumb_file).exists() for s in a.series)
    again = Library(tmp_path / "library.json")  # persisted
    assert set(again.studies) == {"1.2.3.100", "1.2.3.200"}
    # search never matches hidden identifiers
    name = a.patient_name.split("^")[0]
    if name:
        assert lib.filtered(name, include_ids=False) == [] or all(name.lower() in (e.study_description + e.source_path).lower()
                                                                  for e in lib.filtered(name, include_ids=False))
    assert [e.study_uid for e in lib.filtered("single")] == ["1.2.3.200"]
    far_future = date(2100, 1, 1)
    assert lib.filtered(period="week", today=far_future) == []
    # 4D status comes from the shared run folders
    st = fourd_status(a)[0]
    assert st.state == "not analysed" and st.text() == "–"
    run = fourd.run_folder(a.study_uid, a.multiphase[0].series_uid)
    for i in range(3):
        d = run / f"phase_{i:03d}"
        d.mkdir(parents=True)
        (d / "phase_result.json").write_text(json.dumps({"status": "done"}))
    st = fourd_status(a)[0]
    assert st.state == "partial" and "3/6" in st.text()


def test_single_session_roundtrip(tmp_path):
    import SimpleITK as sitk

    from cardiac_cta.dicom.loader import load_series
    from cardiac_cta.dicom.scanner import scan_path
    from cardiac_cta.landmarks.model import Landmark
    from cardiac_cta.segmentation.models import HEARTCHAMBERS_HIGHRES
    from cardiac_cta.segmentation.result import MASK_KIND_REFINED, SegmentationResult, labels_from_array
    from cardiac_cta.session import Session

    root = _studies(tmp_path)
    info = next(s for s in scan_path(root / "study_b") if s.is_loadable)
    ct = load_series(info)
    sess = Session()
    sess.set_ct(ct)
    arr = np.zeros(sitk.GetArrayViewFromImage(ct.image).shape, np.uint8)
    arr[8:12, 20:40, 20:40] = 1  # LV
    arr[8:12, 10:20, 20:40] = 5  # MYO code? use whatever the label table says below
    from cardiac_cta.labels import BY_KEY

    arr[arr == 5] = BY_KEY["MYO"].code
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ct.image)
    sess.ai = SegmentationResult(img, HEARTCHAMBERS_HIGHRES, "ai", None)
    ref = arr.copy()
    ref[8, 20:40, 20:40] = 0
    sess.refined = labels_from_array(ref, ct.image, sess.ai, MASK_KIND_REFINED)
    sess.landmarks = [Landmark("aortic", [np.array([0.0, 0, 0]), np.array([5.0, 0, 0]), np.array([0, 5.0, 0])])]
    rec = session_store.save_single(sess, info, root / "study_b", overlay="Refined segmentation", edited=True)
    assert rec.summary["lv_mass_g"] > 0 and rec.summary["volumes_ml"]["LV"] < rec.summary["volumes_ai_ml"]["LV"]
    [listed] = session_store.sessions_for_study(info.study_uid)
    assert listed.id == rec.id and listed.edited
    data = session_store.load_single(listed, ct.image)
    assert np.array_equal(sitk.GetArrayFromImage(data["refined"].labels), ref)
    assert np.array_equal(sitk.GetArrayFromImage(data["ai"].labels), arr)
    assert data["landmarks"][0].kind == "aortic" and len(data["landmarks"][0].points_lps) == 3


def test_fourd_export_has_lv_mass(tmp_path):
    phases = [fourd.PhaseResult(f"{p}%", p, "done", volumes={"LV": v, "RV": v, "MYO": 140.0}, lv_mass_g=m)
              for p, v, m in ((0, 150, 147.0), (20, 90, 150.0), (40, 70, 151.0), (60, 100, 149.0), (80, 140, 148.0))]
    fns = {k: fourd.ventricular_function(phases, k) for k in fourd.VENTRICLES}
    written = fourd.save_fourd(tmp_path, phases, fns, {})
    rows = (tmp_path / "ventricular_function.csv").read_text().splitlines()
    assert "LV_mass_at_ED_g" in rows[0] and "147.0" in rows[1] and "LV_mass_mean_g" in rows[0]
    assert "regurgitant_volume_ml" in rows[0] and "regurgitant_fraction_percent" in rows[0]
    assert json.loads(written["fourd_results.json"].read_text())["lv_mass_g"]["at_ed"] == 147.0
    s = fourd.function_summary(phases, fns)
    assert s["LV"]["EF"] == pytest.approx(100 * 80 / 150, abs=0.1) and s["LV_mass_g"]["mean"] == 149.0


def test_cli_batch_finds_functional_series_and_saves_session(tmp_path, capsys, monkeypatch):
    from cardiac_cta import cli
    from cardiac_cta.segmentation import totalseg

    fake = str(Path(__file__).with_name("fake_worker.py"))
    monkeypatch.setattr(totalseg, "worker_command", lambda *a: [sys.executable, fake, *a])
    root = _studies(tmp_path)
    code = cli.main(["--analyze", str(root / "study_a"), "--all-phases", "--out", str(tmp_path / "out")])
    assert code == 0
    events = [json.loads(line[8:]) for line in capsys.readouterr().out.splitlines() if line.startswith("@@BATCH ")]
    assert events[0]["event"] == "series" and events[0]["n_phases"] == 6
    assert sum(e.get("status") == "done" for e in events if e["event"] == "phase") == 6
    starts = [e["i"] for e in events if e["event"] == "phase_start"]
    assert sorted(starts) == list(range(6))  # no % R-R labels here: plain order (ED / ES first is in test_fourd)
    assert any(e["event"] == "function" and e.get("provisional") for e in events)  # early EF before all phases
    fn = events[-1]
    assert fn["event"] == "function" and fn["summary"]["LV"]["EF"] > 0 and "LV_mass_g" in fn["summary"]
    [rec] = session_store.sessions_for_study("1.2.3.100")
    assert rec.kind == "4d" and rec.summary["n_done"] == 6
    assert (tmp_path / "out" / "function_4d.xlsx").exists()
    # with no multiphase series the CLI says so
    assert cli.main(["--analyze", str(root / "study_b"), "--all-phases", "--out", str(tmp_path / "o2")]) == 2


def test_studies_page_batch_and_reopen(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QEventLoop, QThreadPool, QTimer

    from cardiac_cta.segmentation import totalseg
    from cardiac_cta.ui.main_window import MainWindow

    class Ready:
        license_masked = "****"
        weights_missing: tuple = ()

        def state(self, spec):
            return totalseg.ModelState.READY

    monkeypatch.setattr(totalseg, "availability", lambda spec: Ready())
    fake_cli = str(Path(__file__).with_name("fake_cli.py"))
    monkeypatch.setattr(totalseg, "cli_command", lambda *a: [sys.executable, fake_cli, *a])
    root = _studies(tmp_path)
    win = MainWindow()
    win.auto_run_check.setChecked(False)
    win.settings.setValue("batch_dir", str(tmp_path / "batch"))
    win.show_page("studies")
    page = win.studies
    lib = Library()
    catalogue(root, lib)
    page.library = lib
    page.refresh()
    assert page.table.rowCount() == 2
    assert page.table.item(0, 1).text() == "hidden"  # identifiers hidden by default
    page.table.clearSelection()
    for r, e in enumerate(page.entries):
        page.table.selectRow(r) if e.multiphase else None
    assert [e.study_uid for e in page.selected_entries()] == ["1.2.3.100"]
    page.batch_selected()
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: not page.batch.is_running() and page.batch.jobs[0]["status"] != "queued" and loop.quit())
    timer.start(200)
    QTimer.singleShot(180_000, loop.quit)
    loop.exec()
    job = page.batch.jobs[0]
    assert job["status"] == "done", job["message"]
    assert job["summary"]["LV"]["EF"] > 0
    assert (tmp_path / "batch" / "batch_summary.csv").exists()
    page.refresh()
    col = page.table.horizontalHeaderItem(12).text()
    row = next(r for r, e in enumerate(page.entries) if e.multiphase)
    assert col == "4D analysis" and page.table.item(row, 12).text().startswith("Done")
    # open the batch result for review: viewer page, 4D tab, saved phases loaded (nothing re-segmented)
    page.batch.open_row(0)
    timer.timeout.disconnect()
    timer.timeout.connect(lambda: win.fourd.phases and all(p.status == "done" for p in win.fourd.phases) and loop.quit())
    QTimer.singleShot(60_000, loop.quit)
    loop.exec()
    QThreadPool.globalInstance().waitForDone(20_000)
    assert win.pages.currentWidget() is win.viewer_page
    assert len(win.fourd.phases) == 6 and all(p.status == "done" for p in win.fourd.phases)
    assert not win.fourd.is_running()
    # ED / ES choice is kept in the 4D session
    ed, es = win.fourd.ed_es["LV"]
    es.setCurrentIndex(es.findData(2))
    win.fourd._ed_es_chosen("LV")
    saved = session_store.load_fourd(win.fourd.out_dir)
    assert saved["manual_ed_es"]["LV"][1] == 2
    win.fourd._series_changed()
    assert win.fourd.functions["LV"].es_index == 2 and win.fourd.functions["LV"].adjusted
    win.fourd.stop_cine()
    win.close()


def test_only_ct_studies_listed_and_remove(tmp_path):
    from cardiac_cta.dicom.scanner import scan_path

    root = _studies(tmp_path)
    lib = Library(tmp_path / "library.json")
    series = scan_path(root / "study_b")
    for s in series:
        s.modality = "MR"
    assert lib.add_series(series, root / "study_b") == [] and not lib.studies
    catalogue(root, lib)
    assert len(lib.studies) == 2
    lib.studies["1.2.3.200"].modalities = "MR"
    lib.save()
    assert lib.purge_non_ct() == 1 and set(Library(tmp_path / "library.json").studies) == {"1.2.3.100"}
    assert lib.remove(["1.2.3.100"]) == 1 and not Library(tmp_path / "library.json").studies
    assert (root / "study_a").exists()  # files are untouched


def test_progress_colour_and_queue_controls(qapp, tmp_path):
    from cardiac_cta.ui.library_page import progress_color
    from cardiac_cta.ui.main_window import MainWindow

    red, mid, green = progress_color(0), progress_color(0.5), progress_color(1)
    assert red.red() > red.green() and green.green() > green.red() and mid.red() > 100 and mid.green() > 100
    win = MainWindow()
    page = win.studies
    root = _studies(tmp_path)
    lib = Library()
    catalogue(root, lib)
    page.library = lib
    page.refresh()
    b = page.batch
    entry = next(e for e in page.entries if e.multiphase)
    for k in range(3):
        b.jobs.append({"study_uid": f"u{k}", "entry": entry, "series_uid": None, "status": "queued", "series": f"s{k}",
                       "n": 10, "done": k, "summary": {}, "t0": None, "seconds": None, "message": ""})
    b._render()
    assert "3 studies in the queue" in b.queue_label.text()
    assert b.eta_seconds() == (10 + 9 + 8) * 55.0
    b.table.selectRow(2)
    b.move_selected(-1)
    assert [j["series"] for j in b.jobs] == ["s0", "s2", "s1"]
    b.table.selectRow(0)
    b.cancel_selected()
    assert b.jobs[0]["status"] == "cancelled"
    b.table.selectRow(1)
    b.pause_selected()
    assert b.jobs[1]["status"] == "paused"
    # live % bar on the study list for a study in the batch
    b.jobs[2].update(study_uid=entry.study_uid, done=5)
    page.update_progress(entry.study_uid)
    row = page.entries.index(entry)
    from PySide6.QtCore import Qt

    assert page.table.item(row, 12).data(Qt.UserRole) == 50.0
    assert page.table.item(row, 12).text().startswith("queued")
    win.close()


def test_functional_tab_and_live_viewer_progress(qapp, tmp_path):
    from PySide6.QtCore import Qt

    from cardiac_cta.ui.library_page import FUNC_COLUMNS, STUDY_COLUMNS
    from cardiac_cta.ui.main_window import MainWindow

    win = MainWindow()
    page = win.studies
    assert "Sessions" not in STUDY_COLUMNS  # sessions are a tab only
    assert [page.tabs.tabText(i).split(" (")[0] for i in range(page.tabs.count())] == \
        ["Series", "Functional series", "Sessions"]  # batch is not a per-study tab
    assert page.batch_box.isHidden()
    lib = Library()
    catalogue(_studies(tmp_path), lib)
    page.library = lib
    page.refresh()
    entry = next(e for e in page.entries if e.multiphase)
    page.select_study(next(e for e in page.entries if not e.multiphase).study_uid)
    assert page.func_table.rowCount() == 0  # only the selected study's functional series
    page.select_study(entry.study_uid)
    assert page.func_table.rowCount() == len(entry.multiphase) == 1
    col = FUNC_COLUMNS.index("4D analysis")
    assert page.func_table.item(0, col).text() == "not analysed"
    row = page.entries.index(entry)
    assert page.table.item(row, STUDY_COLUMNS.index("4D analysis")).text() == "–"
    # a 4D segmentation running in the viewer shows live on both lists
    live = {"study_uid": entry.study_uid, "series_uid": entry.multiphase[0].series_uid, "done": 3, "n": 6,
            "running": True, "label": "40%"}
    win.fourd.live_progress = lambda: live
    win.fourd.progressChanged.emit(entry.study_uid)
    item = page.table.item(row, STUDY_COLUMNS.index("4D analysis"))
    assert item.data(Qt.UserRole) == 50.0 and item.text().startswith("segmenting in viewer")
    assert page.func_table.item(0, col).data(Qt.UserRole) == 50.0
    win.close()
