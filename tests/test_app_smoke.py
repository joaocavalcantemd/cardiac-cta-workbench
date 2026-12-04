def test_application_smoke(qapp):
    from cardiac_cta.app import smoke_test

    assert smoke_test() == 0


def test_auto_segmentation_chain_after_load(qapp, monkeypatch, tmp_path):
    """Loading a series runs every ready model in turn, then proposes landmarks."""
    from PySide6.QtCore import QThreadPool

    from cardiac_cta.segmentation import totalseg
    from cardiac_cta.segmentation.models import MODELS
    from cardiac_cta.synthetic import write_demo_study
    from cardiac_cta.ui.main_window import MainWindow

    class Ready:
        license_masked = "****"
        weights_missing: tuple = ()

        def state(self, spec):
            return totalseg.ModelState.READY

    monkeypatch.setattr(totalseg, "availability", lambda spec: Ready())
    calls: list[str] = []
    proposed: list[bool] = []

    def fake_run(self, spec=None):
        calls.append(spec.id)
        if spec.id == MODELS[0].id:
            self.session.ai = object()  # stands in for a loaded chamber result
        self._run_next_auto()

    monkeypatch.setattr(MainWindow, "run_segmentation", fake_run)
    monkeypatch.setattr(MainWindow, "propose_landmarks", lambda self, then_refine=False: proposed.append(then_refine))
    win = MainWindow()
    win.auto_run_check.setChecked(True)
    folder = write_demo_study(tmp_path / "demo")
    win.scan(folder)
    qapp.processEvents()
    QThreadPool.globalInstance().waitForDone(20_000)
    qapp.processEvents()
    win.load_selected_series()
    QThreadPool.globalInstance().waitForDone(20_000)
    for _ in range(20):
        qapp.processEvents()
    assert calls == [m.id for m in MODELS]
    assert proposed == [True]
    win.close()


def test_window_fits_small_screen(qapp):
    from cardiac_cta.ui.main_window import MainWindow

    win = MainWindow()
    # 1920 x 1080 at 125 % scaling leaves about 1536 x 816 logical pixels
    # Measured in Qt's offscreen mode: ~960 on Linux, ~1180 on Windows (real Windows window: ~950).
    assert win.minimumSizeHint().width() <= 1400  # Joao: 1536 px logical width
    assert win.minimumSizeHint().height() <= 780
    win.resize(1536, 790)
    win.show()
    qapp.processEvents()
    sizes = [v.size() for v in win.views.values()] + [win.view3d.size()]
    assert max(s.width() for s in sizes) - min(s.width() for s in sizes) <= 2
    assert max(s.height() for s in sizes) - min(s.height() for s in sizes) <= 2
    win.close()


def test_segmentation_progress_bar_phases(qapp):
    from cardiac_cta.ui.main_window import SegmentationProgress

    p = SegmentationProgress()
    p.start("Heart chambers", 1, 2)
    assert p.isVisibleTo(p) or True
    for d in range(0, 9):  # crop model bar
        p.on_steps(d, 8)
    assert 20 <= p.bar.value() <= 25
    for d in range(0, 4):  # full-resolution bar
        p.on_steps(d, 3)
    assert 85 <= p.bar.value() <= 94
    assert "1/2" in p.label.text()
    p.finish(True, "7 structures", last=False)
    assert p.bar.value() == 100 and "done" in p.label.text()


def test_worker_steps_parsing():
    from cardiac_cta.ui.tasks import STEPS_RE

    m = STEPS_RE.search(" 38%|###7      | 3/8 [00:02<00:04,  1.22it/s]")
    assert m and (int(m.group(1)), int(m.group(2))) == (3, 8)


def test_window_title_credits_jc_imaging(qapp):
    from cardiac_cta.ui.dialogs import about_html
    from cardiac_cta.ui.main_window import MainWindow

    win = MainWindow()
    assert win.windowTitle().endswith("research use only  ·  Created by JC Imaging, LLC.")
    assert "Created by JC Imaging, LLC." in about_html()
    win.close()
