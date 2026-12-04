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
    monkeypatch.setattr(MainWindow, "propose_landmarks", lambda self: proposed.append(True))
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
    assert win.minimumSizeHint().width() <= 1500
    assert win.minimumSizeHint().height() <= 780
    win.resize(1536, 790)
    win.show()
    qapp.processEvents()
    sizes = [v.size() for v in win.views.values()] + [win.view3d.size()]
    assert max(s.width() for s in sizes) - min(s.width() for s in sizes) <= 2
    assert max(s.height() for s in sizes) - min(s.height() for s in sizes) <= 2
    win.close()
