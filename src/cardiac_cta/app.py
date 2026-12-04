"""Application entry point.

The same executable also serves as the model worker (``--worker ...``) so the
frozen Windows build needs no separate Python installation.
"""

from __future__ import annotations

import multiprocessing
import os
import sys


def _run_worker(argv: list[str]) -> int:
    from cardiac_cta.worker import main as worker_main

    return worker_main(argv)


def smoke_test(screenshot: str | None = None, check_worker: bool = False) -> int:
    """Headless launch test: build the window, import a synthetic study, load it, exercise the MPR views."""
    import tempfile
    from pathlib import Path

    import numpy as np
    from PySide6.QtCore import QEventLoop, QThreadPool, QTimer
    from PySide6.QtWidgets import QApplication

    from cardiac_cta.synthetic import MARKER_LPS, write_demo_study
    from cardiac_cta.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.resize(1500, 950)
    win.show()
    folder = write_demo_study(Path(tempfile.mkdtemp(prefix="cctawb_smoke_")))

    def wait_for(predicate, timeout_s=60.0):
        loop = QEventLoop()
        timer = QTimer()
        timer.setInterval(50)
        import time

        t0 = time.time()

        def check():
            if predicate() or time.time() - t0 > timeout_s:
                loop.quit()

        timer.timeout.connect(check)
        timer.start()
        loop.exec()
        timer.stop()
        return predicate()

    results: list[tuple[str, bool]] = []
    # Never start the real model from the smoke test (and don't change the user's saved preference).
    win.auto_run_check.blockSignals(True)
    win.auto_run_check.setChecked(False)
    win.auto_run_check.blockSignals(False)
    win.scan(folder)
    results.append(("scan synthetic study", wait_for(lambda: len(win.series) == 3)))
    results.append(("localizer and enhanced object not loadable", sum(s.is_loadable for s in win.series) == 1))
    win.load_selected_series()
    results.append(("load series", wait_for(lambda: win.state.volume is not None)))
    QThreadPool.globalInstance().waitForDone(10_000)
    if win.state.volume is not None:
        win.state.set_cursor_lps(np.array(MARKER_LPS))
        app.processEvents()
        results.append(("marker HU at crosshair", (win.state.value_at_cursor() or 0) > 1500))
        for name, view in win.views.items():
            img = view.grab().toImage()
            results.append((f"{name} view renders", img.width() > 100 and not img.isNull()))
        axial = win.views["axial"]
        target = np.array(MARKER_LPS) + np.array([10.0, 5.0, 0.0])
        pos = axial.lps_to_widget(target)
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtTest import QTest

        QTest.mouseClick(axial, Qt.LeftButton, Qt.NoModifier, QPointF(pos).toPoint())
        moved = np.abs(win.state.cursor_lps[:2] - target[:2]).max() < 2.0
        results.append(("click in axial moves shared crosshair", bool(moved)))
        win.state.rotate_from("axial", 0.3)
        app.processEvents()
        n_cor, n_sag = win.state.normal("coronal"), win.state.normal("sagittal")
        results.append(("double-oblique rotation keeps planes orthogonal", abs(float(n_cor @ n_sag)) < 1e-6))
        results.append(("rotated coronal view renders", not win.views["coronal"].grab().toImage().isNull()))
        win.state.reset_orientation()
    if screenshot:
        app.processEvents()
        win.grab().save(screenshot)
    if check_worker:
        import subprocess

        from cardiac_cta.segmentation.totalseg import worker_command, worker_environment

        proc = subprocess.run(
            worker_command("versions"), capture_output=True, text=True, timeout=600, env=worker_environment()
        )
        ok = proc.returncode == 0 and '"torchvision_ops": true' in proc.stdout
        print(proc.stdout[-2000:])
        if not ok:
            print(proc.stderr[-4000:])
        results.append(("worker imports torch, torchvision ops, nnU-Net and TotalSegmentator", ok))
    win.close()
    failed = [n for n, ok in results if not ok]
    for name, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("SMOKE TEST " + ("PASSED" if not failed else "FAILED"))
    return 0 if not failed else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker":
        return _run_worker(argv[1:])
    if argv and argv[0] == "--version":
        from cardiac_cta.version import __version__

        print(__version__)
        return 0

    from cardiac_cta.logging_config import configure_logging

    configure_logging()
    if argv and argv[0] == "--analyze":
        from cardiac_cta.cli import main as cli_main

        return cli_main(argv)
    if argv and argv[0] == "--smoke-test":
        shot = argv[argv.index("--screenshot") + 1] if "--screenshot" in argv else None
        return smoke_test(shot, check_worker="--check-worker" in argv)

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon, QPalette, QColor
    from PySide6.QtWidgets import QApplication

    from cardiac_cta.ui.main_window import MainWindow

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Cardiac CTA Workbench")
    app.setOrganizationName("CardiacCTAWorkbench")
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in (
        (QPalette.Window, QColor(30, 33, 38)),
        (QPalette.WindowText, QColor(225, 228, 232)),
        (QPalette.Base, QColor(22, 24, 28)),
        (QPalette.AlternateBase, QColor(36, 39, 45)),
        (QPalette.Text, QColor(225, 228, 232)),
        (QPalette.Button, QColor(45, 49, 56)),
        (QPalette.ButtonText, QColor(225, 228, 232)),
        (QPalette.Highlight, QColor(48, 110, 190)),
        (QPalette.HighlightedText, QColor(255, 255, 255)),
        (QPalette.ToolTipBase, QColor(45, 49, 56)),
        (QPalette.ToolTipText, QColor(225, 228, 232)),
    ):
        pal.setColor(role, color)
    app.setPalette(pal)
    icon_path = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(__file__))), "cardiac_cta", "resources", "app.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    win = MainWindow()
    win.show_initial()
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
