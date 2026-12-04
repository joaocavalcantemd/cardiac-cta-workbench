"""Background execution helpers: in-process threads for I/O and a QProcess wrapper for the model worker."""

from __future__ import annotations

import json
import re
import sys
import traceback
from typing import Callable

from PySide6.QtCore import QObject, QProcess, QRunnable, QThreadPool, Signal

from cardiac_cta.logging_config import get_logger

log = get_logger("ui.tasks")


class TaskSignals(QObject):
    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)


class Task(QRunnable):
    """Run ``fn(progress_callback)`` in the global thread pool."""

    def __init__(self, fn: Callable, *args, **kwargs) -> None:
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = TaskSignals()
        self.cancelled = False
        self.setAutoDelete(False)

    def run(self) -> None:
        try:
            result = self.fn(*self.args, progress=self.signals.progress.emit, cancelled=lambda: self.cancelled, **self.kwargs)
        except Exception as exc:  # noqa: BLE001
            log.error("Background task failed: %s\n%s", exc, traceback.format_exc())
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}" if not str(exc).startswith(type(exc).__name__) else str(exc))
            return
        self.signals.finished.emit(result)


def start_task(task: Task) -> Task:
    QThreadPool.globalInstance().start(task)
    return task


PERCENT_RE = re.compile(r"(\d{1,3})%\|")
STEPS_RE = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")


class WorkerProcess(QObject):
    """Runs the model worker as a child process with a structured argument list and parses its output."""

    event = Signal(dict)
    line = Signal(str)
    percent = Signal(int)
    steps = Signal(int, int)  # tqdm position: done, total (a new bar starts at 0)
    finished = Signal(int)

    def __init__(self, command: list[str], env: dict[str, str], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.command = command
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        from PySide6.QtCore import QProcessEnvironment

        penv = QProcessEnvironment()
        for k, v in env.items():
            penv.insert(k, v)
        self.process.setProcessEnvironment(penv)
        if sys.platform == "win32":
            try:  # no console window for the worker
                def _no_window(args):
                    args.flags |= 0x08000000  # CREATE_NO_WINDOW

                self.process.setCreateProcessArgumentsModifier(_no_window)
            except Exception:  # noqa: BLE001
                pass
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self._buffer = ""
        self.output: list[str] = []
        self.events: list[dict] = []

    def start(self) -> None:
        log.info("Starting worker: %s", " ".join(self.command[:4]) + " ...")
        self.process.start(self.command[0], self.command[1:])

    def kill(self) -> None:
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()

    def is_running(self) -> bool:
        return self.process.state() != QProcess.NotRunning

    def _read(self) -> None:
        data = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._buffer += data
        parts = re.split(r"[\r\n]", self._buffer)
        self._buffer = parts.pop()
        for part in parts:
            self._handle(part)

    def _handle(self, text: str) -> None:
        text = text.rstrip()
        if not text:
            return
        if text.startswith("@@EVENT "):
            try:
                payload = json.loads(text[8:])
            except ValueError:
                payload = {"event": "line", "text": text}
            self.events.append(payload)
            self.event.emit(payload)
            return
        m = PERCENT_RE.search(text)
        if m:
            self.percent.emit(int(m.group(1)))
            st = STEPS_RE.search(text)
            if st:
                self.steps.emit(int(st.group(1)), int(st.group(2)))
            return  # tqdm redraws are noisy; keep them out of the log
        self.output.append(text)
        self.line.emit(text)

    def _finished(self, code: int, _status) -> None:
        if self._buffer:
            self._handle(self._buffer)
            self._buffer = ""
        self.finished.emit(int(code))

    def _error(self, err) -> None:
        if err == QProcess.FailedToStart:
            self.line.emit("The worker process could not be started.")
            self.finished.emit(-1)
