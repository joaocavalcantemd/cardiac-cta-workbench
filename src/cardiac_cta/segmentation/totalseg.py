"""TotalSegmentator environment management for the GUI process.

Nothing here imports torch or TotalSegmentator's inference code, so the GUI
stays light. Inference, licence validation and weight downloads happen in
the worker process (``cardiac_cta.worker``).

Privacy: TotalSegmentator can post anonymous usage statistics (task name,
platform, licence number; never images) to its authors. The application
disables that switch in TotalSegmentator's config before every run. Images
are never uploaded anywhere.
"""

from __future__ import annotations

import json
import os
import random
import string
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from cardiac_cta.paths import models_dir
from cardiac_cta.segmentation.models import ModelSpec

LICENSE_LENGTH = 18  # TotalSegmentator's own offline check


class ModelState(str, Enum):
    UNAVAILABLE = "Model unavailable"
    LICENSE_UNAVAILABLE = "Licence unavailable"
    DOWNLOADING = "Model downloading"
    READY = "Model ready"
    RUNNING = "Inference running"
    COMPLETED = "Inference completed"
    FAILED = "Inference failed"
    LOADED = "Segmentation loaded"


@dataclass
class Availability:
    weights_missing: list[int]
    license_ok: bool
    license_masked: str

    def state(self, spec: ModelSpec) -> ModelState:
        if spec.requires_license and not self.license_ok:
            return ModelState.LICENSE_UNAVAILABLE
        if self.weights_missing:
            return ModelState.UNAVAILABLE
        return ModelState.READY


def ts_home() -> Path:
    path = models_dir() / "totalsegmentator"
    path.mkdir(parents=True, exist_ok=True)
    return path


def weights_dir() -> Path:
    return ts_home() / "nnunet" / "results"


def config_path() -> Path:
    return ts_home() / "config.json"


def read_config() -> dict:
    try:
        return json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def ensure_config() -> dict:
    """Create TotalSegmentator's config.json with usage statistics switched off."""
    config = read_config()
    changed = False
    if "totalseg_id" not in config:
        config["totalseg_id"] = "totalseg_" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))
        changed = True
    if config.get("send_usage_stats", True):
        config["send_usage_stats"] = False
        changed = True
    if "prediction_counter" not in config:
        config["prediction_counter"] = 0
        changed = True
    if changed:
        config_path().write_text(json.dumps(config, indent=4), encoding="utf-8")
    return config


def stored_license() -> str:
    return str(read_config().get("license_number", "") or "")


def mask_license(value: str) -> str:
    return "" if not value else (value[:4] + "…" + value[-2:] if len(value) > 6 else "…")


def license_format_ok(value: str) -> bool:
    return len(value.strip()) == LICENSE_LENGTH


def weight_folder(task_id: int) -> Path:
    from totalsegmentator.map_tasks_config import TASK_ID_WEIGHTS_CONFIGS  # plain dict, no torch import

    info = TASK_ID_WEIGHTS_CONFIGS[task_id]
    folder = Path(info["foldername"])
    if info.get("rel_path"):
        folder = Path(info["rel_path"]) / folder
    return weights_dir() / folder


def weights_installed(task_id: int) -> bool:
    folder = weight_folder(task_id)
    return folder.is_dir() and any(folder.rglob("checkpoint_final.pth"))


def availability(spec: ModelSpec) -> Availability:
    missing = [tid for tid in spec.weight_ids if not weights_installed(tid)]
    lic = stored_license()
    return Availability(weights_missing=missing, license_ok=license_format_ok(lic), license_masked=mask_license(lic))


def upstream_version() -> str:
    try:
        from importlib.metadata import version

        return version("TotalSegmentator")
    except Exception:  # noqa: BLE001
        return "unknown"


def worker_command(*args: str) -> list[str]:
    """Argument list that starts the worker; works from source and from the frozen executable."""
    if getattr(sys, "frozen", False):
        # The installer ships a console twin of the GUI executable so the worker has real stdout/stderr pipes.
        exe = Path(sys.executable)
        cli = exe.with_name("CardiacCTAWorkbench-cli" + exe.suffix)
        return [str(cli if cli.exists() else exe), "--worker", *args]
    return [sys.executable, "-m", "cardiac_cta.worker", *args]


def cli_command(*args: str) -> list[str]:
    """Argument list for the headless analysis (``--analyze ...``), from source or the frozen executable."""
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable)
        cli = exe.with_name("CardiacCTAWorkbench-cli" + exe.suffix)
        return [str(cli if cli.exists() else exe), *args]
    return [sys.executable, "-m", "cardiac_cta.cli", *args]


def worker_environment(threads: int | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["TOTALSEG_HOME_DIR"] = str(ts_home())
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("TOTALSEG_WEIGHTS_PATH", None)
    if threads:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[key] = str(threads)
    if not getattr(sys, "frozen", False):
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env
