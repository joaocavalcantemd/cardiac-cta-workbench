import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Keep settings, logs, TotalSegmentator config and runs out of the real user profile."""
    monkeypatch.setenv("CARDIAC_CTA_HOME", str(tmp_path / "apphome"))
    monkeypatch.delenv("TOTALSEG_HOME_DIR", raising=False)
    return tmp_path / "apphome"
