"""Stand-in for the headless analysis in batch GUI tests: the real CLI with the model worker replaced by
tests/fake_worker.py. Never used by the application."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardiac_cta import cli  # noqa: E402
from cardiac_cta.segmentation import totalseg  # noqa: E402

FAKE = str(Path(__file__).with_name("fake_worker.py"))
totalseg.worker_command = lambda *a: [sys.executable, FAKE, *a]
cli.totalseg.worker_command = totalseg.worker_command
sys.exit(cli.main(sys.argv[1:]))
