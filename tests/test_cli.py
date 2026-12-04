from cardiac_cta.app import main
from cardiac_cta.synthetic import write_demo_study


def test_cli_lists_series(tmp_path, capsys):
    write_demo_study(tmp_path / "study")
    assert main(["--analyze", str(tmp_path / "study"), "--out", str(tmp_path / "o"), "--list-series"]) == 0
    out = capsys.readouterr().out
    assert "Detected 3 series" in out and "localizer" in out
    assert "PHANTOM" not in out  # no patient identifiers printed


def test_cli_reports_missing_model(tmp_path, capsys):
    write_demo_study(tmp_path / "study")
    code = main(["--analyze", str(tmp_path / "study"), "--out", str(tmp_path / "o"), "--model", "ts_total_cardiac"])
    assert code == 3  # weights not installed: clear failure, no fabricated output
    assert not (tmp_path / "o" / "measurements.csv").exists()
