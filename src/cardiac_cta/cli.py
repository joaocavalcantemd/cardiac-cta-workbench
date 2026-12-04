"""Headless analysis of one study (used for the real-data validation and as the basis for batch processing).

    CardiacCTAWorkbench-cli.exe --analyze <dicom folder or zip> --out <folder>
        [--model ts_heartchambers_highres] [--series-key KEY | --series-number N] [--threads N] [--propose-landmarks]

Writes the same export as the GUI plus ``analysis_summary.json``. Patient identifiers are not printed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import SimpleITK as sitk

from cardiac_cta.dicom.loader import load_series
from cardiac_cta.dicom.scanner import default_series, scan_path
from cardiac_cta.landmarks.refine import propose_landmarks
from cardiac_cta.paths import runs_dir
from cardiac_cta.quant.export import export_results
from cardiac_cta.quant.volumes import compute_measurements, lv_mass_g, quality_flags
from cardiac_cta.segmentation import totalseg
from cardiac_cta.segmentation.models import MODELS_BY_ID
from cardiac_cta.segmentation.result import load_model_output


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="CardiacCTAWorkbench-cli --analyze")
    p.add_argument("--analyze", required=True, help="DICOM folder or ZIP")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="ts_heartchambers_highres", choices=sorted(MODELS_BY_ID))
    p.add_argument("--series-key", default=None)
    p.add_argument("--series-number", type=int, default=None)
    p.add_argument("--series-uid", default=None, help="4D: the multiphase series to analyse (default: the one with most phases)")
    p.add_argument("--phase", default=None, help='phase label with --series-number, e.g. "75%% R-R"')
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    p.add_argument("--list-series", action="store_true", help="only list detected series")
    p.add_argument("--propose-landmarks", action="store_true")
    p.add_argument("--all-phases", action="store_true", help="4D: segment every phase of --series-number (resumable)")
    p.add_argument("--phases", default=None, help='4D: only these %% R-R values, e.g. "0,10,20" (default: all)')
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    series = scan_path(Path(args.analyze), progress=None)
    print(f"Detected {len(series)} series in {time.time() - t0:.0f} s")
    for s in series:
        print(f"  [{s.status:11s}] score {s.score:5.2f}  #{s.series_number}  {s.description}  "
              f"{'[' + s.phase_label + ']' if s.phase_label else ''}  {s.n_slices} images  "
              f"{'; '.join(s.reasons)[:120]}")
    if args.list_series:
        return 0
    if args.all_phases:
        return run_all_phases(args, series)
    chosen = None
    if args.series_key:
        chosen = next((s for s in series if s.key == args.series_key), None)
    elif args.series_number is not None:
        chosen = next(
            (
                s
                for s in series
                if s.series_number == args.series_number and s.is_loadable and (args.phase is None or s.phase_label == args.phase)
            ),
            None,
        )
    else:
        chosen = default_series(series)
    if chosen is None:
        print("No loadable series selected.")
        return 2
    print(f"Selected: {chosen.display_name()} ({chosen.n_slices} slices)")
    vol = load_series(chosen)
    for w in vol.warnings:
        print("  warning:", w)
    spec = MODELS_BY_ID[args.model]
    run_dir = runs_dir() / f"{vol.pseudonym}_{spec.task}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ct_path = run_dir / "ct.nii.gz"
    sitk.WriteImage(vol.image, str(ct_path), useCompression=True)
    out_path = run_dir / "model_output.nii.gz"
    cmd = totalseg.worker_command("run", "--model", spec.id, "--input", str(ct_path), "--output", str(out_path))
    if args.threads:
        cmd += ["--threads", str(args.threads)]
    cmd += ["--device", args.device]
    t1 = time.time()
    proc = subprocess.run(cmd, env=totalseg.worker_environment(args.threads or None), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    (run_dir / "worker.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    seconds = time.time() - t1
    events = [json.loads(line[8:]) for line in proc.stdout.splitlines() if line.startswith("@@EVENT ")]
    versions = next((e for e in events if e.get("event") == "versions"), {})
    print(f"Worker exit {proc.returncode} after {seconds:.0f} s")
    if proc.returncode != 0 or not out_path.exists():
        for e in events:
            if e.get("event") == "error":
                print("  error:", e.get("text"))
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        return 3
    res = load_model_output(out_path, vol.image, spec, {"versions": versions, "inference_seconds": round(seconds, 1)})
    landmarks = propose_landmarks(res.array.copy(), vol.image) if args.propose_landmarks else []
    written = export_results(Path(args.out), pseudonym=vol.pseudonym, ct=vol.image, ai=res, landmarks=landmarks,
                             processing_log=proc.stdout)
    keys = tuple(dict.fromkeys(spec.label_map.values()))
    ms = compute_measurements(res.labels, keys)
    summary = {
        "series": chosen.display_name(),
        "pseudonym": vol.pseudonym,
        "size": list(vol.image.GetSize()),
        "spacing_mm": list(vol.image.GetSpacing()),
        "model": spec.id,
        "inference_seconds": round(seconds, 1),
        "versions": versions,
        "geometry": res.geometry_notes,
        "volumes_ml": {m.key: round(m.volume_ml, 1) for m in ms},
        "lv_mass_g": None if lv_mass_g(ms) is None else round(lv_mass_g(ms), 1),
        "qc": [f"{f.severity}: {f.message}" for f in quality_flags(res.labels, spec.expected_keys, res.geometry_notes)],
        "landmarks": [lm.to_dict() for lm in landmarks],
        "files": sorted(written),
    }
    Path(args.out, "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("landmarks", "files")}, indent=2))
    return 0


def _run_worker(ct_image: sitk.Image, run_dir: Path, spec, threads: int, device: str):
    ct_path = run_dir / "ct.nii.gz"
    sitk.WriteImage(ct_image, str(ct_path), useCompression=True)
    out_path = run_dir / "model_output.nii.gz"
    cmd = totalseg.worker_command("run", "--model", spec.id, "--input", str(ct_path), "--output", str(out_path),
                                  "--device", device)
    if threads:
        cmd += ["--threads", str(threads)]
    t1 = time.time()
    proc = subprocess.run(cmd, env=totalseg.worker_environment(threads or None), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    (run_dir / "worker.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    events = [json.loads(line[8:]) for line in proc.stdout.splitlines() if line.startswith("@@EVENT ")]
    ct_path.unlink(missing_ok=True)  # the CT can be re-read from DICOM; keep the run folder small
    return proc.returncode, out_path, time.time() - t1, events


def _event(**kw) -> None:
    """Machine-readable progress for the batch runner (one JSON object per line)."""
    print("@@BATCH " + json.dumps(kw, default=str), flush=True)


def run_all_phases(args, series) -> int:
    """Segment each phase of one multiphase series, refine with annular planes, then compute LV/RV function."""
    from cardiac_cta import fourd, session_store

    groups = fourd.multiphase_groups(series)
    if args.series_uid:
        group = groups.get(args.series_uid)
    elif args.series_number is not None:
        group = next((g for g in groups.values() if g[0].series_number == args.series_number), None)
    else:
        uid = fourd.functional_group(groups)
        group = groups.get(uid) if uid else None
    if group is None:
        print("No multiphase (functional) series found." if not groups else "No multiphase series with that number.")
        _event(event="error", text="No multiphase (functional) series found in this study.")
        return 2
    _event(event="series", series_uid=group[0].series_uid, number=group[0].series_number,
           description=group[0].description, n_phases=len(group))
    wanted = None if not args.phases else {float(x) for x in args.phases.split(",")}
    spec = MODELS_BY_ID[args.model]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Per-phase work goes to the shared run folder, so the app's 4D tab shows (and can extend) this run.
    base = fourd.run_folder(group[0].study_uid, group[0].series_uid)
    base.mkdir(parents=True, exist_ok=True)
    print(f"Per-phase results: {base}")
    results: list = [fourd.PhaseResult(label=info.phase_label, percent=fourd.phase_percent(info.phase_label)) for info in group]
    percents = [r.percent for r in results]
    manual = {k: tuple(v) for k, v in (session_store.load_fourd(base).get("manual_ed_es") or {}).items()}
    todo = []
    for idx, info in enumerate(group):
        pr = results[idx]
        if wanted is not None and pr.percent not in wanted:
            pr.status = "skipped"
            _event(event="phase", i=idx, n=len(group), label=info.phase_label, status="skipped")
            continue
        cached = fourd.phase_dir(base, pr.percent, idx) / "phase_result.json"
        if cached.exists():
            results[idx] = fourd.PhaseResult(**json.loads(cached.read_text(encoding="utf-8")))
            print(f"{info.phase_label}: cached")
            _event(event="phase", i=idx, n=len(group), label=info.phase_label, status="cached",
                   LV=results[idx].volumes.get("LV"))
            continue
        todo.append(idx)

    def provisional() -> None:
        """EF etc. as soon as the analysed phases cover the cycle (ED / ES-first order makes this early)."""
        if fourd.coverage_check(results)[0] and todo:
            fns = {k: fourd.ventricular_function(results, k, *manual.get(k, (None, None))) for k in fourd.VENTRICLES}
            _event(event="function", provisional=True, summary=fourd.function_summary(results, fns))

    provisional()
    while todo:
        # ED / ES first: the phases that decide EDV / ESV / EF, then the rest of the cycle
        done_vols = {i: r.volumes for i, r in enumerate(results) if r.status == "done"}
        idx = fourd.next_phase(percents, todo, done_vols)
        todo.remove(idx)
        info, pr = group[idx], results[idx]
        pdir = fourd.phase_dir(base, pr.percent, idx)
        pdir.mkdir(exist_ok=True)
        cached = pdir / "phase_result.json"
        _event(event="phase_start", i=idx, n=len(group), label=info.phase_label, remaining=len(todo) + 1)
        t0 = time.time()
        vol = load_series(info)
        code, out_path, seconds, events = _run_worker(vol.image, pdir, spec, args.threads, args.device)
        done = next((e for e in events if e.get("event") == "done"), {})
        if code != 0 or not out_path.exists():
            pr.status, pr.message = "failed", next((e.get("text") for e in events if e.get("event") == "error"), f"exit {code}")
            print(f"{info.phase_label}: FAILED {pr.message}")
            _event(event="phase", i=idx, n=len(group), label=info.phase_label, status="failed", text=pr.message)
            continue
        ai, refined, landmarks, _steps = fourd.postprocess_phase(out_path, vol.image, spec, {"inference_seconds": round(seconds, 1)})
        fourd.fill_phase_result(pr, ai, refined, landmarks)
        pr.seconds = round(seconds, 1)
        pr.run_dir = str(pdir)
        pr.message = f"device {done.get('device', '?')}; total {time.time() - t0:.0f} s"
        sitk.WriteImage(refined.labels, str(pdir / "segmentation_refined_labels.nii.gz"), useCompression=True)
        cached.write_text(json.dumps(fourd.asdict(pr), indent=2), encoding="utf-8")
        print(f"{info.phase_label}: LV {pr.volumes.get('LV')} RV {pr.volumes.get('RV')} mL "
              f"({pr.seconds:.0f} s inference, {pr.message})", flush=True)
        _event(event="phase", i=idx, n=len(group), label=info.phase_label, status="done", LV=pr.volumes.get("LV"),
               device=done.get("device"), seconds=round(time.time() - t0, 1))
        provisional()
    # Keep the user's earlier ED / ES choices (saved 4D session) when re-running
    functions = {k: fourd.ventricular_function(results, k, *manual.get(k, (None, None))) for k in fourd.VENTRICLES}
    summary = fourd.function_summary(results, functions)
    old = session_store.load_fourd(base)
    session_store.save_fourd(
        base, study_uid=group[0].study_uid, series_uid=group[0].series_uid, source_path=args.analyze,
        series_number=group[0].series_number, description=group[0].description,
        manual={k: manual.get(k, (None, None)) for k in fourd.VENTRICLES}, edited_phases=old.get("edited_phases", []),
        summary=summary,
    )
    _event(event="function", summary=summary, run_dir=str(base), out=str(out))
    ok, why = fourd.coverage_check(results)
    fourd.save_fourd(out, results, functions, {"series": group[0].display_name(), "model": spec.id})
    for k, f in functions.items():
        if ok and f.ef is not None:
            print(f"{k}: ED {results[f.ed_index].label} {f.edv:.1f} mL, ES {results[f.es_index].label} {f.esv:.1f} mL, "
                  f"SV {f.sv:.1f} mL, EF {f.ef:.1f}%")
        else:
            print(f"{k}: function not reported: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
