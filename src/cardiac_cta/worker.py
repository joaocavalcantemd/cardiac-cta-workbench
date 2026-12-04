"""Out-of-process worker for TotalSegmentator.

Started by the GUI with a structured argument list (never a shell string):

    CardiacCTAWorkbench.exe --worker run --model ts_heartchambers_highres --input ct.nii.gz --output seg.nii.gz
    python -m cardiac_cta.worker run ...

Running inference in a separate process keeps the GUI responsive, isolates
crashes and memory use of PyTorch, and gives a clean, capturable log.
Machine-readable events are printed as ``@@EVENT {json}`` lines.

Exit codes: 0 success, 2 failure, 3 licence missing/invalid, 4 download failed, 5 bad arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

EXIT_OK, EXIT_FAIL, EXIT_LICENSE, EXIT_DOWNLOAD, EXIT_ARGS = 0, 2, 3, 4, 5


def emit(kind: str, **payload) -> None:
    print("@@EVENT " + json.dumps({"event": kind, **payload}), flush=True)


def _prepare() -> None:
    from cardiac_cta.segmentation import totalseg

    os.environ.setdefault("TOTALSEG_HOME_DIR", str(totalseg.ts_home()))
    totalseg.ensure_config()


def _frozen_dll_paths() -> None:
    """Make torch / torchvision native libraries discoverable in the frozen Windows build."""
    base = getattr(sys, "_MEIPASS", None)
    if base and hasattr(os, "add_dll_directory"):
        for sub in ("torch/lib", "torchvision", ""):
            path = os.path.join(base, sub)
            if os.path.isdir(path):
                try:
                    os.add_dll_directory(path)
                except OSError:
                    pass


def _check_inference_imports() -> dict:
    """Import the full inference chain (nnU-Net predictor, network architectures, timm/torchvision ops)."""
    import torch
    import torchvision  # noqa: F401
    from dynamic_network_architectures.architectures.unet import PlainConvUNet  # noqa: F401
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor  # noqa: F401

    from totalsegmentator import nnunet  # noqa: F401

    ok_nms = True
    try:
        torch.ops.torchvision.nms  # noqa: B018
    except Exception:  # noqa: BLE001
        ok_nms = False
    return {"torchvision": torchvision.__version__, "torchvision_ops": ok_nms}


def _versions() -> dict:
    import torch

    from cardiac_cta.segmentation.totalseg import upstream_version
    from cardiac_cta.version import __version__

    info = {
        "workbench": __version__,
        "totalsegmentator": upstream_version(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    try:
        from importlib.metadata import version

        info["nnunetv2"] = version("nnunetv2")
    except Exception:  # noqa: BLE001
        info["nnunetv2"] = "unknown"
    return info


def cmd_versions(_args) -> int:
    info = _versions()
    info.update(_check_inference_imports())
    emit("versions", **info)
    return EXIT_OK


def cmd_set_license(args) -> int:
    _prepare()
    from totalsegmentator.config import is_valid_license, set_config_key, setup_totalseg

    key = args.key.strip()
    setup_totalseg()
    emit("stage", text="Validating licence number with the TotalSegmentator licence server")
    try:
        valid = is_valid_license(key)
    except Exception as exc:  # noqa: BLE001
        emit("error", text=f"Licence server could not be reached: {type(exc).__name__}")
        return EXIT_LICENSE
    if not valid:
        emit("error", text="The licence server reports this licence number as invalid.")
        return EXIT_LICENSE
    set_config_key("license_number", key)
    _prepare()  # keep usage statistics off
    emit("done", text="Licence number accepted and stored.")
    return EXIT_OK


def cmd_download(args) -> int:
    _prepare()
    from cardiac_cta.segmentation.models import MODELS_BY_ID
    from cardiac_cta.segmentation.totalseg import weights_installed

    spec = MODELS_BY_ID[args.model]
    from totalsegmentator.config import setup_nnunet, setup_totalseg
    from totalsegmentator.libs import download_pretrained_weights

    setup_nnunet()
    setup_totalseg()
    for idx, task_id in enumerate(spec.weight_ids, start=1):
        if weights_installed(task_id):
            emit("stage", text=f"Weights for task {task_id} already installed ({idx}/{len(spec.weight_ids)})")
            continue
        emit("stage", text=f"Downloading weights for task {task_id} ({idx}/{len(spec.weight_ids)})")
        try:
            download_pretrained_weights(task_id)
        except SystemExit:
            emit("error", text="Download refused: the licence number is missing or invalid.")
            return EXIT_LICENSE
        except Exception as exc:  # noqa: BLE001
            emit("error", text=f"Download of task {task_id} failed: {type(exc).__name__}: {exc}")
            return EXIT_DOWNLOAD
        if not weights_installed(task_id):
            emit("error", text=f"Task {task_id} weights were not found after download.")
            return EXIT_DOWNLOAD
    emit("done", text="All model weights are installed.")
    return EXIT_OK


def cmd_run(args) -> int:
    _prepare()
    from cardiac_cta.segmentation.models import MODELS_BY_ID
    from cardiac_cta.segmentation.totalseg import availability

    spec = MODELS_BY_ID[args.model]
    avail = availability(spec)
    if spec.requires_license and not avail.license_ok:
        emit("error", text="No TotalSegmentator licence number is configured for this model.")
        return EXIT_LICENSE
    if avail.weights_missing:
        emit("error", text=f"Model weights are not installed (tasks {avail.weights_missing}).")
        return EXIT_DOWNLOAD

    import torch

    threads = args.threads or max(1, (os.cpu_count() or 2) - 1)
    torch.set_num_threads(threads)
    requested = (args.device or os.environ.get("CARDIAC_CTA_DEVICE") or "auto").lower()
    gpu_ok = bool(torch.cuda.is_available())
    device = "gpu" if requested in ("auto", "gpu", "cuda") and gpu_ok else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else None
    emit("versions", **_versions(), threads=threads, device=device, gpu=gpu_name)
    if requested in ("gpu", "cuda") and not gpu_ok:
        emit("stage", text="GPU requested but CUDA is not available in this installation; using the CPU")

    from totalsegmentator.python_api import totalsegmentator

    in_path, out_path = Path(args.input), Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _run(dev: str) -> None:
        where = f"GPU ({gpu_name})" if dev == "gpu" else f"CPU with {threads} threads"
        emit("stage", text=f"Running {spec.task} on {where}")
        totalsegmentator(
            in_path,
            out_path,
            ml=True,
            task=spec.task,
            roi_subset=list(spec.roi_subset) if spec.roi_subset else None,
            device=dev,
            nr_thr_resamp=1,
            nr_thr_saving=1,
            quiet=False,
            verbose=False,
        )

    start = time.time()
    try:
        try:
            _run(device)
        except Exception as exc:  # noqa: BLE001
            # Small GPUs can run out of memory on the high-resolution model: fall back to the CPU once.
            if device != "gpu" or not ("out of memory" in str(exc).lower() or "cuda" in str(exc).lower()):
                raise
            emit("stage", text=f"GPU failed ({type(exc).__name__}: {str(exc)[:120]}); retrying on the CPU")
            torch.cuda.empty_cache()
            device = "cpu"
            _run("cpu")
    except SystemExit as exc:
        emit("error", text=f"TotalSegmentator stopped (exit {exc.code}); see the log for details.")
        return EXIT_LICENSE if spec.requires_license else EXIT_FAIL
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        emit("error", text=f"{type(exc).__name__}: {exc}")
        return EXIT_FAIL
    if not out_path.exists():
        emit("error", text="TotalSegmentator finished without writing an output file.")
        return EXIT_FAIL
    emit("done", text=f"Inference finished in {time.time() - start:.0f} s on {device.upper()}",
         seconds=round(time.time() - start, 1), device=device)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cardiac-cta-worker")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("versions")
    p = sub.add_parser("set-license")
    p.add_argument("--key", required=True)
    p = sub.add_parser("download")
    p.add_argument("--model", required=True)
    p = sub.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default=None, choices=["auto", "gpu", "cpu"], help="auto = GPU when CUDA is available")
    return parser


def main(argv: list[str] | None = None) -> int:
    if sys.stdout is None:  # windowed executable without pipes: keep output somewhere harmless
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = sys.stdout
    try:
        args = build_parser().parse_args(argv)
    except SystemExit:
        return EXIT_ARGS
    _frozen_dll_paths()
    handler = {
        "versions": cmd_versions,
        "set-license": cmd_set_license,
        "download": cmd_download,
        "run": cmd_run,
    }[args.command]
    try:
        return handler(args)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        emit("error", text=f"{type(exc).__name__}: {exc}")
        return EXIT_FAIL


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
