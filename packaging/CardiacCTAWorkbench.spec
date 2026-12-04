# PyInstaller spec: one folder containing a windowed GUI executable and a console twin (model worker / CLI tests).
# Build from the repository root:  pyinstaller --noconfirm packaging/CardiacCTAWorkbench.spec
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT / "src"))
from cardiac_cta.version import __version__  # noqa: E402

datas = []
hiddenimports = []
# nnU-Net and TotalSegmentator locate trainer / network classes by walking their package folders on disk,
# so their .py sources must exist next to the executable (module_collection_mode "pyz+py" below).
for pkg in ("totalsegmentator", "nnunetv2", "dynamic_network_architectures", "batchgenerators", "batchgeneratorsv2", "acvl_utils"):
    try:
        hiddenimports += collect_submodules(pkg, filter=lambda m: ".tests" not in m and "examples" not in m)
        datas += collect_data_files(pkg)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not collect {pkg}: {exc}")
for dist in ("TotalSegmentator", "nnunetv2", "torch", "numpy", "SimpleITK", "pydicom", "nibabel", "requests", "tqdm", "imageio", "scikit-image"):
    try:
        datas += copy_metadata(dist)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: no metadata for {dist}: {exc}")
datas += [(str(ROOT / "packaging" / "resources" / "app.ico"), "cardiac_cta/resources")]
# Cine video export: imageio-ffmpeg finds its ffmpeg executable in imageio_ffmpeg/binaries
datas += collect_data_files("imageio_ffmpeg", subdir="binaries")
hiddenimports += ["imageio_ffmpeg"]
# torchvision registers its C++ operators (e.g. torchvision::nms) from torchvision/_C at import time; timm imports
# torchvision, and dynamic_network_architectures imports timm. Keep torchvision's extension and sources together.
# torchvision >= 0.25 ships the ops as _C_stable.{pyd,so} and loads them with torch.ops.load_library from the
# package folder (not via import), so PyInstaller's analysis never sees them: copy them explicitly.
import torchvision as _tv  # noqa: E402

_tv_dir = Path(_tv.__file__).parent
binaries = collect_dynamic_libs("torchvision")
for _f in sorted(_tv_dir.iterdir()):
    if _f.suffix.lower() in (".pyd", ".so", ".dll") and (_f.name.startswith(("_C", "image")) or _f.suffix.lower() == ".dll"):
        binaries.append((str(_f), "torchvision"))
        print(f"bundling torchvision binary {_f.name}")
datas += collect_data_files("torchvision", include_py_files=False)
hiddenimports += ["torchvision.extension", "timm"]
hiddenimports += collect_submodules("cardiac_cta")

collection_mode = {
    "totalsegmentator": "pyz+py",
    "nnunetv2": "pyz+py",
    "dynamic_network_architectures": "pyz+py",
    "torchvision": "pyz+py",
    "timm": "pyz+py",
}
excludes = ["tkinter", "matplotlib.tests", "PySide6.QtWebEngineCore", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml",
            "IPython", "jupyter", "notebook", "torch.utils.tensorboard", "tensorboard", "triton"]


def analysis(script):
    return Analysis(
        [str(ROOT / "packaging" / script)],
        pathex=[str(ROOT / "src")],
        datas=datas,
        binaries=binaries,
        hiddenimports=hiddenimports,
        excludes=excludes,
        module_collection_mode=collection_mode,
        noarchive=False,
    )


a_gui = analysis("launch_gui.py")
a_cli = analysis("launch_cli.py")
pyz_gui = PYZ(a_gui.pure)
pyz_cli = PYZ(a_cli.pure)
icon = str(ROOT / "packaging" / "resources" / "app.ico")

exe_gui = EXE(
    pyz_gui, a_gui.scripts, [], exclude_binaries=True, name="CardiacCTAWorkbench", console=False,
    icon=icon, upx=False, version=None,
)
exe_cli = EXE(
    pyz_cli, a_cli.scripts, [], exclude_binaries=True, name="CardiacCTAWorkbench-cli", console=True,
    icon=icon, upx=False,
)
coll = COLLECT(
    exe_gui, a_gui.binaries, a_gui.datas,
    exe_cli, a_cli.binaries, a_cli.datas,
    strip=False, upx=False, name="CardiacCTAWorkbench",
)
