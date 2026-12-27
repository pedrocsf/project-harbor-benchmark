import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

APP_NAME = "LlmEvaluator"
MACOS_ICON_PATH = Path("packaging/macos/llm-evaluator.icns")

analysis = Analysis(
    ["main.py"],
    pathex=["."],
    datas=[("models", "models"), ("presentation/assets", "presentation/assets")] + collect_data_files("fastembed"),
    hiddenimports=collect_submodules("sacrebleu") + collect_submodules("gepa"),
    excludes=["tkinter", "pytest"],
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    console=False,
)
collection = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        collection,
        name=f"{APP_NAME}.app",
        icon=str(MACOS_ICON_PATH) if MACOS_ICON_PATH.exists() else None,
        bundle_identifier="com.projectharbor.benchmark",
        info_plist={
            "CFBundleDisplayName": "Project Harbor Benchmark",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
        },
    )
