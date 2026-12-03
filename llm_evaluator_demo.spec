import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

APP_NAME = "LlmEvaluatorDemo"
MACOS_ICON_PATH = Path("packaging/macos/llm-evaluator.icns")

analysis = Analysis(
    ["main_demo.py"],
    pathex=["."],
    datas=[("presentation/assets", "presentation/assets"), ("demo/demo_embeddings.json", "demo")] + collect_data_files("fastembed"),
    hiddenimports=collect_submodules("sacrebleu") + collect_submodules("presentation.views.metric_explorer"),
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
        bundle_identifier="com.projectharbor.benchmark.demo",
        info_plist={
            "CFBundleDisplayName": "Project Harbor Benchmark (Demo)",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
        },
    )
