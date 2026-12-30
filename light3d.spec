# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Light3D (Windows 11 x64, lightweight onedir bundle)."""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = [
    ("frontend", "frontend"),
    ("samples", "samples"),
    ("scripts", "scripts"),
    ("LICENSE", "."),
    ("README.md", "."),
]
datas += collect_data_files("skimage", includes=["**/*.npz", "**/*.tif", "**/*.png"])

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "backend",
    "backend.server",
    "backend.hardware",
    "backend.models",
    "backend.preprocess",
    "backend.mesh_ops",
    "backend.engines",
    "backend.engines.base",
    "backend.engines.sculpt_engine",
    "backend.engines.depth_engine",
    "backend.engines.triposr_engine",
    "backend.engines.triplane_worker",
    "backend.engines.lux3d_engine",
    "scipy.spatial.transform._rotation_groups",
    "skimage.measure._marching_cubes_lewiner",
    "skimage.measure._marching_cubes_lewiner_cy",
]
hiddenimports += collect_submodules("fast_simplification")
hiddenimports += collect_submodules("webview")

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "matplotlib",
    "tkinter",
    "IPython",
    "jupyter",
]

a = Analysis(
    ["desktop.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Light3D",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Light3D",
)
