# Light3D — Lightweight Local Image-to-3D Studio

**Light3D** is an open-source (MIT) desktop application that converts ordinary 2D images into clean, game-ready 3D assets **100% locally**, with zero mandatory paid APIs, zero subscriptions, and no PyTorch/CUDA bloat.

Engineered specifically to run comfortably on modest laptops such as:
- **CPU:** AMD Ryzen 5 5600H (6C / 12T)
- **GPU:** AMD Radeon RX 6500M (**4 GB VRAM**)
- **RAM:** **8 GB**
- **OS:** Windows 11 (native Edge WebView2 window, ~5 MB UI overhead vs Electron's ~300 MB)

---

## Key Features

- **Multi-Engine Local Pipeline** (zero forced downloads on first boot):
  | Engine | Model Size | RAM / VRAM | What It Produces |
  | --- | --- | --- | --- |
  | **Instant Sculpt 3D** *(built-in)* | **0 MB** | <120 MB CPU | Watertight organic volume + luminance relief embossing in ~1–2s |
  | **Depth Anything V2 Small (INT8)** | **27 MB** | ~250 MB | Quantized neural monocular depth → smooth watertight 3D shell |
  | **TripoSR INT8 (ONNX · GPU/CPU)** | **485 MB** | **~1.5–1.9 GB** | Full 360° neural image-to-mesh (block-32 INT8, 99.1% fidelity, no `GridSample` op) |
  | **TripoSR GGUF (via `lux3d-cli`)** | 325–419 MB | ~0.9–1.4 GB | Optional ultra-compact Q6_K / Q8_0 quantized Vulkan/CPU plugin |
- **DirectML Acceleration on AMD GPUs:** Uses `onnxruntime-directml` (DirectX 12) so AMD Radeon RX 6500M runs GPU-accelerated inference natively on Windows 11 without CUDA or ROCm.
- **4GB VRAM / 8GB RAM Memory Guard:**
  - Disables ONNX CPU memory arena ballooning (`enable_cpu_mem_arena = False`).
  - Splits TripoSR into two graphs and **immediately unloads `triplane.onnx` before marching cubes**, reclaiming ~1.7–3.1 GB before NeRF grid evaluation.
  - Evaluates the 3D density field **slice-by-slice in tunable chunks** (`16K / 32K / 64K`).
  - Includes an optional local FP16 optimizer (`scripts/optimize_onnx.py`).
- **Smart Local Background Removal:** Embedded alpha detection → optional **U²-Netp ONNX (4.7 MB)** → built-in zero-ML border flood-fill + edge de-fringing cutout, with live **Source vs Cutout** preview.
- **Game-Ready Mesh Optimization & Export:**
  - Floating-island cleanup & consistent outward normals
  - Volume-preserving **Taubin smoothing** (removes marching cubes stair-stepping)
  - Fast quadric edge-collapse **decimation** (*Mobile 2.5K*, *Prop 8K*, *Hero 25K*, *Ultra 50K*, or custom)
  - Auto-centering, unit normalization, and **grounding at `Y = 0`**
  - Automatic **UV unwrapping & PNG albedo texture baking** (dual-planar high-res image mapping or 3×2 triplanar atlas)
  - Exports: **`.GLB`** (PBR material + embedded texture), **`.OBJ + .MTL + PNG` (ZIP)**, **`.PLY`** (vertex colors), **`.STL`** (watertight binary for 3D printing), and `report.json`.
- **100% Offline Studio UI:** Bundled Three.js viewport with `RoomEnvironment` IBL lighting, PBR / Clay / Normals / Wireframe modes, wireframe overlay, camera presets, turntable mode, local asset library, and live RAM/provider telemetry.

---

## Quick Start (Windows 11 — AMD RX 6500M)

1. Install **Python 3.11 or 3.12** (check *"Add python.exe to PATH"*).
2. Run the setup script in PowerShell from the `light3d` folder:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
   ```
3. Launch the native desktop window:
   ```powershell
   scripts\run_light3d.bat
   ```
   *(Or run `.\.venv\Scripts\python.exe desktop.py` from PowerShell.)*

**Windows 11 RX 6500M tip:** In *Settings → System → Display → Graphics*, add `.venv\Scripts\python.exe` and `.venv\Scripts\pythonw.exe` and set GPU preference to **High performance (AMD Radeon RX 6500M)** so DirectML picks the discrete 4GB GPU instead of integrated Radeon Graphics.

## Quick Start (Linux / macOS / Browser Mode)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python desktop.py --web
```

## Optional: FP16 Optimization for TripoSR on 4GB VRAM

After downloading `TripoSR (ONNX)` inside the **Models** modal:
```bash
pip install onnx onnxconverter-common
python scripts/optimize_onnx.py --model-dir models/triposr_onnx
```
Light3D automatically detects and prefers `triplane_fp16.onnx` in **4GB Safe** and **Balanced** profiles.

## Optional: Ultra-Compact TripoSR GGUF (325–419 MB)

For systems with very tight RAM/disk budgets, download `triposr-q8_0.gguf` (419 MB) or `triposr-q6_k.gguf` (325 MB) from [oxide-lab/TripoSR-GGUF](https://huggingface.co/oxide-lab/TripoSR-GGUF) into `models/triposr_gguf/` and place `lux3d-cli` on your `PATH`. Light3D will automatically detect and enable the **TripoSR GGUF (Lux3D)** engine.

## Packaging as a Windows `.exe` (Optional)

```powershell
pip install pyinstaller
pyinstaller --noconfirm --clean light3d.spec
```

Output bundle is written to `dist\Light3D\Light3D.exe`. Pushes to `main` and version tags (`v*`) also build `Light3D-windows-x64.zip` automatically via [`.github/workflows/build-windows.yml`](.github/workflows/build-windows.yml).

---

## Project Layout

```text
light3d/
├── backend/
│   ├── hardware.py          # CPU/GPU/VRAM/RAM detection, DirectML & memory presets
│   ├── models.py            # Explicit user-triggered local model catalog & downloader
│   ├── preprocess.py        # EXIF fix, smart cutout, u2netp ONNX, centering & framing
│   ├── mesh_ops.py          # Cleanup, Taubin smoothing, decimation, UV bake & export
│   ├── server.py            # Local FastAPI API & async job queue
│   └── engines/
│       ├── sculpt_engine.py # Built-in zero-download volumetric SDF sculpt + relief
│       ├── depth_engine.py  # Depth Anything V2 Small INT8 ONNX engine
│       ├── triposr_engine.py# TripoSR-ONNX two-graph low-VRAM engine
│       └── lux3d_engine.py  # Optional TripoSR-GGUF external CLI adapter
├── frontend/                # 100% offline studio UI + vendored Three.js
├── samples/                 # Built-in isolated studio sample images
├── scripts/                 # Windows 11 setup, launcher & FP16 ONNX optimizer
├── tests/                   # End-to-end automated pipeline & API tests
└── desktop.py               # Lightweight pywebview (Edge WebView2) launcher
```

## License

Light3D is released under the **MIT License**. Individual optional models keep their upstream licenses (U²-Netp & Depth Anything V2 Small: Apache-2.0; TripoSR-ONNX & TripoSR-GGUF: MIT).
