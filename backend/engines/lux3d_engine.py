"""Optional external adapter for ultra-compact TripoSR GGUF via lux3d-cli.

Allows 4GB VRAM / 8GB RAM laptops to run quantized Q8_0 (419 MB) or Q6_K (325 MB)
TripoSR weights from `oxide-lab/TripoSR-GGUF` (MIT) if `lux3d-cli` is installed locally.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import trimesh
from PIL import Image

from backend.engines.base import (
    GenerationOptions,
    ProgressCallback,
    RawMeshResult,
    ReconstructionEngine,
    check_cancelled,
)
from backend.hardware import HardwarePreset
from backend.models import ModelManager
from backend.preprocess import PreprocessedImage


class Lux3DGGUFEngine(ReconstructionEngine):
    id = "triposr_gguf"
    name = "TripoSR GGUF (Lux3D)"
    tagline = "325–419 MB Quantized · Vulkan/CPU"
    description = (
        "Optional external backend that invokes `lux3d-cli` with quantized TripoSR GGUF weights "
        "(MIT, Q6_K/Q8_0). Ideal ultra-low-memory full-3D option for AMD RX 6500M."
    )
    requires_model = "triposr_gguf"
    supports_360_hallucination = True
    vram_hint = "~0.9–1.4 GB"
    speed_hint = "~8–30 sec"

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def _find_cli(self) -> str | None:
        return shutil.which("lux3d-cli") or shutil.which("lux3d-cli.exe")

    def is_available(self) -> tuple[bool, str]:
        cli = self._find_cli()
        gguf = self.model_manager.find_gguf_file()
        if cli and gguf:
            return True, f"Ready ({gguf.name})"
        if not cli and not gguf:
            return False, "Needs lux3d-cli + GGUF weights"
        if not cli:
            return False, "Place lux3d-cli on PATH"
        return False, "Download GGUF into models/triposr_gguf/"

    def reconstruct(
        self,
        image: PreprocessedImage,
        options: GenerationOptions,
        preset: HardwarePreset,
        progress: ProgressCallback,
        cancel_event: threading.Event,
    ) -> RawMeshResult:
        cli = self._find_cli()
        gguf = self.model_manager.find_gguf_file()
        if not cli or not gguf:
            raise FileNotFoundError(
                "TripoSR GGUF requires both `lux3d-cli` on PATH and a .gguf file in models/triposr_gguf/."
            )

        t0 = time.monotonic()
        progress("inference", 25.0, f"Launching lux3d-cli ({gguf.name})…")
        check_cancelled(cancel_event)

        with tempfile.TemporaryDirectory(prefix="light3d_lux_") as tmp:
            in_path = Path(tmp) / "input.png"
            out_path = Path(tmp) / "mesh.glb"
            Image.fromarray(image.rgb_on_gray, mode="RGB").save(in_path)

            device = "vulkan" if preset.id != "high" else "auto"
            cmd = [
                cli,
                "run",
                "triposr",
                "--device",
                device,
                "--model-path",
                str(gguf),
                "--source",
                str(in_path),
                "--output",
                str(out_path),
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            while proc.poll() is None:
                if cancel_event.is_set():
                    proc.terminate()
                    check_cancelled(cancel_event)
                time.sleep(0.25)

            if proc.returncode != 0 or not out_path.exists():
                stderr = (proc.stderr.read() if proc.stderr else "").strip()
                raise RuntimeError(f"lux3d-cli failed (code {proc.returncode}): {stderr[:400]}")

            progress("extract", 80.0, "Loading reconstructed GLB mesh…")
            loaded = trimesh.load(str(out_path), force="mesh")
            if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
                raise RuntimeError("lux3d-cli returned an empty mesh.")

        return RawMeshResult(
            mesh=loaded,
            engine_id=self.id,
            projection_mode="box_atlas",
            metadata={
                "gguf_file": gguf.name,
                "inference_ms": int((time.monotonic() - t0) * 1000),
            },
        )
