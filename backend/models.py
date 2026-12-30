"""Local model catalog and explicit user-triggered downloader.

No model is ever downloaded silently at startup. Everything lives inside
`<project_root>/models/` and runs 100% offline once downloaded.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


@dataclass(frozen=True)
class ModelFileSpec:
    filename: str
    url: str
    expected_bytes: int
    sha256: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    category: str  # "bg_removal" | "depth" | "image_to_3d"
    license: str
    size_label: str
    total_bytes: int
    ram_hint: str
    vram_hint: str
    description: str
    source_repo: str
    recommended_for_low_end: bool
    files: tuple[ModelFileSpec, ...] = ()
    external_only: bool = False
    install_guide: str = ""
    local_dir_name: str = ""


MODEL_CATALOG: dict[str, ModelSpec] = {
    "u2netp": ModelSpec(
        id="u2netp",
        name="U²-Netp Background Remover",
        category="bg_removal",
        license="Apache-2.0",
        size_label="4.7 MB",
        total_bytes=4_574_861,
        ram_hint="~120 MB",
        vram_hint="~150 MB",
        description="Tiny, fast foreground segmentation model for stripping complex photo backgrounds locally.",
        source_repo="danielgatis/rembg",
        recommended_for_low_end=True,
        local_dir_name="u2netp",
        files=(
            ModelFileSpec(
                filename="u2netp.onnx",
                url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
                expected_bytes=4_574_861,
            ),
        ),
    ),
    "depth_anything_v2_small_q8": ModelSpec(
        id="depth_anything_v2_small_q8",
        name="Depth Anything V2 Small (INT8)",
        category="depth",
        license="Apache-2.0",
        size_label="27 MB",
        total_bytes=27_200_000,
        ram_hint="~280 MB",
        vram_hint="~250 MB",
        description="Compact quantized monocular depth estimator for crisp neural depth-to-3D relief & shell reconstruction.",
        source_repo="onnx-community/depth-anything-v2-small",
        recommended_for_low_end=True,
        local_dir_name="depth_anything_v2_small_q8",
        files=(
            ModelFileSpec(
                filename="model_quantized.onnx",
                url="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx",
                expected_bytes=27_200_000,
            ),
        ),
    ),
    "triposr_onnx": ModelSpec(
        id="triposr_onnx",
        name="TripoSR INT8 (ONNX · GPU/CPU)",
        category="image_to_3d",
        license="MIT",
        size_label="485 MB (INT8 Q8)",
        total_bytes=484_845_236,
        ram_hint="~1.5–1.9 GB peak",
        vram_hint="~0.9–1.5 GB (4GB safe)",
        description="Full 360° single-image-to-mesh neural model (MIT, block-32 INT8 weight-only, 99.1% occupancy fidelity). No GridSample op inside ONNX for smooth AMD DirectML GPU execution.",
        source_repo="cgb/triposr-onnx-webgpu",
        recommended_for_low_end=True,
        local_dir_name="triposr_onnx",
        files=(
            ModelFileSpec(
                filename="decoder.onnx",
                url="https://huggingface.co/cgb/triposr-onnx-webgpu/resolve/main/decoder.onnx",
                expected_bytes=173_796,
            ),
            ModelFileSpec(
                filename="triplane_q8.onnx",
                url="https://huggingface.co/cgb/triposr-onnx-webgpu/resolve/main/triplane_q8.onnx",
                expected_bytes=885_712,
            ),
            ModelFileSpec(
                filename="triplane_q8.onnx.data",
                url="https://huggingface.co/cgb/triposr-onnx-webgpu/resolve/main/triplane_q8.onnx.data",
                expected_bytes=483_785_728,
            ),
        ),
    ),
    "triposr_gguf": ModelSpec(
        id="triposr_gguf",
        name="TripoSR GGUF (Q8_0 / Q6_K · Lux3D)",
        category="image_to_3d",
        license="MIT",
        size_label="325–419 MB",
        total_bytes=449_000_000,
        ram_hint="~1.2 GB",
        vram_hint="~0.9–1.4 GB",
        description="Ultra-compact quantized single-file TripoSR weights for Vulkan/WGPU/CPU via external lux3d-cli binary.",
        source_repo="oxide-lab/TripoSR-GGUF",
        recommended_for_low_end=True,
        external_only=True,
        local_dir_name="triposr_gguf",
        install_guide=(
            "Download triposr-q8_0.gguf (419 MB) or triposr-q6_k.gguf (325 MB) from "
            "https://huggingface.co/oxide-lab/TripoSR-GGUF into models/triposr_gguf/ "
            "and place lux3d-cli on your PATH. Light3D will automatically detect and enable it."
        ),
    ),
}


@dataclass
class DownloadState:
    model_id: str
    status: str = "idle"  # idle | downloading | completed | failed | cancelled
    progress: float = 0.0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    current_file: str = ""
    speed_mb_s: float = 0.0
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "status": self.status,
            "progress": round(self.progress, 2),
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "current_file": self.current_file,
            "speed_mb_s": round(self.speed_mb_s, 2),
            "error": self.error,
        }


class ModelManager:
    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._downloads: dict[str, DownloadState] = {}

    def model_path(self, model_id: str) -> Path:
        spec = MODEL_CATALOG[model_id]
        return self.models_dir / (spec.local_dir_name or spec.id)

    def find_gguf_file(self) -> Path | None:
        d = self.model_path("triposr_gguf")
        if not d.exists():
            return None
        for preferred in ("triposr-q8_0.gguf", "triposr-q6_k.gguf", "triposr-q5_k.gguf", "triposr-q4_k.gguf"):
            candidate = d / preferred
            if candidate.exists() and candidate.stat().st_size > 1_000_000:
                return candidate
        for candidate in sorted(d.glob("*.gguf")):
            if candidate.stat().st_size > 1_000_000:
                return candidate
        return None

    def is_installed(self, model_id: str) -> bool:
        spec = MODEL_CATALOG.get(model_id)
        if not spec:
            return False
        d = self.model_path(model_id)
        if spec.external_only:
            return self.find_gguf_file() is not None
        if not d.exists():
            return False
        # TripoSR supports Q8 INT8 (485 MB, preferred), legacy FP16, and legacy FP32 pairs
        if model_id == "triposr_onnx":
            has_q8 = (
                (d / "triplane_q8.onnx").exists()
                and (d / "triplane_q8.onnx.data").exists()
                and (d / "decoder.onnx").exists()
            )
            has_fp16 = (d / "triplane_fp16.onnx").exists() and (d / "nerf.onnx").exists()
            has_fp32 = (
                (d / "triplane.onnx").exists()
                and (d / "triplane.onnx_data").exists()
                and (d / "nerf.onnx").exists()
            )
            return has_q8 or has_fp16 or has_fp32
        return all((d / f.filename).exists() and (d / f.filename).stat().st_size > 0 for f in spec.files)

    def has_q8_triposr(self) -> bool:
        d = self.model_path("triposr_onnx")
        return (
            (d / "triplane_q8.onnx").exists()
            and (d / "triplane_q8.onnx.data").exists()
            and (d / "decoder.onnx").exists()
        )

    def has_fp16_triposr(self) -> bool:
        d = self.model_path("triposr_onnx")
        return (d / "triplane_fp16.onnx").exists() and (d / "triplane_fp16.onnx_data").exists()

    def disk_usage_bytes(self, model_id: str) -> int:
        d = self.model_path(model_id)
        if not d.exists():
            return 0
        total = 0
        for p in d.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def list_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            dl_map = {k: v.to_dict() for k, v in self._downloads.items()}
        for spec in MODEL_CATALOG.values():
            installed = self.is_installed(spec.id)
            usage = self.disk_usage_bytes(spec.id)
            item = {
                "id": spec.id,
                "name": spec.name,
                "category": spec.category,
                "license": spec.license,
                "size_label": spec.size_label,
                "total_bytes": spec.total_bytes,
                "ram_hint": spec.ram_hint,
                "vram_hint": spec.vram_hint,
                "description": spec.description,
                "source_repo": spec.source_repo,
                "recommended_for_low_end": spec.recommended_for_low_end,
                "external_only": spec.external_only,
                "install_guide": spec.install_guide,
                "installed": installed,
                "disk_bytes": usage,
                "local_path": str(self.model_path(spec.id)),
                "download": dl_map.get(spec.id, {"model_id": spec.id, "status": "idle", "progress": 0.0}),
            }
            if spec.id == "triposr_onnx":
                item["has_q8"] = self.has_q8_triposr()
                item["has_fp16"] = self.has_fp16_triposr()
            if spec.id == "triposr_gguf":
                gguf = self.find_gguf_file()
                item["gguf_file"] = str(gguf) if gguf else None
            out.append(item)
        return out

    def start_download(self, model_id: str) -> dict[str, Any]:
        if model_id not in MODEL_CATALOG:
            raise KeyError(f"Unknown model: {model_id}")
        spec = MODEL_CATALOG[model_id]
        if spec.external_only:
            raise ValueError(f"{spec.name} is downloaded manually. See install guide.")

        with self._lock:
            existing = self._downloads.get(model_id)
            if existing and existing.status == "downloading":
                return existing.to_dict()
            state = DownloadState(
                model_id=model_id,
                status="downloading",
                total_bytes=spec.total_bytes,
            )
            self._downloads[model_id] = state

        thread = threading.Thread(target=self._download_worker, args=(spec, state), daemon=True)
        thread.start()
        return state.to_dict()

    def cancel_download(self, model_id: str) -> bool:
        with self._lock:
            state = self._downloads.get(model_id)
            if not state or state.status != "downloading":
                return False
            state.cancel_event.set()
            return True

    def delete_model(self, model_id: str) -> bool:
        if model_id not in MODEL_CATALOG:
            raise KeyError(f"Unknown model: {model_id}")
        self.cancel_download(model_id)
        d = self.model_path(model_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        with self._lock:
            self._downloads.pop(model_id, None)
        return True

    def _download_worker(self, spec: ModelSpec, state: DownloadState) -> None:
        target_dir = self.model_path(spec.id)
        target_dir.mkdir(parents=True, exist_ok=True)
        completed_bytes = 0
        start_time = time.monotonic()

        try:
            # First gather accurate sizes via HEAD when possible
            expected_total = sum(f.expected_bytes for f in spec.files)
            state.total_bytes = max(expected_total, 1)

            for file_spec in spec.files:
                if state.cancel_event.is_set():
                    state.status = "cancelled"
                    return
                dest = target_dir / file_spec.filename
                tmp = target_dir / f"{file_spec.filename}.part"
                state.current_file = file_spec.filename

                # Skip already complete files
                if dest.exists() and dest.stat().st_size > 0 and file_spec.sha256:
                    if _sha256_file(dest) == file_spec.sha256:
                        completed_bytes += dest.stat().st_size
                        state.downloaded_bytes = completed_bytes
                        state.progress = min(100.0, (completed_bytes / state.total_bytes) * 100.0)
                        continue

                with requests.get(file_spec.url, stream=True, timeout=(15, 60)) as resp:
                    resp.raise_for_status()
                    content_len = int(resp.headers.get("Content-Length") or file_spec.expected_bytes or 0)
                    if content_len > file_spec.expected_bytes and spec.files:
                        state.total_bytes += content_len - file_spec.expected_bytes
                    hasher = hashlib.sha256() if file_spec.sha256 else None
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 512):
                            if state.cancel_event.is_set():
                                fh.close()
                                tmp.unlink(missing_ok=True)
                                state.status = "cancelled"
                                return
                            if not chunk:
                                continue
                            fh.write(chunk)
                            if hasher:
                                hasher.update(chunk)
                            completed_bytes += len(chunk)
                            state.downloaded_bytes = completed_bytes
                            elapsed = max(time.monotonic() - start_time, 0.001)
                            state.speed_mb_s = (completed_bytes / (1024 * 1024)) / elapsed
                            state.progress = min(99.5, (completed_bytes / max(state.total_bytes, 1)) * 100.0)

                    if hasher and hasher.hexdigest() != file_spec.sha256:
                        tmp.unlink(missing_ok=True)
                        raise ValueError(f"SHA-256 mismatch for {file_spec.filename}")

                tmp.replace(dest)

            state.status = "completed"
            state.progress = 100.0
            state.current_file = ""
        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
