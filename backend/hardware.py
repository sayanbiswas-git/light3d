"""Hardware profiling, execution-provider selection, and memory budgeting.

Specifically tuned for low-VRAM / 8GB RAM Windows laptops such as:
  CPU: AMD Ryzen 5 5600H (6C / 12T)
  GPU: AMD Radeon RX 6500M (4GB VRAM)
  RAM: 8GB
  OS:  Windows 11
"""

from __future__ import annotations

import gc
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

import psutil


@dataclass
class GpuInfo:
    name: str = "CPU Only"
    vendor: str = "unknown"
    vram_mb: int = 0
    driver: str = ""
    is_discrete: bool = False


@dataclass
class HardwarePreset:
    id: str
    label: str
    description: str
    mc_resolution: int
    nerf_chunk_size: int
    sculpt_resolution: int
    target_triangles: int
    texture_size: int
    cpu_threads: int
    release_encoder_early: bool
    prefer_fp16: bool


PRESETS: dict[str, HardwarePreset] = {
    "low_mem": HardwarePreset(
        id="low_mem",
        label="4GB Safe",
        description="Tuned for 4GB VRAM & 8GB RAM (e.g. RX 6500M). Chunked evaluation with aggressive memory release.",
        mc_resolution=128,
        nerf_chunk_size=16384,
        sculpt_resolution=128,
        target_triangles=8000,
        texture_size=512,
        cpu_threads=max(1, (os.cpu_count() or 4) - 2),
        release_encoder_early=True,
        prefer_fp16=True,
    ),
    "balanced": HardwarePreset(
        id="balanced",
        label="Balanced",
        description="Good geometry quality and speed for 4–6GB VRAM or 8–16GB RAM systems.",
        mc_resolution=160,
        nerf_chunk_size=32768,
        sculpt_resolution=160,
        target_triangles=16000,
        texture_size=1024,
        cpu_threads=max(1, (os.cpu_count() or 4) - 1),
        release_encoder_early=True,
        prefer_fp16=True,
    ),
    "high": HardwarePreset(
        id="high",
        label="High Detail",
        description="Sharper silhouettes and denser meshes. Recommended for 6GB+ VRAM and 16GB+ RAM.",
        mc_resolution=224,
        nerf_chunk_size=65536,
        sculpt_resolution=200,
        target_triangles=35000,
        texture_size=1024,
        cpu_threads=max(1, os.cpu_count() or 4),
        release_encoder_early=True,
        prefer_fp16=False,
    ),
}


@dataclass
class HardwareProfile:
    os_name: str
    os_version: str
    cpu_name: str
    cpu_physical_cores: int
    cpu_logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    gpus: list[GpuInfo] = field(default_factory=list)
    primary_gpu: GpuInfo = field(default_factory=GpuInfo)
    available_providers: list[str] = field(default_factory=list)
    recommended_provider: str = "CPUExecutionProvider"
    recommended_preset: str = "low_mem"
    has_lux3d_cli: bool = False
    lux3d_path: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["presets"] = {k: asdict(v) for k, v in PRESETS.items()}
        data["live"] = get_live_memory_stats()
        return data


def _detect_cpu_name() -> str:
    system = platform.system()
    if system == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _infer_vendor(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("amd", "radeon", "ryzen")):
        return "amd"
    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
        return "nvidia"
    if "intel" in low or "iris" in low or "arc " in low:
        return "intel"
    if "apple" in low or "m1" in low or "m2" in low or "m3" in low or "m4" in low:
        return "apple"
    return "unknown"


def _detect_gpus() -> list[GpuInfo]:
    gpus: list[GpuInfo] = []
    system = platform.system()

    if system == "Windows":
        try:
            ps_cmd = (
                "Get-CimInstance Win32_VideoController | "
                "ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)|$($_.DriverVersion)\" }"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                parts = line.strip().split("|")
                if not parts or not parts[0].strip():
                    continue
                name = parts[0].strip()
                raw_ram = int(parts[1]) if len(parts) > 1 and parts[1].strip().isdigit() else 0
                driver = parts[2].strip() if len(parts) > 2 else ""
                vram_mb = int(raw_ram / (1024 * 1024)) if raw_ram > 0 else 0
                vendor = _infer_vendor(name)
                # Win32_VideoController caps AdapterRAM at 4GB (uint32); note discrete AMD/NVIDIA
                is_discrete = any(
                    k in name.lower()
                    for k in ("rx ", "radeon rx", "rtx", "gtx", "arc ", "quadro", "pro w")
                )
                gpus.append(GpuInfo(name=name, vendor=vendor, vram_mb=vram_mb, driver=driver, is_discrete=is_discrete))
        except Exception:
            pass
    elif system == "Linux":
        # Check nvidia-smi first if present
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                    stderr=subprocess.DEVNULL,
                )
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        gpus.append(
                            GpuInfo(
                                name=parts[0],
                                vendor="nvidia",
                                vram_mb=int(float(parts[1])),
                                driver=parts[2] if len(parts) > 2 else "",
                                is_discrete=True,
                            )
                        )
            except Exception:
                pass
        # Fallback to lspci
        if not gpus and shutil.which("lspci"):
            try:
                out = subprocess.check_output(["lspci"], text=True, timeout=3, stderr=subprocess.DEVNULL)
                for line in out.splitlines():
                    if any(k in line for k in ("VGA compatible controller", "3D controller", "Display controller")):
                        name = line.split(":", 2)[-1].strip()
                        vendor = _infer_vendor(name)
                        is_discrete = any(k in name.lower() for k in ("rx ", "rtx", "gtx", "radeon pro", "arc "))
                        gpus.append(GpuInfo(name=name, vendor=vendor, vram_mb=0, is_discrete=is_discrete))
            except Exception:
                pass

    return gpus


def _pick_primary_gpu(gpus: list[GpuInfo]) -> GpuInfo:
    if not gpus:
        return GpuInfo()
    discrete = [g for g in gpus if g.is_discrete]
    if discrete:
        return max(discrete, key=lambda g: g.vram_mb)
    return max(gpus, key=lambda g: g.vram_mb)


def _detect_ort_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]


def _choose_recommended_provider(providers: list[str], primary_gpu: GpuInfo) -> str:
    # Windows AMD RX 6500M / Intel / general DX12 GPUs excel with DirectML
    if "DmlExecutionProvider" in providers:
        return "DmlExecutionProvider"
    if "CUDAExecutionProvider" in providers and primary_gpu.vendor == "nvidia":
        return "CUDAExecutionProvider"
    if "ROCMExecutionProvider" in providers and primary_gpu.vendor == "amd":
        return "ROCMExecutionProvider"
    if "CoreMLExecutionProvider" in providers:
        return "CoreMLExecutionProvider"
    return "CPUExecutionProvider"


_GPU_ERROR_MARKERS = (
    "887a0007",
    "887a0005",
    "887a0006",
    "dmlcommandrecorder",
    "dmlexecutionprovider",
    "dxgi_error",
    "gpu will not respond",
    "device removed",
    "device reset",
    "out of memory",
    "failed to allocate",
    "invalid/nan",
    "degenerate triplane",
    "non-finite",
)


def is_gpu_runtime_error(exc: Exception) -> bool:
    """Detect DirectML/DXGI TDR resets (e.g. 0x887A0007) or GPU OOM failures."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _GPU_ERROR_MARKERS)


def build_session_options(preset: HardwarePreset, provider: str | None = None):
    """Create memory-conscious ONNX Runtime session options and provider list."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False  # Prevents arena ballooning on 8GB RAM laptops
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = preset.cpu_threads
    opts.inter_op_num_threads = 1

    avail = ort.get_available_providers()
    target = provider or ("DmlExecutionProvider" if "DmlExecutionProvider" in avail else "CPUExecutionProvider")

    ordered: list[Any] = []
    if target == "DmlExecutionProvider" and "DmlExecutionProvider" in avail:
        # ORT_ENABLE_BASIC avoids unstable graph fusions that trigger 887A0007 on AMD RDNA2/DirectML
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        ordered.append(("DmlExecutionProvider", {"device_id": 0}))
        ordered.append("CPUExecutionProvider")
    elif target == "CUDAExecutionProvider" and "CUDAExecutionProvider" in avail:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        ordered.append(("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}))
        ordered.append("CPUExecutionProvider")
    elif target == "ROCMExecutionProvider" and "ROCMExecutionProvider" in avail:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        ordered.append("ROCMExecutionProvider")
        ordered.append("CPUExecutionProvider")
    elif target == "CoreMLExecutionProvider" and "CoreMLExecutionProvider" in avail:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        ordered.append("CoreMLExecutionProvider")
        ordered.append("CPUExecutionProvider")
    else:
        # Measured on triplane_q8.onnx (CPU):
        #   ORT_ENABLE_ALL  -> 1,905 MB peak RSS (24.4s)
        #   ORT_ENABLE_BASIC->   859 MB peak RSS (23.8s)
        #   ORT_DISABLE_ALL ->   652 MB peak RSS (39.4s)
        if preset.id == "low_mem":
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        else:
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        ordered.append("CPUExecutionProvider")

    return opts, ordered


def run_with_provider_fallback(
    model_path: Any,
    preset: HardwarePreset,
    provider: str | None,
    run_fn: Any,
    on_fallback: Any | None = None,
):
    """Run an ONNX Runtime session callback, auto-retrying on CPU if DirectML/GPU resets."""
    import onnxruntime as ort

    attempts = [provider]
    if provider != "CPUExecutionProvider":
        attempts.append("CPUExecutionProvider")

    last_exc: Exception | None = None
    for idx, prov in enumerate(attempts):
        opts, providers = build_session_options(preset, prov)
        sess = None
        try:
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
            active_provider = sess.get_providers()[0]
            return run_fn(sess, active_provider), active_provider
        except Exception as exc:
            last_exc = exc
            can_retry_cpu = idx == 0 and len(attempts) > 1 and prov != "CPUExecutionProvider" and is_gpu_runtime_error(exc)
            if not can_retry_cpu:
                raise
            if on_fallback:
                on_fallback(str(exc))
        finally:
            if sess is not None:
                del sess
            reclaim_memory()

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("ONNX inference failed unexpectedly.")


def get_live_memory_stats() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    return {
        "ram_used_gb": round((vm.total - vm.available) / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_percent": round(vm.percent, 1),
        "app_rss_mb": round(proc.memory_info().rss / (1024**2), 1),
        "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
    }


def reclaim_memory() -> None:
    """Explicitly release Python objects and unused buffers between pipeline stages."""
    gc.collect()


_cached_profile: HardwareProfile | None = None


def get_hardware_profile(force_refresh: bool = False) -> HardwareProfile:
    global _cached_profile
    if _cached_profile is not None and not force_refresh:
        vm = psutil.virtual_memory()
        _cached_profile.ram_available_gb = round(vm.available / (1024**3), 2)
        return _cached_profile

    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_avail_gb = round(vm.available / (1024**3), 2)

    gpus = _detect_gpus()
    primary = _pick_primary_gpu(gpus)
    providers = _detect_ort_providers()
    rec_provider = _choose_recommended_provider(providers, primary)

    # Determine conservative safe preset based on real RAM/VRAM budget
    vram_gb = primary.vram_mb / 1024.0 if primary.vram_mb else 0.0
    if ram_total_gb <= 10.5 or (0 < vram_gb <= 4.5):
        rec_preset = "low_mem"
    elif ram_total_gb <= 18.0 or (0 < vram_gb <= 7.0):
        rec_preset = "balanced"
    else:
        rec_preset = "high"

    lux3d_path = shutil.which("lux3d-cli") or shutil.which("lux3d-cli.exe")

    notes: list[str] = []
    if primary.vendor == "amd" and platform.system() == "Windows":
        if "DmlExecutionProvider" in providers:
            notes.append("DirectML active for AMD GPU acceleration on Windows 11.")
        else:
            notes.append("Install onnxruntime-directml to accelerate AMD Radeon GPUs via DirectX 12.")
    if ram_total_gb <= 10.5:
        notes.append("8GB-class RAM detected: early encoder unloading and chunked NeRF queries enabled.")
    if 0 < vram_gb <= 4.5:
        notes.append("4GB VRAM detected: '4GB Safe' preset recommended with FP16 ONNX weights where available.")
    if rec_provider == "CPUExecutionProvider":
        notes.append("Running on CPUExecutionProvider. Instant Sculpt 3D runs in ~1–2s; neural models remain usable.")

    _cached_profile = HardwareProfile(
        os_name=platform.system(),
        os_version=platform.release(),
        cpu_name=_detect_cpu_name(),
        cpu_physical_cores=psutil.cpu_count(logical=False) or 2,
        cpu_logical_cores=psutil.cpu_count(logical=True) or 4,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_avail_gb,
        gpus=gpus,
        primary_gpu=primary,
        available_providers=providers,
        recommended_provider=rec_provider,
        recommended_preset=rec_preset,
        has_lux3d_cli=lux3d_path is not None,
        lux3d_path=lux3d_path,
        notes=notes,
    )
    return _cached_profile
