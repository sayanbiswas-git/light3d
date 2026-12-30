"""Light3D local FastAPI backend server."""

from __future__ import annotations

import base64
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import __app_name__, __version__
from backend.engines import (
    DepthAnythingEngine,
    GenerationCancelled,
    GenerationOptions,
    InstantSculptEngine,
    Lux3DGGUFEngine,
    ReconstructionEngine,
    TripoSROnnxEngine,
)
from backend.hardware import (
    PRESETS,
    get_hardware_profile,
    get_live_memory_stats,
    reclaim_memory,
)
from backend.mesh_ops import create_obj_bundle_zip, optimize_and_export
from backend.models import ModelManager
from backend.preprocess import preprocess_image

if getattr(sys, "frozen", False):
    ROOT_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    DATA_DIR = Path(sys.executable).resolve().parent
else:
    ROOT_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = ROOT_DIR

FRONTEND_DIR = ROOT_DIR / "frontend"
SAMPLES_DIR = ROOT_DIR / "samples"
MODELS_DIR = DATA_DIR / "models"
OUTPUTS_DIR = DATA_DIR / "outputs"
SETTINGS_FILE = DATA_DIR / "settings.json"

for _d in (MODELS_DIR, OUTPUTS_DIR, SAMPLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_ASSET_FILES = {
    "model.glb",
    "model.obj",
    "model.mtl",
    "model.ply",
    "model.stl",
    "albedo.png",
    "report.json",
    "thumb.png",
    "input.png",
    "cutout.png",
    "depth.png",
    "bundle_obj.zip",
}

SAMPLE_META = {
    "treasure_chest.png": {"label": "Treasure Chest", "hint": "Stylized game prop"},
    "companion_robot.png": {"label": "Companion Robot", "hint": "Rounded character toy"},
    "sun_shield.png": {"label": "Sun Shield", "hint": "Embossed relief emblem"},
}


def _safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", value):
        raise HTTPException(status_code=400, detail="Invalid identifier.")
    return value


def _load_settings() -> dict[str, Any]:
    hw = get_hardware_profile()
    defaults = {
        "default_preset": hw.recommended_preset,
        "default_engine": "sculpt",
        "default_bg_mode": "auto",
        "default_texture_size": 1024 if hw.ram_total_gb > 10 else 512,
        "default_target_triangles": PRESETS[hw.recommended_preset].target_triangles,
        "provider_override": None,
        "auto_open_output": False,
        "theme_backdrop": "studio_dark",
    }
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                defaults.update(saved)
        except Exception:
            pass
    return defaults


def _save_settings(data: dict[str, Any]) -> dict[str, Any]:
    current = _load_settings()
    allowed_keys = set(current.keys())
    for k, v in data.items():
        if k in allowed_keys:
            current[k] = v
    SETTINGS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


@dataclass
class JobState:
    job_id: str
    asset_id: str
    name: str
    engine_id: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Queued…"
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    peak_rss_mb: float = 0.0
    error: str | None = None
    report: dict[str, Any] | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        elapsed = (self.finished_at or time.time()) - self.created_at
        return {
            "job_id": self.job_id,
            "asset_id": self.asset_id,
            "name": self.name,
            "engine_id": self.engine_id,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 1),
            "message": self.message,
            "elapsed_sec": round(elapsed, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "error": self.error,
            "report": self.report,
        }


model_manager = ModelManager(MODELS_DIR)
engines: dict[str, ReconstructionEngine] = {
    "sculpt": InstantSculptEngine(),
    "depth_anything": DepthAnythingEngine(model_manager),
    "triposr_onnx": TripoSROnnxEngine(model_manager),
    "triposr_gguf": Lux3DGGUFEngine(model_manager),
}

_jobs_lock = threading.Lock()
_jobs: dict[str, JobState] = {}

app = FastAPI(title=f"{__app_name__} Local API", version=__version__)


class SettingsPayload(BaseModel):
    default_preset: str | None = None
    default_engine: str | None = None
    default_bg_mode: str | None = None
    default_texture_size: int | None = None
    default_target_triangles: int | None = None
    provider_override: str | None = None
    auto_open_output: bool | None = None
    theme_backdrop: str | None = None


def _run_generation_job(job: JobState, raw_bytes: bytes, options: GenerationOptions) -> None:
    proc = psutil.Process(os.getpid())
    peak_rss = proc.memory_info().rss / (1024**2)

    def update_progress(stage: str, pct: float, msg: str) -> None:
        nonlocal peak_rss
        cur_rss = proc.memory_info().rss / (1024**2)
        if cur_rss > peak_rss:
            peak_rss = cur_rss
        job.stage = stage
        job.progress = pct
        job.message = msg
        job.peak_rss_mb = peak_rss

    try:
        job.status = "running"
        preset = PRESETS.get(options.preset_id, PRESETS["low_mem"])
        engine = engines.get(options.engine_id)
        if engine is None:
            raise ValueError(f"Unknown engine: {options.engine_id}")
        avail, reason = engine.is_available()
        if not avail:
            raise RuntimeError(f"{engine.name} is unavailable: {reason}")

        u2netp_file = model_manager.model_path("u2netp") / "u2netp.onnx"
        update_progress("preprocess", 8.0, "Removing background & centering subject…")
        prep = preprocess_image(
            source=raw_bytes,
            bg_mode=options.bg_mode,
            output_size=512,
            foreground_fill=options.foreground_fill,
            u2netp_path=u2netp_file if u2netp_file.exists() else None,
            preset=preset,
            provider=options.provider_override,
        )
        if job.cancel_event.is_set():
            raise GenerationCancelled("Cancelled during preprocessing.")

        raw_mesh = engine.reconstruct(
            image=prep,
            options=options,
            preset=preset,
            progress=update_progress,
            cancel_event=job.cancel_event,
        )

        asset_dir = OUTPUTS_DIR / job.asset_id
        bundle = optimize_and_export(
            raw=raw_mesh,
            image=prep,
            options=options,
            asset_dir=asset_dir,
            progress=update_progress,
            input_bytes=raw_bytes,
        )

        # Persist human-friendly asset metadata
        total_sec = round(time.time() - job.created_at, 2)
        bundle.report["asset_id"] = job.asset_id
        bundle.report["name"] = job.name
        bundle.report["created_at"] = time.time()
        bundle.report["total_sec"] = total_sec
        bundle.report["peak_rss_mb"] = round(peak_rss, 1)
        (asset_dir / "report.json").write_text(json.dumps(bundle.report, indent=2), encoding="utf-8")

        job.report = bundle.report
        job.progress = 100.0
        job.stage = "done"
        job.status = "completed"
        job.message = f"Ready · {bundle.report['triangles']:,} tris · {total_sec:.1f}s"
        job.finished_at = time.time()
        job.peak_rss_mb = peak_rss
    except GenerationCancelled:
        job.status = "cancelled"
        job.stage = "cancelled"
        job.message = "Cancelled"
        job.finished_at = time.time()
        shutil.rmtree(OUTPUTS_DIR / job.asset_id, ignore_errors=True)
    except Exception as exc:
        job.status = "failed"
        job.stage = "error"
        job.error = str(exc)
        job.message = str(exc)
        job.finished_at = time.time()
        shutil.rmtree(OUTPUTS_DIR / job.asset_id, ignore_errors=True)
    finally:
        reclaim_memory()


def _resolve_input_bytes(file: UploadFile | None, sample_name: str | None) -> tuple[bytes, str]:
    if file is not None:
        raw = file.file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")
        stem = Path(file.filename or "asset").stem
        clean_name = re.sub(r"[^A-Za-z0-9 _-]+", "", stem).strip()[:40] or "asset"
        return raw, clean_name
    if sample_name:
        safe = Path(sample_name).name
        target = SAMPLES_DIR / safe
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample not found: {safe}")
        label = SAMPLE_META.get(safe, {}).get("label", Path(safe).stem.replace("_", " ").title())
        return target.read_bytes(), label
    raise HTTPException(status_code=400, detail="Provide either an image upload or a sample_name.")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {
        "ok": True,
        "app": __app_name__,
        "version": __version__,
        "live": get_live_memory_stats(),
    }


@app.get("/api/hardware")
def api_hardware() -> dict[str, Any]:
    return get_hardware_profile().to_dict()


@app.get("/api/live-stats")
def api_live_stats() -> dict[str, Any]:
    return get_live_memory_stats()


@app.get("/api/engines")
def api_engines() -> dict[str, Any]:
    return {"engines": [e.info() for e in engines.values()]}


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {"models": model_manager.list_models()}


@app.post("/api/models/{model_id}/download")
def api_model_download(model_id: str) -> dict[str, Any]:
    try:
        return model_manager.start_download(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/{model_id}/cancel")
def api_model_cancel(model_id: str) -> dict[str, Any]:
    ok = model_manager.cancel_download(model_id)
    return {"cancelled": ok}


@app.delete("/api/models/{model_id}")
def api_model_delete(model_id: str) -> dict[str, Any]:
    try:
        model_manager.delete_model(model_id)
        return {"deleted": True}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/models/triposr_onnx/optimize-fp16")
def api_optimize_triposr_fp16() -> dict[str, Any]:
    script = ROOT_DIR / "scripts" / "optimize_onnx.py"
    model_dir = model_manager.model_path("triposr_onnx")
    if not (model_dir / "triplane.onnx").exists():
        raise HTTPException(status_code=404, detail="triplane.onnx not found. Download TripoSR-ONNX first.")
    try:
        from backend.hardware import reclaim_memory as _rm

        res = subprocess.run(
            ["python3" if shutil.which("python3") else "python", str(script), "--model-dir", str(model_dir)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        _rm()
        if res.returncode != 0:
            raise HTTPException(status_code=500, detail=res.stderr.strip() or res.stdout.strip() or "FP16 conversion failed.")
        return {"ok": True, "output": res.stdout.strip()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/samples")
def api_samples() -> dict[str, Any]:
    items = []
    for p in sorted(SAMPLES_DIR.glob("*.png")):
        meta = SAMPLE_META.get(p.name, {})
        items.append(
            {
                "name": p.name,
                "label": meta.get("label", p.stem.replace("_", " ").title()),
                "hint": meta.get("hint", "Sample image"),
                "url": f"/api/samples/{p.name}",
            }
        )
    return {"samples": items}


@app.get("/api/samples/{filename}")
def api_sample_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    target = SAMPLES_DIR / safe
    if not target.exists():
        raise HTTPException(status_code=404, detail="Sample not found.")
    return FileResponse(target)


@app.post("/api/preprocess")
def api_preprocess(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    bg_mode: str = Form(default="auto"),
    foreground_fill: float = Form(default=0.84),
) -> dict[str, Any]:
    raw_bytes, name = _resolve_input_bytes(file, sample_name)
    hw = get_hardware_profile()
    preset = PRESETS[hw.recommended_preset]
    settings = _load_settings()
    u2netp_file = model_manager.model_path("u2netp") / "u2netp.onnx"
    prep = preprocess_image(
        source=raw_bytes,
        bg_mode=bg_mode,
        output_size=512,
        foreground_fill=foreground_fill,
        u2netp_path=u2netp_file if u2netp_file.exists() else None,
        preset=preset,
        provider=settings.get("provider_override"),
    )
    b64 = base64.b64encode(prep.preview_png_bytes()).decode("ascii")
    return {
        "name": name,
        "preview_data_url": f"data:image/png;base64,{b64}",
        "stats": prep.stats(),
    }


@app.post("/api/generate")
def api_generate(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    asset_name: str | None = Form(default=None),
    engine_id: str = Form(default="sculpt"),
    preset_id: str = Form(default="low_mem"),
    bg_mode: str = Form(default="auto"),
    foreground_fill: float = Form(default=0.84),
    grid_resolution: int = Form(default=128),
    depth_strength: float = Form(default=0.38),
    relief_mode: str = Form(default="symmetric"),
    detail_strength: float = Form(default=0.34),
    mc_threshold: float = Form(default=25.0),
    seed: int = Form(default=42),
    remove_floaters: bool = Form(default=True),
    smooth_iterations: int = Form(default=2),
    target_triangles: int = Form(default=8000),
    auto_ground: bool = Form(default=True),
    bake_texture: bool = Form(default=True),
    texture_size: int = Form(default=1024),
    normalize_size: float = Form(default=1.0),
) -> dict[str, Any]:
    raw_bytes, inferred_name = _resolve_input_bytes(file, sample_name)
    display_name = (asset_name or "").strip()[:48] or inferred_name
    if engine_id not in engines:
        raise HTTPException(status_code=400, detail=f"Unknown engine: {engine_id}")

    job_id = uuid.uuid4().hex[:12]
    ts_slug = time.strftime("%Y%m%d_%H%M%S")
    asset_id = f"{ts_slug}_{uuid.uuid4().hex[:6]}"

    settings = _load_settings()
    options = GenerationOptions(
        engine_id=engine_id,
        preset_id=preset_id if preset_id in PRESETS else "low_mem",
        bg_mode=bg_mode,
        foreground_fill=float(foreground_fill),
        grid_resolution=int(grid_resolution),
        depth_strength=float(depth_strength),
        relief_mode=relief_mode,
        detail_strength=float(detail_strength),
        mc_threshold=float(mc_threshold),
        seed=int(seed),
        remove_floaters=bool(remove_floaters),
        smooth_iterations=int(smooth_iterations),
        target_triangles=int(target_triangles),
        auto_ground=bool(auto_ground),
        bake_texture=bool(bake_texture),
        texture_size=int(texture_size),
        normalize_size=float(normalize_size),
        provider_override=settings.get("provider_override"),
    )

    job = JobState(job_id=job_id, asset_id=asset_id, name=display_name, engine_id=engine_id)
    with _jobs_lock:
        _jobs[job_id] = job

    t = threading.Thread(target=_run_generation_job, args=(job, raw_bytes, options), daemon=True)
    t.start()
    return job.to_dict()


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict[str, Any]:
    _safe_id(job_id)
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> dict[str, Any]:
    _safe_id(job_id)
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    job.cancel_event.set()
    return {"cancelled": True}


@app.get("/api/history")
def api_history() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for d in sorted(OUTPUTS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        report_file = d / "report.json"
        if not report_file.exists():
            continue
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        report.setdefault("asset_id", d.name)
        report["thumb_url"] = f"/api/assets/{d.name}/thumb.png"
        report["glb_url"] = f"/api/assets/{d.name}/model.glb"
        items.append(report)
    return {"items": items[:50]}


@app.delete("/api/history/{asset_id}")
def api_history_delete(asset_id: str) -> dict[str, Any]:
    _safe_id(asset_id)
    target = OUTPUTS_DIR / asset_id
    if not target.exists():
        raise HTTPException(status_code=404, detail="Asset not found.")
    shutil.rmtree(target, ignore_errors=True)
    return {"deleted": True}


@app.get("/api/assets/{asset_id}/{filename}")
def api_asset_file(asset_id: str, filename: str, download: bool = False) -> FileResponse:
    _safe_id(asset_id)
    if filename not in ALLOWED_ASSET_FILES:
        raise HTTPException(status_code=404, detail="File not allowed.")
    asset_dir = OUTPUTS_DIR / asset_id
    target = asset_dir / filename
    if filename == "bundle_obj.zip" and asset_dir.exists() and not target.exists():
        create_obj_bundle_zip(asset_dir, target)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Asset file not found.")

    media_map = {
        ".glb": "model/gltf-binary",
        ".obj": "text/plain; charset=utf-8",
        ".mtl": "text/plain; charset=utf-8",
        ".ply": "application/octet-stream",
        ".stl": "application/octet-stream",
        ".png": "image/png",
        ".json": "application/json",
        ".zip": "application/zip",
    }
    media = media_map.get(target.suffix.lower(), "application/octet-stream")
    headers = {"Content-Disposition": f'attachment; filename="{asset_id}_{filename}"'} if download else {}
    return FileResponse(target, media_type=media, headers=headers)


@app.post("/api/assets/{asset_id}/open-folder")
def api_open_asset_folder(asset_id: str) -> dict[str, Any]:
    _safe_id(asset_id)
    target = OUTPUTS_DIR / asset_id
    if not target.exists():
        raise HTTPException(status_code=404, detail="Asset folder not found.")
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif system == "Darwin":
            subprocess.Popen(["open", str(target)])
        elif shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(target)])
        else:
            return {"opened": False, "path": str(target)}
        return {"opened": True, "path": str(target)}
    except Exception:
        return {"opened": False, "path": str(target)}


@app.get("/api/settings")
def api_get_settings() -> dict[str, Any]:
    return _load_settings()


@app.post("/api/settings")
def api_update_settings(payload: SettingsPayload) -> dict[str, Any]:
    return _save_settings(payload.model_dump(exclude_none=True))


@app.exception_handler(Exception)
async def _unhandled_exception(_, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# Mount static SPA frontend last so /api/* takes precedence
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
