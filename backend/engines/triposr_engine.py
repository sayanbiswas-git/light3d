"""TripoSR-ONNX full 360° single-image-to-mesh engine.

Supports TWO local ONNX variants automatically:
  1. Preferred (lightweight, GPU-friendly): `cgb/triposr-onnx-webgpu` (MIT)
     - `triplane_q8.onnx` + `triplane_q8.onnx.data` (485 MB, block-32 INT8)
     - `decoder.onnx` (0.17 MB FP32, NO GridSample op -> avoids DirectML TDR hangs!)
     - Host-side vectorized bilinear triplane sampling (align_corners=False)
  2. Legacy fallback: `Heliosoph/triposr-onnx` (`triplane.onnx`/`triplane_fp16.onnx` + `nerf.onnx`)

Also fixes the canonical TripoSR coordinate frame:
  - Grid indexed strictly as (x, y, z) (`axis0=x, axis1=y, axis2=z`)
  - Proper rotation to glTF Y-up facing +Z: (x', y', z') = (y, z, x), det = +1
  - Clean `COLOR_0` vertex colors (zero blurry splat UV artifacts)
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from backend.engines.base import (
    GenerationOptions,
    ProgressCallback,
    RawMeshResult,
    ReconstructionEngine,
    check_cancelled,
)
from backend.hardware import HardwarePreset, reclaim_memory, run_with_provider_fallback
from backend.models import ModelManager
from backend.preprocess import PreprocessedImage


def _load_render_radius(config_path: Path) -> float:
    if not config_path.exists():
        return 0.87
    try:
        import yaml

        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if isinstance(cfg, dict):
            val = cfg.get("renderer", {}).get("radius")
            if isinstance(val, (int, float)) and 0.2 < val < 5.0:
                return float(val)
    except Exception:
        pass
    return 0.87


def _sample_plane_bilinear(plane: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """PyTorch grid_sample(..., align_corners=False) bilinear interpolation on CPU.

    plane: (C, H, W) float32
    u, v:  (N,) float32 in [-1, 1] (u=col, v=row)
    """
    _, h, w = plane.shape
    px = np.clip((u + 1.0) * 0.5 * w - 0.5, 0.0, w - 1.0)
    py = np.clip((v + 1.0) * 0.5 * h - 0.5, 0.0, h - 1.0)
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (px - x0).astype(np.float32)
    wy = (py - y0).astype(np.float32)

    v00 = plane[:, y0, x0]
    v01 = plane[:, y0, x1]
    v10 = plane[:, y1, x0]
    v11 = plane[:, y1, x1]
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return (top * (1.0 - wy) + bot * wy).T  # (N, C)


def _sample_triplane_features(triplane: np.ndarray, xyz: np.ndarray, radius: float) -> np.ndarray:
    """Sample TripoSR canonical (x, y), (x, z), (y, z) planes -> (N, 120) float32."""
    p = xyz / radius
    f_xy = _sample_plane_bilinear(triplane[0], p[:, 0], p[:, 1])
    f_xz = _sample_plane_bilinear(triplane[1], p[:, 0], p[:, 2])
    f_yz = _sample_plane_bilinear(triplane[2], p[:, 1], p[:, 2])
    return np.concatenate([f_xy, f_xz, f_yz], axis=-1).astype(np.float32)


def _encode_triplane_isolated(
    triplane_path: Path,
    arr: np.ndarray,
    preset: HardwarePreset,
    provider_override: str | None,
    progress: ProgressCallback,
    cancel_event: threading.Event,
) -> tuple[np.ndarray, str]:
    """Run triplane encoding in a short-lived worker process so the OS reclaims all memory."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory(prefix="light3d_enc_") as tmp:
        in_file = Path(tmp) / "input.npy"
        out_file = Path(tmp) / "triplane.npy"
        np.save(in_file, arr)

        if getattr(sys, "frozen", False):
            cmd = [
                sys.executable,
                "--triplane-worker",
                "--model",
                str(triplane_path),
                "--input",
                str(in_file),
                "--output",
                str(out_file),
                "--preset",
                preset.id,
                "--provider",
                provider_override or "",
            ]
        else:
            cmd = [
                sys.executable,
                "-m",
                "backend.engines.triplane_worker",
                "--model",
                str(triplane_path),
                "--input",
                str(in_file),
                "--output",
                str(out_file),
                "--preset",
                preset.id,
                "--provider",
                provider_override or "",
            ]

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        root_dir = str(Path(__file__).resolve().parent.parent.parent)
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=root_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=creation_flags,
            )
            used_prov = provider_override or "CPUExecutionProvider"
            while proc.poll() is None:
                if cancel_event.is_set():
                    proc.terminate()
                    check_cancelled(cancel_event)
                if proc.stdout:
                    line = proc.stdout.readline().strip()
                    if line.startswith("PROVIDER:"):
                        used_prov = line.split(":", 1)[1]
                        progress("inference", 24.0, f"Encoding image to 3D triplane ({used_prov})…")
                    elif line.startswith("FALLBACK:"):
                        progress("inference", 22.0, "DirectML GPU reset on encoder — retrying on CPU…")
                    elif line.startswith("DONE:"):
                        used_prov = line.split(":", 1)[1]
                    elif line == "":
                        time.sleep(0.05)
                else:
                    time.sleep(0.2)

            # Drain remaining stdout/stderr
            rem_out, rem_err = proc.communicate(timeout=5)
            for line in (rem_out or "").splitlines():
                if line.startswith("DONE:"):
                    used_prov = line.split(":", 1)[1]

            if proc.returncode == 0 and out_file.exists():
                triplane = np.load(out_file).astype(np.float32)
                if np.all(np.isfinite(triplane)) and float(np.std(triplane)) >= 1e-5:
                    return triplane, used_prov
                raise RuntimeError("DirectML returned invalid/NaN triplane from worker")

            raise RuntimeError((rem_err or "").strip() or f"Encoder worker exited with code {proc.returncode}")
        except Exception as exc:
            # Propagate cancellation cleanly; otherwise fall back to in-process execution
            check_cancelled(cancel_event)
            progress("inference", 22.0, f"Worker fallback ({str(exc)[:60]})…")

            def _run_encoder(sess, active_prov):
                progress("inference", 26.0, f"Encoding image to 3D triplane ({active_prov})…")
                check_cancelled(cancel_event)
                in_name = sess.get_inputs()[0].name
                out = sess.run(None, {in_name: arr})[0].astype(np.float32)
                if not np.all(np.isfinite(out)) or float(np.std(out)) < 1e-5:
                    raise RuntimeError(f"DirectML returned invalid/NaN triplane on {active_prov}")
                return out

            return run_with_provider_fallback(
                triplane_path,
                preset,
                provider_override,
                _run_encoder,
                on_fallback=lambda _err: progress("inference", 22.0, "DirectML GPU reset on encoder — retrying on CPU…"),
            )


class TripoSROnnxEngine(ReconstructionEngine):
    id = "triposr_onnx"
    name = "TripoSR INT8 (ONNX)"
    tagline = "485 MB · Full 360° Neural"
    description = (
        "Lightweight MIT-licensed 360° single-image-to-mesh neural model. Uses the 485 MB "
        "block-32 INT8 encoder (99.1% fidelity vs FP32) and GridSample-free decoder for low "
        "RAM/VRAM usage on AMD DirectML GPUs and CPUs."
    )
    requires_model = "triposr_onnx"
    supports_360_hallucination = True
    vram_hint = "~0.9–1.5 GB"
    speed_hint = "~12–28 sec"

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def is_available(self) -> tuple[bool, str]:
        if self.model_manager.is_installed(self.requires_model):
            if self.model_manager.has_q8_triposr():
                return True, "INT8 Q8 (485 MB) · Ready offline"
            if self.model_manager.has_fp16_triposr():
                return True, "Legacy FP16 · Ready offline"
            return True, "Legacy FP32 · Ready offline"
        return False, "Model not downloaded (485 MB)"

    def reconstruct(
        self,
        image: PreprocessedImage,
        options: GenerationOptions,
        preset: HardwarePreset,
        progress: ProgressCallback,
        cancel_event: threading.Event,
    ) -> RawMeshResult:
        model_dir = self.model_manager.model_path(self.requires_model)
        use_q8 = self.model_manager.has_q8_triposr()

        if use_q8:
            triplane_path = model_dir / "triplane_q8.onnx"
            decoder_path = model_dir / "decoder.onnx"
            weights_precision = "int8_q8"
        elif preset.prefer_fp16 and (model_dir / "triplane_fp16.onnx").exists():
            triplane_path = model_dir / "triplane_fp16.onnx"
            decoder_path = model_dir / "nerf_fp16.onnx" if (model_dir / "nerf_fp16.onnx").exists() else model_dir / "nerf.onnx"
            weights_precision = "fp16"
        else:
            triplane_path = model_dir / "triplane.onnx"
            decoder_path = model_dir / "nerf.onnx"
            weights_precision = "fp32"

        if not triplane_path.exists() or not decoder_path.exists():
            raise FileNotFoundError(
                "TripoSR-ONNX weights are not installed. Open Models Manager to download the 485 MB INT8 model."
            )

        t0 = time.monotonic()
        radius = _load_render_radius(model_dir / "config.yaml")
        grid_res = int(np.clip(options.grid_resolution or preset.mc_resolution, 96, 256))
        chunk_size = int(max(4096, preset.nerf_chunk_size))

        # Step 1: Encode 512x512 RGB (composited on mid-gray #808080) -> [1, 3, 40, 64, 64]
        # Run in an ephemeral worker subprocess so Windows/Linux immediately reclaims
        # 100% of ONNX Runtime & DirectML memory once the tiny ~1.9 MB triplane is saved.
        progress("inference", 16.0, f"Encoding image in isolated worker ({weights_precision.upper()})…")
        check_cancelled(cancel_event)

        arr = (image.rgb_on_gray.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...].astype(np.float32)
        triplane_batch, used_provider = _encode_triplane_isolated(
            triplane_path=triplane_path,
            arr=arr,
            preset=preset,
            provider_override=options.provider_override,
            progress=progress,
            cancel_event=cancel_event,
        )
        triplane = triplane_batch[0]  # (3, 40, 64, 64)

        # Step 2: Evaluate 3D density grid in exact (x, y, z) indexing order
        progress("inference", 42.0, f"Sampling {grid_res}³ density field (chunk {chunk_size:,})…")
        check_cancelled(cancel_event)

        coords = np.linspace(-radius, radius, grid_res, dtype=np.float32)
        gy, gz = np.meshgrid(coords, coords, indexing="ij")
        yz_flat = np.stack([gy, gz], axis=-1).reshape(-1, 2)  # (R^2, 2)
        pts_per_slice = yz_flat.shape[0]

        def _run_decoder_pipeline(dec_sess, dec_prov):
            density_grid = np.empty((grid_res, grid_res, grid_res), dtype=np.float32)
            for xi, x_val in enumerate(coords):
                check_cancelled(cancel_event)
                slice_xyz = np.empty((pts_per_slice, 3), dtype=np.float32)
                slice_xyz[:, 0] = x_val
                slice_xyz[:, 1:] = yz_flat

                d_slice = np.empty(pts_per_slice, dtype=np.float32)
                for start in range(0, pts_per_slice, chunk_size):
                    sub = slice_xyz[start : start + chunk_size]
                    if use_q8:
                        feat = _sample_triplane_features(triplane, sub, radius)
                        d_out = dec_sess.run(None, {"features": feat})[0]
                    else:
                        d_out = dec_sess.run(None, {"triplane": triplane_batch, "xyz": sub})[0]
                    d_slice[start : start + sub.shape[0]] = np.asarray(d_out, dtype=np.float32).reshape(-1)
                density_grid[xi] = d_slice.reshape(grid_res, grid_res)

                if xi % max(1, grid_res // 24) == 0:
                    frac = (xi + 1) / grid_res
                    progress("inference", 42.0 + frac * 34.0, f"Sampling density slices ({xi + 1}/{grid_res}, {dec_prov})…")

            # Guard against NaN/Inf or flat all-zero density fields from GPU/DirectML glitches
            if not np.all(np.isfinite(density_grid)):
                if dec_prov != "CPUExecutionProvider":
                    raise RuntimeError(f"DirectML returned non-finite density values on {dec_prov}")
                density_grid = np.nan_to_num(density_grid, nan=0.0, posinf=1e4, neginf=0.0)

            dmin, dmax = float(np.min(density_grid)), float(np.max(density_grid))
            if dmax <= dmin + 1e-6:
                if dec_prov != "CPUExecutionProvider":
                    raise RuntimeError(f"DirectML returned degenerate flat density field on {dec_prov}")
                raise ValueError(
                    "TripoSR returned an empty 3D density field. "
                    "Try switching Execution Provider to 'CPU Only' (click the RAM/provider badge) "
                    "or check that the Cutout preview shows your subject clearly."
                )

            level = float(options.mc_threshold)
            if not (dmin < level < dmax):
                level = dmin + (dmax - dmin) * 0.25

            progress("extract", 77.0, "Extracting 3D mesh (Marching Cubes)…")
            check_cancelled(cancel_event)
            # density_grid has axis0=x, axis1=y, axis2=z -> verts_vox is exact (x, y, z)!
            verts_vox, faces, _, _ = marching_cubes(density_grid, level=level, allow_degenerate=False)
            del density_grid

            verts_xyz = ((verts_vox / max(grid_res - 1, 1)) * 2.0 - 1.0) * radius

            # Step 3: Query exact per-vertex RGB colors at the surface vertices only
            progress("extract", 84.0, f"Sampling per-vertex colors ({len(verts_xyz):,} verts)…")
            colors = np.zeros((len(verts_xyz), 3), dtype=np.float32)
            for start in range(0, len(verts_xyz), chunk_size):
                check_cancelled(cancel_event)
                sub = verts_xyz[start : start + chunk_size].astype(np.float32)
                if use_q8:
                    feat = _sample_triplane_features(triplane, sub, radius)
                    c_out = dec_sess.run(None, {"features": feat})[1]
                else:
                    c_out = dec_sess.run(None, {"triplane": triplane_batch, "xyz": sub})[1]
                c_arr = np.asarray(c_out, dtype=np.float32).reshape(sub.shape[0], -1)[:, :3]
                colors[start : start + sub.shape[0]] = c_arr
            return verts_xyz, faces, colors, level

        try:
            # Q8 decoder has no GridSample op, making it fast and rock-solid on CPU (0 VRAM!) or GPU
            dec_pref = "CPUExecutionProvider" if (use_q8 or preset.id == "low_mem") and not options.provider_override else options.provider_override
            (verts_xyz, faces, colors, level), dec_provider = run_with_provider_fallback(
                decoder_path,
                preset,
                dec_pref,
                _run_decoder_pipeline,
                on_fallback=lambda _err: progress("inference", 42.0, "DirectML GPU reset on decoder — retrying on CPU…"),
            )
            used_provider = f"{used_provider}+{dec_provider}" if dec_provider != used_provider else used_provider
        finally:
            del triplane_batch
            del triplane
            reclaim_memory()

        colors = np.nan_to_num(colors, nan=0.5, posinf=1.0, neginf=0.0)
        # Legacy raw-logit guard (Q8 decoder already folds sigmoid)
        if float(np.max(colors)) > 1.5 or float(np.min(colors)) < -0.1:
            colors = 1.0 / (1.0 + np.exp(-np.clip(colors, -15.0, 15.0)))
        colors = np.clip(colors, 0.0, 1.0)
        # Keep perceptual sRGB in mesh.visual.vertex_colors so OBJ, PLY, and baked PNG atlases
        # stay accurate without shadow banding. mesh_ops converts to linear RGB only when
        # exporting a vertex-color-only GLB (glTF 2.0 COLOR_0 requirement).
        rgb_u8 = np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8)
        rgba_u8 = np.concatenate([rgb_u8, np.full((len(rgb_u8), 1), 255, dtype=np.uint8)], axis=1)

        # Canonical TripoSR frame: +Z is UP, +X is FRONT, +Y is RIGHT.
        # Proper rotation (det = +1) to glTF Y-up facing +Z: (x', y', z') = (y, z, x)
        verts_yup = np.column_stack([verts_xyz[:, 1], verts_xyz[:, 2], verts_xyz[:, 0]])
        mesh = trimesh.Trimesh(vertices=verts_yup, faces=faces, vertex_colors=rgba_u8, process=True)
        try:
            trimesh.repair.fix_normals(mesh)
        except Exception:
            pass

        proj_mode = "hybrid_front" if options.bake_texture else "vertex_only"
        return RawMeshResult(
            mesh=mesh,
            engine_id=self.id,
            projection_mode=proj_mode,
            metadata={
                "provider": used_provider,
                "weights_precision": weights_precision,
                "grid_resolution": grid_res,
                "chunk_size": chunk_size,
                "mc_level": round(level, 3),
                "vertex_color_space": "srgb_requires_gltf_linear",
                "inference_ms": int((time.monotonic() - t0) * 1000),
            },
        )
