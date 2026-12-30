"""TripoSR-ONNX full 360° single-image-to-mesh engine.

Uses the ungated MIT-licensed two-graph ONNX export (`Heliosoph/triposr-onnx`):
  1. `triplane.onnx` (or `triplane_fp16.onnx`): 512x512 RGB -> [1, 3, C, 64, 64] triplane
  2. Immediately unloads `triplane_sess` to reclaim ~1.7-3.1 GB VRAM/RAM (crucial for 4GB VRAM!)
  3. `nerf.onnx` (~180 KB): chunked 3D query grid -> density -> marching cubes
  4. Queries `nerf.onnx` solely at extracted vertex positions for per-vertex RGB colors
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
from backend.hardware import HardwarePreset, build_session_options, reclaim_memory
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


class TripoSROnnxEngine(ReconstructionEngine):
    id = "triposr_onnx"
    name = "TripoSR (ONNX)"
    tagline = "Full 360° Neural · DirectML/CPU"
    description = (
        "MIT-licensed feedforward 3D reconstruction that infers full front, side, and back geometry "
        "from a single image. Engineered with early encoder unloading and chunked NeRF queries "
        "to stay inside 4GB VRAM / 8GB RAM budgets."
    )
    requires_model = "triposr_onnx"
    supports_360_hallucination = True
    vram_hint = "~2.2 GB (FP16) / ~3.5 GB (FP32)"
    speed_hint = "~12–45 sec"

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def is_available(self) -> tuple[bool, str]:
        if self.model_manager.is_installed(self.requires_model):
            tag = "FP16 optimized" if self.model_manager.has_fp16_triposr() else "FP32"
            return True, f"Installed ({tag}) · Ready offline"
        return False, "Model not downloaded (3.35 GB)"

    def reconstruct(
        self,
        image: PreprocessedImage,
        options: GenerationOptions,
        preset: HardwarePreset,
        progress: ProgressCallback,
        cancel_event: threading.Event,
    ) -> RawMeshResult:
        import onnxruntime as ort

        model_dir = self.model_manager.model_path(self.requires_model)
        nerf_path = model_dir / "nerf_fp16.onnx" if (preset.prefer_fp16 and (model_dir / "nerf_fp16.onnx").exists()) else model_dir / "nerf.onnx"
        if preset.prefer_fp16 and (model_dir / "triplane_fp16.onnx").exists():
            triplane_path = model_dir / "triplane_fp16.onnx"
            weights_precision = "fp16"
        else:
            triplane_path = model_dir / "triplane.onnx"
            weights_precision = "fp32"

        if not triplane_path.exists() or not nerf_path.exists():
            raise FileNotFoundError(
                "TripoSR-ONNX weights are not installed. Open Models Manager to download them."
            )

        t0 = time.monotonic()
        radius = _load_render_radius(model_dir / "config.yaml")
        grid_res = int(np.clip(options.grid_resolution or preset.mc_resolution, 96, 288))
        chunk_size = int(max(4096, preset.nerf_chunk_size))

        # Step 1: Triplane encoding (512x512 RGB normalized [0, 1])
        progress("inference", 18.0, f"Loading TripoSR encoder ({weights_precision.upper()})…")
        check_cancelled(cancel_event)

        arr = image.rgb_on_gray.astype(np.float32) / 255.0
        inp = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)

        from backend.hardware import run_with_provider_fallback

        def _run_triplane(sess, active_prov):
            progress("inference", 28.0, f"Encoding image to 3D triplane ({active_prov})…")
            check_cancelled(cancel_event)
            in_name = sess.get_inputs()[0].name
            return sess.run(None, {in_name: inp})[0].astype(np.float32)

        triplane, used_provider = run_with_provider_fallback(
            triplane_path,
            preset,
            options.provider_override,
            _run_triplane,
            on_fallback=lambda _err: progress("inference", 24.0, "DirectML GPU reset on encoder — retrying on CPU…"),
        )

        # Step 2: Load tiny nerf.onnx (~180 KB) and evaluate 3D density grid in low-memory chunks
        progress("inference", 40.0, f"Sampling {grid_res}³ neural density field (chunk {chunk_size:,})…")
        check_cancelled(cancel_event)

        coords = np.linspace(-radius, radius, grid_res, dtype=np.float32)
        total_pts = grid_res * grid_res * grid_res
        x_grid, y_grid = np.meshgrid(coords, coords, indexing="ij")
        xy_flat = np.stack([x_grid, y_grid], axis=-1).reshape(-1, 2)  # (R^2, 2)
        pts_per_slice = xy_flat.shape[0]

        def _run_nerf_pipeline(nerf_sess, nerf_prov):
            densities = np.empty(total_pts, dtype=np.float32)
            write_idx = 0
            for zi, z_val in enumerate(coords):
                check_cancelled(cancel_event)
                slice_xyz = np.empty((pts_per_slice, 3), dtype=np.float32)
                slice_xyz[:, :2] = xy_flat
                slice_xyz[:, 2] = z_val

                for start in range(0, pts_per_slice, chunk_size):
                    sub = slice_xyz[start : start + chunk_size]
                    d_out = nerf_sess.run(None, {"triplane": triplane, "xyz": sub})[0]
                    densities[write_idx : write_idx + sub.shape[0]] = np.asarray(d_out, dtype=np.float32).reshape(-1)
                    write_idx += sub.shape[0]

                if zi % max(1, grid_res // 24) == 0:
                    frac = (zi + 1) / grid_res
                    progress("inference", 40.0 + frac * 34.0, f"Sampling density slices ({zi + 1}/{grid_res}, {nerf_prov})…")

            density_grid = densities.reshape(grid_res, grid_res, grid_res)
            del densities

            # Adaptive fallback if threshold misses surface (some ONNX exports output activated sigma vs raw)
            dmin, dmax = float(np.min(density_grid)), float(np.max(density_grid))
            level = float(options.mc_threshold)
            if not (dmin < level < dmax):
                level = dmin + (dmax - dmin) * 0.25 if dmax > dmin else 0.0

            progress("extract", 76.0, "Extracting 3D mesh (Marching Cubes)…")
            check_cancelled(cancel_event)
            verts_vox, faces, _, _ = marching_cubes(density_grid, level=level, allow_degenerate=False)
            del density_grid

            # Convert voxel coords -> radius-normalized world coords
            verts_norm = ((verts_vox / max(grid_res - 1, 1)) * 2.0 - 1.0) * radius

            # Step 3: Query vertex colors only at extracted surface vertices
            progress("extract", 84.0, f"Sampling per-vertex colors ({len(verts_norm):,} verts)…")
            colors = np.zeros((len(verts_norm), 3), dtype=np.float32)
            for start in range(0, len(verts_norm), chunk_size):
                check_cancelled(cancel_event)
                sub = verts_norm[start : start + chunk_size].astype(np.float32)
                c_out = nerf_sess.run(None, {"triplane": triplane, "xyz": sub})[1]
                c_arr = np.asarray(c_out, dtype=np.float32).reshape(sub.shape[0], -1)[:, :3]
                colors[start : start + sub.shape[0]] = c_arr
            return verts_norm, faces, colors, level

        try:
            # Prefer CPU for tiny chunked grid_sample loop on 4GB Safe preset to avoid DML TDR resets
            nerf_pref = "CPUExecutionProvider" if preset.id == "low_mem" and not options.provider_override else options.provider_override
            (verts_norm, faces, colors, level), nerf_provider = run_with_provider_fallback(
                nerf_path,
                preset,
                nerf_pref,
                _run_nerf_pipeline,
                on_fallback=lambda _err: progress("inference", 40.0, "DirectML GPU reset on NeRF — retrying on CPU…"),
            )
            used_provider = f"{used_provider}+{nerf_provider}" if nerf_provider != used_provider else used_provider
        finally:
            del triplane
            reclaim_memory()

        # Normalize colors if logits/out-of-range
        if float(np.max(colors)) > 1.5 or float(np.min(colors)) < -0.1:
            colors = 1.0 / (1.0 + np.exp(-np.clip(colors, -15.0, 15.0)))
        rgb_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
        rgba_u8 = np.concatenate([rgb_u8, np.full((len(rgb_u8), 1), 255, dtype=np.uint8)], axis=1)

        # Convert TripoSR Z-up convention -> glTF Y-up facing +Z
        # x' = x, y' = z, z' = -y
        verts_yup = np.column_stack([verts_norm[:, 0], verts_norm[:, 2], -verts_norm[:, 1]])
        mesh = trimesh.Trimesh(vertices=verts_yup, faces=faces, vertex_colors=rgba_u8, process=True)

        return RawMeshResult(
            mesh=mesh,
            engine_id=self.id,
            projection_mode="box_atlas",
            metadata={
                "provider": used_provider,
                "weights_precision": weights_precision,
                "grid_resolution": grid_res,
                "chunk_size": chunk_size,
                "mc_level": round(level, 3),
                "inference_ms": int((time.monotonic() - t0) * 1000),
            },
        )
