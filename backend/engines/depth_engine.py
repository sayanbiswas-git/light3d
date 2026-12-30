"""Depth Anything V2 Small (INT8 ONNX) reconstruction engine.

Lightweight monocular neural depth estimator (~27 MB quantized) that runs on
DirectML or CPU and builds a watertight volumetric 3D shell from predicted depth.
"""

from __future__ import annotations

import threading
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from backend.engines.base import (
    GenerationOptions,
    ProgressCallback,
    RawMeshResult,
    ReconstructionEngine,
    check_cancelled,
)
from backend.engines.sculpt_engine import (
    _compute_relief_detail,
    build_volumetric_mesh_from_heightfield,
)
from backend.hardware import HardwarePreset, build_session_options, reclaim_memory
from backend.models import ModelManager
from backend.preprocess import PreprocessedImage


class DepthAnythingEngine(ReconstructionEngine):
    id = "depth_anything"
    name = "Depth Anything V2 Small"
    tagline = "27 MB INT8 ONNX · Neural Depth"
    description = (
        "Quantized monocular neural depth model (Apache-2.0) paired with silhouette-aware "
        "volumetric shell reconstruction. Great balance of fidelity and tiny memory footprint."
    )
    requires_model = "depth_anything_v2_small_q8"
    supports_360_hallucination = False
    vram_hint = "~250 MB"
    speed_hint = "~3–6 sec"

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def is_available(self) -> tuple[bool, str]:
        if self.model_manager.is_installed(self.requires_model):
            return True, "Installed · Ready offline"
        return False, "Model not downloaded (27 MB)"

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
        model_file = model_dir / "model_quantized.onnx"
        if not model_file.exists():
            raise FileNotFoundError(
                "Depth Anything V2 Small model is not installed. Open Models Manager to download it (27 MB)."
            )

        t0 = time.monotonic()
        progress("inference", 22.0, "Loading Depth Anything V2 Small (INT8)…")
        check_cancelled(cancel_event)

        # Prepare 518x518 input tensor (ViT patch 14 x 37)
        rgb = image.rgb_on_gray
        h, w = image.mask.shape[:2]
        inp_img = np.asarray(Image.fromarray(rgb, mode="RGB").resize((518, 518), Image.BICUBIC), dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = ((inp_img - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)

        from backend.hardware import run_with_provider_fallback

        def _infer_depth(sess, active_prov):
            progress("inference", 40.0, f"Predicting neural depth ({active_prov})…")
            check_cancelled(cancel_event)
            in_name = sess.get_inputs()[0].name
            return sess.run(None, {in_name: tensor})[0]

        depth_out, used_provider = run_with_provider_fallback(
            model_file,
            preset,
            options.provider_override,
            _infer_depth,
            on_fallback=lambda _err: progress("inference", 36.0, "DirectML GPU reset — retrying on CPU…"),
        )

        depth = np.squeeze(depth_out).astype(np.float32)
        depth_rs = np.asarray(
            Image.fromarray(depth, mode="F").resize((w, h), Image.BICUBIC),
            dtype=np.float32,
        )

        # Normalize strictly over foreground pixels so background doesn't compress depth range
        mask_bool = image.mask > 0.35
        if not np.any(mask_bool):
            raise ValueError("No foreground subject detected in image.")

        fg_vals = depth_rs[mask_bool]
        lo, hi = float(np.percentile(fg_vals, 2)), float(np.percentile(fg_vals, 98))
        depth_norm = np.clip((depth_rs - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        depth_norm = ndimage.gaussian_filter(depth_norm, sigma=1.1)

        # Blend neural depth with silhouette dome so edges taper gracefully into watertight shell
        dist_in = ndimage.distance_transform_edt(mask_bool).astype(np.float32)
        t = np.clip(dist_in / max(float(np.max(dist_in)), 1.0), 0.0, 1.0)
        dome = np.power(1.0 - np.power(1.0 - t, 2.0), 0.65)

        rgb_f = image.rgba[..., :3].astype(np.float32) / 255.0
        detail = _compute_relief_detail(rgb_f, mask_bool)

        thickness = float(np.clip(options.depth_strength, 0.12, 0.75)) * 0.62
        detail_amp = float(np.clip(options.detail_strength, 0.0, 1.0)) * thickness * 0.20

        # Front surface is driven strongly by neural depth (70%) + silhouette rounding (30%)
        front_h = (depth_norm * 0.70 + dome * 0.30) * thickness + detail * detail_amp * t
        front_h = np.maximum(0.0, front_h) * mask_bool.astype(np.float32)

        relief_mode = options.relief_mode if options.relief_mode in ("symmetric", "relief", "extrude") else "symmetric"
        if relief_mode == "relief":
            back_h = np.where(mask_bool, thickness * 0.16 + dome * thickness * 0.12, 0.0)
        elif relief_mode == "extrude":
            back_h = np.where(mask_bool, thickness * 0.48, 0.0)
        else:
            # Smooth symmetrical back shell so object looks solid from behind
            back_h = (dome * 0.75 + depth_norm * 0.25) * thickness * 0.90
            back_h *= mask_bool.astype(np.float32)

        res = min(max(int(options.grid_resolution or preset.sculpt_resolution), 64), 200)
        mesh = build_volumetric_mesh_from_heightfield(
            image=image,
            front_height=front_h,
            back_height=back_h,
            resolution=res,
            relief_mode=relief_mode,
            cancel_event=cancel_event,
            progress=progress,
        )

        return RawMeshResult(
            mesh=mesh,
            engine_id=self.id,
            projection_mode="dual_planar",
            depth_map=depth_norm * mask_bool.astype(np.float32),
            metadata={
                "provider": used_provider,
                "relief_mode": relief_mode,
                "inference_ms": int((time.monotonic() - t0) * 1000),
            },
        )
