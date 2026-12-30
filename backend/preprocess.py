"""Local image preprocessing: EXIF fix, smart background removal, centering & padding.

Supports:
  - alpha_only: reuse embedded alpha if present
  - smart_cutout: fast zero-ML border-connected color matting + soft feathering
  - u2netp: local 4.7 MB ONNX segmentation (DirectML/CPU) with immediate session release
  - auto: embedded alpha -> u2netp (if downloaded) -> smart_cutout
  - none: keep full frame opaque
"""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from backend.hardware import HardwarePreset, build_session_options, reclaim_memory


@dataclass
class PreprocessedImage:
    rgba: np.ndarray  # (S, S, 4) uint8 centered square cutout (transparent bg)
    rgb_on_gray: np.ndarray  # (S, S, 3) uint8 composited on #808080 (TripoSR friendly)
    mask: np.ndarray  # (S, S) float32 in [0, 1]
    method_used: str
    foreground_ratio: float
    original_size: tuple[int, int]
    output_size: int

    def preview_png_bytes(self) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.rgba, mode="RGBA").save(buf, format="PNG")
        return buf.getvalue()

    def stats(self) -> dict[str, Any]:
        return {
            "method_used": self.method_used,
            "foreground_ratio": round(self.foreground_ratio, 3),
            "original_size": list(self.original_size),
            "output_size": self.output_size,
        }


def load_image_exif(data: bytes | Path | Image.Image) -> Image.Image:
    if isinstance(data, Image.Image):
        im = data
    elif isinstance(data, (bytes, bytearray)):
        im = Image.open(io.BytesIO(data))
    else:
        im = Image.open(data)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGBA")


def _has_useful_alpha(rgba: np.ndarray) -> bool:
    alpha = rgba[..., 3]
    transparent_frac = float(np.mean(alpha < 240))
    opaque_frac = float(np.mean(alpha > 20))
    return transparent_frac > 0.03 and opaque_frac > 0.02


def _smart_border_cutout(rgba: np.ndarray, tolerance: float = 28.0) -> np.ndarray:
    """Zero-ML border-connected foreground segmentation using multi-seed color distance.

    Works best on clean studio, white, dark, or gently graded backgrounds.
    Uses a downscaled working copy for speed, then upsamples soft matte.
    """
    h, w = rgba.shape[:2]
    max_side = 512
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        work = np.asarray(Image.fromarray(rgba).resize((sw, sh), Image.BILINEAR), dtype=np.float32)
    else:
        sw, sh = w, h
        work = rgba.astype(np.float32)

    rgb = work[..., :3]

    # Sample both the outer edge and a 4% inset ring so thin rounded-corner/dark
    # screenshot frames (like web card captures) don't hijack the background color.
    outer_border = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
    outer_median = np.median(outer_border, axis=0)

    margin_y = max(4, min(sh // 8, int(round(sh * 0.04))))
    margin_x = max(4, min(sw // 8, int(round(sw * 0.04))))
    inset_border = np.concatenate(
        [
            rgb[margin_y, margin_x : sw - margin_x, :],
            rgb[sh - 1 - margin_y, margin_x : sw - margin_x, :],
            rgb[margin_y : sh - margin_y, margin_x, :],
            rgb[margin_y : sh - margin_y, sw - 1 - margin_x, :],
        ],
        axis=0,
    )
    inset_median = np.median(inset_border, axis=0)

    # Check whether the outer edge is a thin contrasting frame around the real backdrop
    frame_gap = float(np.linalg.norm(outer_median - inset_median))
    inset_spread = float(np.percentile(np.linalg.norm(inset_border - inset_median, axis=1), 75))
    has_screenshot_frame = frame_gap > 55.0 and inset_spread < 32.0

    if has_screenshot_frame:
        bg_median = inset_median
        border = inset_border
    else:
        bg_median = outer_median
        border = outer_border

    # Estimate natural border noise/gradient spread
    border_dist = np.linalg.norm(border - bg_median, axis=1)
    bg_std = float(np.percentile(border_dist, 80))
    adaptive_tol = max(tolerance, min(58.0, bg_std * 2.2 + 18.0))

    # Color distance to median background
    dist_global = np.linalg.norm(rgb - bg_median[None, None, :], axis=2)

    # Compute local gradient magnitude so strong object edges stop the flood fill
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = ndimage.sobel(lum, axis=1)
    gy = ndimage.sobel(lum, axis=0)
    grad = np.hypot(gx, gy)
    edge_barrier = grad > max(42.0, adaptive_tol * 2.1)

    candidate_bg = (dist_global <= adaptive_tol) & (~edge_barrier)

    visited = np.zeros((sh, sw), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    if has_screenshot_frame:
        # Mark thin outer frame band matching outer_median as background too
        outer_dist = np.linalg.norm(rgb - outer_median[None, None, :], axis=2)
        in_frame_band = np.zeros((sh, sw), dtype=bool)
        in_frame_band[:margin_y, :] = True
        in_frame_band[sh - margin_y :, :] = True
        in_frame_band[:, :margin_x] = True
        in_frame_band[:, sw - margin_x :] = True
        visited |= in_frame_band & (outer_dist <= 45.0)

        # Seed flood fill from inset ring where pixels match real studio background
        for x in range(margin_x, sw - margin_x):
            for y in (margin_y, sh - 1 - margin_y):
                if not visited[y, x] and dist_global[y, x] <= adaptive_tol * 1.35:
                    visited[y, x] = True
                    queue.append((y, x))
        for y in range(margin_y + 1, sh - 1 - margin_y):
            for x in (margin_x, sw - 1 - margin_x):
                if not visited[y, x] and dist_global[y, x] <= adaptive_tol * 1.35:
                    visited[y, x] = True
                    queue.append((y, x))
    else:
        # Flood fill strictly from image border so white interiors (e.g. robot body) are preserved
        for x in range(sw):
            for y in (0, sh - 1):
                if dist_global[y, x] <= adaptive_tol * 1.35:
                    visited[y, x] = True
                    queue.append((y, x))
        for y in range(1, sh - 1):
            for x in (0, sw - 1):
                if dist_global[y, x] <= adaptive_tol * 1.35:
                    visited[y, x] = True
                    queue.append((y, x))

    # Allow slight pixel-to-pixel drift during flood fill for softly shaded studio backdrops
    step_tol = max(11.0, adaptive_tol * 0.42)
    while queue:
        cy, cx = queue.popleft()
        c_rgb = rgb[cy, cx]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx]:
                if candidate_bg[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
                elif not edge_barrier[ny, nx]:
                    d_step = float(np.linalg.norm(rgb[ny, nx] - c_rgb))
                    if d_step <= step_tol and dist_global[ny, nx] <= adaptive_tol * 1.45:
                        visited[ny, nx] = True
                        queue.append((ny, nx))

    fg = ~visited

    # Remove faint neutral drop shadows touching bright studio backgrounds (without eating white subjects)
    bg_lum = float(0.299 * bg_median[0] + 0.587 * bg_median[1] + 0.114 * bg_median[2])
    if bg_lum > 215.0:
        max_c = np.max(rgb, axis=2)
        min_c = np.min(rgb, axis=2)
        sat = max_c - min_c
        soft_shadow = (lum > bg_lum - 24.0) & (lum < bg_lum - 1.5) & (sat < 10.0) & (grad < 12.0)
        sh_labeled, sh_n = ndimage.label(visited | soft_shadow)
        if sh_n > 0:
            bg_labels = np.unique(sh_labeled[visited])
            bg_labels = bg_labels[bg_labels != 0]
            if len(bg_labels) > 0:
                is_bg_shadow = np.isin(sh_labeled, bg_labels)
                fg = ~is_bg_shadow

    # Clean tiny dust specks
    fg = ndimage.binary_opening(fg, structure=np.ones((2, 2)), iterations=1)
    fg = ndimage.binary_closing(fg, structure=np.ones((3, 3)), iterations=1)

    # Preserve genuine structural gaps (arms/torso, legs, handle loops) while filling tiny pinholes
    filled = ndimage.binary_fill_holes(fg)
    holes = filled & (~fg)
    if np.any(holes):
        fg_area = max(int(np.sum(fg)), 1)
        h_labeled, h_n = ndimage.label(holes)
        tiny_threshold = max(12, int(fg_area * 0.0018))
        for idx in range(1, h_n + 1):
            region = h_labeled == idx
            r_area = int(np.sum(region))
            if r_area <= tiny_threshold:
                fg[region] = True
            else:
                # Keep hole open only if its color resembles the border background
                r_dist = float(np.median(dist_global[region]))
                if r_dist > adaptive_tol * 0.95:
                    fg[region] = True

    # Keep only significant connected components (> 4% of largest component)
    labeled, num_features = ndimage.label(fg)
    if num_features > 1:
        sizes = ndimage.sum(fg, labeled, index=range(1, num_features + 1))
        max_size = float(np.max(sizes)) if len(sizes) else 0.0
        keep = np.zeros_like(fg)
        for idx, sz in enumerate(sizes, start=1):
            if sz >= max(16.0, max_size * 0.04):
                keep |= labeled == idx
        fg = keep

    # Fallback if segmentation removed almost everything
    if float(np.mean(fg)) < 0.015:
        fg = np.ones((sh, sw), dtype=bool)

    # Tighter edge feathering + slight erosion kills the faint bright 1px sticker halo
    dist_in = ndimage.distance_transform_edt(fg)
    alpha_soft = np.clip((dist_in - 0.55) / 1.15, 0.0, 1.0)
    alpha_soft = ndimage.gaussian_filter(alpha_soft, sigma=0.45)

    # Upscale mask cleanly back to original image resolution
    if scale < 1.0:
        alpha_img = Image.fromarray((alpha_soft * 255).astype(np.uint8), mode="L")
        alpha_full = np.asarray(alpha_img.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    else:
        alpha_full = alpha_soft

    # Combine with original alpha channel
    orig_alpha = rgba[..., 3].astype(np.float32) / 255.0
    final_alpha = np.clip(orig_alpha * alpha_full, 0.0, 1.0)

    out = rgba.copy()
    # Edge color de-fringing against dominant background color
    edge_band = (final_alpha > 0.05) & (final_alpha < 0.90)
    if np.any(edge_band):
        a = final_alpha[edge_band, None]
        fg_rgb = out[edge_band, :3].astype(np.float32)
        unmixed = (fg_rgb - (1.0 - a) * bg_median[None, :]) / np.maximum(a, 0.28)
        out[edge_band, :3] = np.clip(unmixed, 0, 255).astype(np.uint8)

    out[..., 3] = (final_alpha * 255.0).astype(np.uint8)
    return out


def _u2netp_cutout(
    rgba: np.ndarray,
    model_path: Path,
    preset: HardwarePreset,
    provider: str | None = None,
) -> np.ndarray:
    """Run local u2netp.onnx segmentation and release session immediately."""
    import onnxruntime as ort

    h, w = rgba.shape[:2]
    rgb = Image.fromarray(rgba[..., :3], mode="RGB").resize((320, 320), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # Normalize per U2Net spec
    arr = arr / max(float(np.max(arr)), 1e-6)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]

    opts, providers = build_session_options(preset, provider)
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    try:
        input_name = sess.get_inputs()[0].name
        pred = sess.run(None, {input_name: inp.astype(np.float32)})[0][0, 0]
    finally:
        del sess
        reclaim_memory()

    pmin, pmax = float(np.min(pred)), float(np.max(pred))
    mask = (pred - pmin) / max(pmax - pmin, 1e-6)
    mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    mask_full = np.asarray(Image.fromarray(mask_u8, mode="L").resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0

    # Slight contrast sharpening so subject edges stay clean
    mask_full = np.clip((mask_full - 0.12) / 0.76, 0.0, 1.0)

    out = rgba.copy()
    orig_alpha = rgba[..., 3].astype(np.float32) / 255.0
    out[..., 3] = (np.clip(orig_alpha * mask_full, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def center_and_pad_square(
    rgba: np.ndarray,
    output_size: int = 512,
    foreground_fill: float = 0.84,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop tightly to alpha foreground and center inside a padded square canvas."""
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    ys, xs = np.where(alpha > 20)
    if len(xs) == 0 or len(ys) == 0:
        crop = rgba
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = rgba[y0:y1, x0:x1]

    ch, cw = crop.shape[:2]
    fill = float(np.clip(foreground_fill, 0.55, 0.96))
    target_max = max(16, int(round(output_size * fill)))
    scale = target_max / max(cw, ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    resized = np.asarray(Image.fromarray(crop, mode="RGBA").resize((nw, nh), Image.LANCZOS), dtype=np.uint8)
    canvas = np.zeros((output_size, output_size, 4), dtype=np.uint8)
    ox = (output_size - nw) // 2
    oy = (output_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    # Composite cleanly onto neutral mid-gray (#808080) as expected by TripoSR
    a = canvas[..., 3:4].astype(np.float32) / 255.0
    rgb = canvas[..., :3].astype(np.float32)
    gray = np.full_like(rgb, 128.0)
    comp = np.clip(rgb * a + gray * (1.0 - a), 0, 255).astype(np.uint8)
    return canvas, comp


def preprocess_image(
    source: bytes | Path | Image.Image,
    bg_mode: str = "auto",
    output_size: int = 512,
    foreground_fill: float = 0.84,
    u2netp_path: Path | None = None,
    preset: HardwarePreset | None = None,
    provider: str | None = None,
) -> PreprocessedImage:
    from backend.hardware import PRESETS

    active_preset = preset or PRESETS["low_mem"]
    im = load_image_exif(source)
    orig_size = im.size
    rgba = np.asarray(im, dtype=np.uint8)

    method_used = bg_mode
    if bg_mode == "none":
        rgba = rgba.copy()
        rgba[..., 3] = 255
        method_used = "none"
    elif bg_mode == "alpha_only":
        method_used = "alpha_only" if _has_useful_alpha(rgba) else "none"
    elif bg_mode == "u2netp" and u2netp_path and u2netp_path.exists():
        rgba = _u2netp_cutout(rgba, u2netp_path, active_preset, provider)
        method_used = "u2netp"
    elif bg_mode == "smart_cutout":
        rgba = _smart_border_cutout(rgba)
        method_used = "smart_cutout"
    else:
        # Auto mode: respect embedded alpha -> u2netp ONNX -> smart zero-ML cutout
        if _has_useful_alpha(rgba):
            method_used = "embedded_alpha"
        elif u2netp_path and u2netp_path.exists():
            try:
                rgba = _u2netp_cutout(rgba, u2netp_path, active_preset, provider)
                method_used = "u2netp"
            except Exception:
                rgba = _smart_border_cutout(rgba)
                method_used = "smart_cutout"
        else:
            rgba = _smart_border_cutout(rgba)
            method_used = "smart_cutout"

    square_rgba, rgb_on_gray = center_and_pad_square(
        rgba,
        output_size=output_size,
        foreground_fill=foreground_fill,
    )
    mask = square_rgba[..., 3].astype(np.float32) / 255.0
    fg_ratio = float(np.mean(mask > 0.25))

    return PreprocessedImage(
        rgba=square_rgba,
        rgb_on_gray=rgb_on_gray,
        mask=mask,
        method_used=method_used,
        foreground_ratio=fg_ratio,
        original_size=orig_size,
        output_size=output_size,
    )
