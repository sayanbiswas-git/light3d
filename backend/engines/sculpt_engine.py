"""Built-in zero-download Instant Sculpt 3D engine.

Produces smooth, watertight, solid 3D meshes in ~1-2 seconds on CPU with <120 MB RAM
using Teddy/Fibermesh-style Euclidean distance-field inflation combined with
multi-scale luminance/edge relief and 3D marching cubes.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes

from backend.engines.base import (
    GenerationOptions,
    ProgressCallback,
    RawMeshResult,
    ReconstructionEngine,
    check_cancelled,
)
from backend.hardware import HardwarePreset
from backend.preprocess import PreprocessedImage


def _compute_relief_detail(rgb_float: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Extract normalized multi-scale surface relief cues from RGB luminance & edges."""
    lum = 0.299 * rgb_float[..., 0] + 0.587 * rgb_float[..., 1] + 0.114 * rgb_float[..., 2]
    # Center luminance around foreground median so bright and dark subjects both sculpt nicely
    if np.any(mask_bool):
        fg_med = float(np.median(lum[mask_bool]))
    else:
        fg_med = 0.5
    lum_centered = np.clip((lum - fg_med) * 1.6, -1.0, 1.0)

    # Multi-scale high-pass emphasizes embossed trim, rivets, eyes, panel seams
    fine = lum - ndimage.gaussian_filter(lum, sigma=1.6)
    medium = ndimage.gaussian_filter(lum, sigma=1.2) - ndimage.gaussian_filter(lum, sigma=5.0)
    local_detail = np.clip(fine * 4.2 + medium * 2.4 + lum_centered * 0.35, -1.0, 1.0)

    # Slight smoothing so marching cubes captures clean bevels rather than pixel noise
    local_detail = ndimage.gaussian_filter(local_detail, sigma=0.75)
    local_detail *= mask_bool.astype(np.float32)
    return local_detail


def _dilate_colors_into_background(rgb_u8: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Fill transparent background with nearest foreground pixel color to eliminate halos."""
    if np.all(mask_bool) or not np.any(mask_bool):
        return rgb_u8.copy()
    _, indices = ndimage.distance_transform_edt(~mask_bool, return_indices=True)
    return rgb_u8[indices[0], indices[1]].copy()


def build_volumetric_mesh_from_heightfield(
    image: PreprocessedImage,
    front_height: np.ndarray,
    back_height: np.ndarray,
    resolution: int,
    relief_mode: str = "symmetric",
    cancel_event: threading.Event | None = None,
    progress: ProgressCallback | None = None,
) -> trimesh.Trimesh:
    """Build a smooth watertight 3D mesh via marching cubes on an implicit 3D volume.

    front_height and back_height are 2D float32 arrays matching image.mask, defining
    positive surface offsets from the Z=0 midplane (in normalized world units where
    image width/height span [-0.5, 0.5]).
    """
    res = int(np.clip(resolution, 64, 224))
    pad = 4  # Empty voxel margin guarantees closed watertight surface
    grid_xy = res

    # Resize mask, colors, and heightfields to working resolution
    mask_pil = Image.fromarray((image.mask * 255.0).astype(np.uint8), mode="L")
    mask_rs = np.asarray(mask_pil.resize((grid_xy, grid_xy), Image.BILINEAR), dtype=np.float32) / 255.0
    mask_bool = mask_rs > 0.45

    fh_rs = np.asarray(
        Image.fromarray(front_height.astype(np.float32), mode="F").resize((grid_xy, grid_xy), Image.BILINEAR),
        dtype=np.float32,
    )
    bh_rs = np.asarray(
        Image.fromarray(back_height.astype(np.float32), mode="F").resize((grid_xy, grid_xy), Image.BILINEAR),
        dtype=np.float32,
    )

    # Flip Y so image row 0 is at the top (+Y) in 3D space
    mask_rs = np.flipud(mask_rs)
    mask_bool = np.flipud(mask_bool)
    fh_rs = np.flipud(fh_rs)
    bh_rs = np.flipud(bh_rs)

    # Smooth heightfields lightly while preserving sharp narrow silhouette channels
    fh_rs = ndimage.gaussian_filter(np.maximum(0.0, fh_rs), sigma=0.65)
    bh_rs = ndimage.gaussian_filter(np.maximum(0.0, bh_rs), sigma=0.65)

    max_f = float(np.max(fh_rs)) if np.any(mask_bool) else 0.1
    max_b = float(np.max(bh_rs)) if np.any(mask_bool) else 0.05
    max_total = max(max_f + max_b, 0.08)

    # Keep Z voxel spacing balanced with XY voxel spacing (isotropic-ish!)
    voxel_size = 1.0 / max(grid_xy - 1, 1)
    nz_inner = int(np.clip(round(max_total / voxel_size) + 6, 20, max(64, res // 2 + 12)))
    nz = nz_inner + pad * 2

    z_min = -max_b - (pad + 1) * voxel_size
    z_max = max_f + (pad + 1) * voxel_size
    z_coords = np.linspace(z_min, z_max, nz, dtype=np.float32)

    if cancel_event:
        check_cancelled(cancel_event)
    if progress:
        progress("extract", 55.0, f"Building {grid_xy}×{grid_xy}×{nz} implicit volume…")

    # Compute smooth silhouette field: positive inside object, negative outside
    dist_in = ndimage.distance_transform_edt(mask_bool).astype(np.float32)
    dist_out = ndimage.distance_transform_edt(~mask_bool).astype(np.float32)
    sdf_xy = (dist_in - dist_out) * voxel_size  # > 0 inside silhouette

    # Clamp height outside mask to zero so boundary walls tuck smoothly closed
    inside_weight = np.clip((mask_rs - 0.25) / 0.45, 0.0, 1.0)
    top_z = fh_rs * inside_weight
    bot_z = -bh_rs * inside_weight

    # Construct 3D implicit scalar field (positive inside solid, 0 = surface)
    # Tighter fillet radius prevents narrow gaps (arms/torso, legs) from bridging
    if relief_mode == "extrude":
        bevel_radius = max(voxel_size * 1.1, 0.006)
    else:
        bevel_radius = max(voxel_size * 1.45, 0.009)

    # Shape: (Y, X, Z)
    z_grid = z_coords[None, None, :]
    d_top = top_z[:, :, None] - z_grid
    d_bot = z_grid - bot_z[:, :, None]
    d_z = np.minimum(d_top, d_bot)

    # Smooth intersection between 2D silhouette tube and Z height envelope
    # Inward distance maps to smooth volume without sharp knife edges
    sdf_xy_3d = np.broadcast_to(sdf_xy[:, :, None], d_z.shape)
    volume = np.minimum(sdf_xy_3d, d_z)

    # Soft fillet rounding where XY silhouette meets front/back caps
    near_edge = (sdf_xy_3d > -bevel_radius) & (sdf_xy_3d < bevel_radius) & (d_z > -bevel_radius) & (d_z < bevel_radius)
    if np.any(near_edge):
        kx = np.maximum(0.0, bevel_radius - sdf_xy_3d[near_edge])
        kz = np.maximum(0.0, bevel_radius - d_z[near_edge])
        rounded = bevel_radius - np.hypot(kx, kz)
        volume[near_edge] = np.minimum(volume[near_edge], rounded)

    # Ensure strictly negative border shell so marching cubes always closes
    volume[0, :, :] = -1.0
    volume[-1, :, :] = -1.0
    volume[:, 0, :] = -1.0
    volume[:, -1, :] = -1.0
    volume[:, :, 0] = -1.0
    volume[:, :, -1] = -1.0

    # Mild 3D anti-aliasing eliminates stair-stepping while keeping narrow gaps open
    volume = ndimage.gaussian_filter(volume, sigma=0.35)

    if cancel_event:
        check_cancelled(cancel_event)
    if progress:
        progress("extract", 70.0, "Extracting watertight mesh (Marching Cubes)…")

    vmin, vmax = float(np.min(volume)), float(np.max(volume))
    if not (vmin < 0.0 < vmax):
        raise ValueError(
            "No solid silhouette found to sculpt. Check the Cutout preview or switch Background to 'Keep Full Frame'."
        )
    verts, faces, normals, _ = marching_cubes(volume, level=0.0, allow_degenerate=False)

    # Map voxel indices (row=y, col=x, depth=z) to centered Y-up world coords
    vy = (verts[:, 0] / max(grid_xy - 1, 1)) - 0.5
    vx = (verts[:, 1] / max(grid_xy - 1, 1)) - 0.5
    vz = z_min + (verts[:, 2] / max(nz - 1, 1)) * (z_max - z_min)

    vertices = np.column_stack([vx, vy, vz]).astype(np.float64)
    # Fix triangle winding for outward normals (flipping row/col swaps handedness)
    faces = faces[:, [0, 2, 1]].astype(np.int64)

    # Sample crisp vertex colors from dilated foreground image (eliminates border halos)
    dilated_rgb = _dilate_colors_into_background(image.rgba[..., :3], image.mask > 0.35)
    ih, iw = dilated_rgb.shape[:2]
    px = np.clip(np.round((vx + 0.5) * (iw - 1)).astype(np.int32), 0, iw - 1)
    py = np.clip(np.round((0.5 - vy) * (ih - 1)).astype(np.int32), 0, ih - 1)
    colors = dilated_rgb[py, px].astype(np.float32)

    # Gently shade back side slightly darker for natural depth perception in vertex-color mode
    back_mask = vz < -0.005
    if relief_mode == "relief" and np.any(back_mask):
        colors[back_mask] *= 0.82
    else:
        edge_shade = np.clip(0.86 + 0.14 * np.tanh(vz * 18.0), 0.78, 1.0)
        colors *= edge_shade[:, None]

    rgba_verts = np.zeros((len(vertices), 4), dtype=np.uint8)
    rgba_verts[:, :3] = np.clip(colors, 0, 255).astype(np.uint8)
    rgba_verts[:, 3] = 255

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=rgba_verts, process=True)
    return mesh


class InstantSculptEngine(ReconstructionEngine):
    id = "sculpt"
    name = "Instant Sculpt 3D"
    tagline = "Zero-download · ~1–2s CPU"
    description = (
        "Built-in volumetric silhouette inflation with multi-scale surface relief and watertight "
        "marching cubes. Runs instantly on any CPU with under 120 MB RAM and zero model downloads."
    )
    requires_model = None
    supports_360_hallucination = False
    vram_hint = "0 MB (CPU)"
    speed_hint = "~1–2 sec"

    def is_available(self) -> tuple[bool, str]:
        return True, "Built-in · Ready offline"

    def reconstruct(
        self,
        image: PreprocessedImage,
        options: GenerationOptions,
        preset: HardwarePreset,
        progress: ProgressCallback,
        cancel_event: threading.Event,
    ) -> RawMeshResult:
        t0 = time.monotonic()
        progress("inference", 25.0, "Computing silhouette distance field & surface relief…")
        check_cancelled(cancel_event)

        mask = image.mask
        mask_bool = mask > 0.45
        if not np.any(mask_bool):
            raise ValueError("No foreground subject detected. Try switching background removal to 'None'.")

        # Distance transform inside silhouette normalized relative to maximum inscribed radius
        dist_in = ndimage.distance_transform_edt(mask_bool).astype(np.float32)
        d_max = max(float(np.max(dist_in)), 1.0)
        # Lighter blur removes medial-axis ridges without bleeding across thin gaps
        t = np.clip(dist_in / d_max, 0.0, 1.0)
        t_smooth = ndimage.gaussian_filter(t, sigma=1.05) * mask_bool.astype(np.float32)
        t_smooth = np.clip(t_smooth / max(float(np.max(t_smooth)), 1e-6), 0.0, 1.0)

        # Rounded super-ellipsoid dome profile (gives plump organic thickness)
        dome = np.power(1.0 - np.power(1.0 - t_smooth, 2.0), 0.62)

        # Multi-scale luminance/edge micro-embossing
        rgb_f = image.rgba[..., :3].astype(np.float32) / 255.0
        detail = _compute_relief_detail(rgb_f, mask_bool)

        thickness = float(np.clip(options.depth_strength, 0.10, 0.75)) * 0.55
        detail_amp = float(np.clip(options.detail_strength, 0.0, 1.0)) * thickness * 0.30

        relief_mode = options.relief_mode if options.relief_mode in ("symmetric", "relief", "extrude") else "symmetric"

        if relief_mode == "extrude":
            # Solid slightly beveled slab with subtle embossed face
            base_plate = np.where(mask_bool, thickness * 0.58, 0.0)
            front_h = np.maximum(0.0, base_plate + detail * detail_amp * 0.85)
            back_h = base_plate.copy()
        elif relief_mode == "relief":
            # Sculpted front emblem with sleek flat-ish beveled back
            front_h = np.maximum(0.0, dome * thickness * 1.15 + detail * detail_amp * (0.35 + 0.65 * t_smooth))
            back_h = np.where(mask_bool, thickness * 0.18 + dome * thickness * 0.10, 0.0)
        else:
            # Symmetric organic double-sided 3D volume (best for props, characters, toys)
            base_vol = dome * thickness
            front_h = np.maximum(0.0, base_vol + detail * detail_amp * (0.28 + 0.72 * t_smooth))
            back_h = np.maximum(0.0, base_vol + detail * detail_amp * 0.35 * t_smooth)

        front_h *= mask_bool.astype(np.float32)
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

        # Normalized preview depth map (0..1)
        depth_vis = (front_h / max(float(np.max(front_h)), 1e-6)).astype(np.float32)
        return RawMeshResult(
            mesh=mesh,
            engine_id=self.id,
            projection_mode="dual_planar",
            depth_map=depth_vis,
            metadata={
                "relief_mode": relief_mode,
                "sculpt_resolution": res,
                "inference_ms": int((time.monotonic() - t0) * 1000),
            },
        )
