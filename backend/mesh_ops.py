"""Game-ready mesh cleanup, smoothing, decimation, UV texture baking, and export."""

from __future__ import annotations

import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from backend.engines.base import GenerationOptions, ProgressCallback, RawMeshResult
from backend.engines.sculpt_engine import _dilate_colors_into_background
from backend.preprocess import PreprocessedImage


@dataclass
class ExportBundle:
    asset_dir: Path
    files: dict[str, str]
    report: dict[str, Any]


def _remove_floating_islands(mesh: trimesh.Trimesh, min_ratio: float = 0.03) -> tuple[trimesh.Trimesh, int]:
    """Drop tiny disconnected mesh fragments left over by marching cubes."""
    try:
        parts = mesh.split(only_watertight=False)
    except Exception:
        return mesh, 0
    if len(parts) <= 1:
        return mesh, 0

    face_counts = np.array([len(p.faces) for p in parts], dtype=np.int64)
    max_faces = int(face_counts.max())
    kept = [p for p, cnt in zip(parts, face_counts) if cnt >= max(24, int(max_faces * min_ratio))]
    removed = len(parts) - len(kept)
    if not kept:
        kept = [parts[int(np.argmax(face_counts))]]
        removed = len(parts) - 1
    if len(kept) == 1:
        return kept[0], removed
    return trimesh.util.concatenate(kept), removed


def _taubin_smooth(mesh: trimesh.Trimesh, iterations: int = 2, lamb: float = 0.5, mu: float = -0.53) -> trimesh.Trimesh:
    """Fast sparse volume-preserving Taubin smoothing (eliminates voxel stair-stepping)."""
    if iterations <= 0 or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return mesh
    n = len(mesh.vertices)
    edges = mesh.edges_unique
    if len(edges) == 0:
        return mesh

    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    lap = sp.diags(inv_deg) @ adj

    v = np.array(mesh.vertices, dtype=np.float64, copy=True)
    for _ in range(iterations):
        v = v + lamb * (lap @ v - v)
        v = v + mu * (lap @ v - v)

    mesh.vertices = v
    return mesh


def _decimate_mesh(mesh: trimesh.Trimesh, target_triangles: int) -> trimesh.Trimesh:
    """Fast quadric edge-collapse decimation preserving silhouette and vertex colors."""
    cur_faces = len(mesh.faces)
    if target_triangles <= 0 or cur_faces <= target_triangles:
        return mesh

    # Preserve original vertex colors for nearest-neighbor transfer
    orig_verts = np.array(mesh.vertices, dtype=np.float32, copy=True)
    orig_colors = None
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors)
        if len(vc) == len(orig_verts):
            orig_colors = vc.copy()

    reduction = float(np.clip(1.0 - (target_triangles / cur_faces), 0.05, 0.98))
    new_v = None
    new_f = None
    try:
        import fast_simplification

        new_v, new_f = fast_simplification.simplify(
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.int32),
            target_reduction=reduction,
        )
    except Exception:
        # Fallback to trimesh's built-in simplifier if available
        try:
            simplified = mesh.simplify_quadric_decimation(face_count=int(target_triangles))
            if simplified is not None and len(simplified.faces) > 0:
                new_v = np.asarray(simplified.vertices, dtype=np.float64)
                new_f = np.asarray(simplified.faces, dtype=np.int64)
        except Exception:
            return mesh

    if new_v is None or new_f is None or len(new_f) < 4:
        return mesh

    colors_out = None
    if orig_colors is not None:
        tree = cKDTree(orig_verts)
        k = min(4, len(orig_verts))
        dists, idxs = tree.query(new_v, k=k)
        if k == 1:
            colors_out = orig_colors[idxs]
        else:
            dists = np.maximum(dists, 1e-6)
            weights = 1.0 / dists
            weights /= np.sum(weights, axis=1, keepdims=True)
            blended = np.sum(orig_colors[idxs].astype(np.float32) * weights[..., None], axis=1)
            colors_out = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    out = trimesh.Trimesh(vertices=new_v, faces=new_f, vertex_colors=colors_out, process=True)
    return out


def _normalize_and_ground(mesh: trimesh.Trimesh, normalize_size: float = 1.0, auto_ground: bool = True) -> trimesh.Trimesh:
    """Center mesh horizontally, scale largest extent to target meters, and rest on Y=0."""
    bounds = mesh.bounds
    if bounds is None or not np.all(np.isfinite(bounds)):
        return mesh
    extents = bounds[1] - bounds[0]
    max_ext = float(np.max(extents))
    if max_ext < 1e-6:
        return mesh

    scale = float(normalize_size) / max_ext
    center = (bounds[0] + bounds[1]) * 0.5
    v = (mesh.vertices - center) * scale
    if auto_ground:
        v[:, 1] -= float(np.min(v[:, 1]))
    mesh.vertices = v
    return mesh


def _extract_vertex_rgb(mesh: trimesh.Trimesh) -> np.ndarray:
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors)
        if len(vc) == len(mesh.vertices):
            return vc[:, :3].astype(np.uint8)
    return np.full((len(mesh.vertices), 3), 205, dtype=np.uint8)


def _apply_dual_planar_uv_and_texture(
    mesh: trimesh.Trimesh,
    image: PreprocessedImage,
    texture_size: int = 1024,
    relief_mode: str = "symmetric",
) -> tuple[trimesh.Trimesh, Image.Image]:
    """Map high-resolution original image cleanly onto front & back hemispheres.

    Splits only seam vertices so triangles straddling Z=0 never stretch across the atlas.
    """
    tex_s = int(np.clip(texture_size, 256, 2048))
    half_w = tex_s // 2

    # Build clean color-dilated high-res foreground tile (prevents any white/gray rim bleed)
    fg_bool = image.mask > 0.35
    dilated = _dilate_colors_into_background(image.rgba[..., :3], fg_bool)
    tile = Image.fromarray(dilated, mode="RGB").resize((half_w, tex_s), Image.LANCZOS)
    tile_arr = np.asarray(tile, dtype=np.uint8)

    # Back panel: mirror softly or subtly darken for natural studio shading
    back_arr = tile_arr.astype(np.float32)
    if relief_mode == "relief":
        back_arr *= 0.84
        # Soften back details slightly so emblems feel forged/solid
        back_arr = ndimage.gaussian_filter(back_arr, sigma=(2.2, 2.2, 0.0))
    else:
        back_arr *= 0.93
    back_arr = np.clip(back_arr, 0, 255).astype(np.uint8)

    atlas_arr = np.zeros((tex_s, tex_s, 3), dtype=np.uint8)
    atlas_arr[:, :half_w] = tile_arr
    atlas_arr[:, half_w:] = back_arr
    atlas_img = Image.fromarray(atlas_arr, mode="RGB")

    # Compute normalized object XY coords matching original square image frame
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    fnorm = np.asarray(mesh.face_normals, dtype=np.float64)

    # Map mesh XY bounding box back to image foreground bbox so texture aligns pixel-perfectly!
    ys, xs = np.where(fg_bool)
    if len(xs) > 0 and len(ys) > 0:
        ih, iw = fg_bool.shape
        x_lo, x_hi = xs.min() / max(iw - 1, 1), xs.max() / max(iw - 1, 1)
        y_lo, y_hi = 1.0 - (ys.max() / max(ih - 1, 1)), 1.0 - (ys.min() / max(ih - 1, 1))
    else:
        x_lo, x_hi, y_lo, y_hi = 0.0, 1.0, 0.0, 1.0

    vmin_x, vmax_x = float(verts[:, 0].min()), float(verts[:, 0].max())
    vmin_y, vmax_y = float(verts[:, 1].min()), float(verts[:, 1].max())
    span_x = max(vmax_x - vmin_x, 1e-6)
    span_y = max(vmax_y - vmin_y, 1e-6)

    # Per-face front/back assignment keeps seam triangles razor crisp
    is_front = fnorm[:, 2] >= 0.0
    tri_verts = verts[faces].reshape(-1, 3)  # (F*3, 3)
    tri_faces = np.arange(len(tri_verts), dtype=np.int64).reshape(-1, 3)

    nx = (tri_verts[:, 0] - vmin_x) / span_x
    ny = (tri_verts[:, 1] - vmin_y) / span_y
    # Clamp slightly inside foreground region to stay away from atlas borders
    pad_u = 2.0 / max(tex_s, 1)
    u_local = np.clip(x_lo + nx * (x_hi - x_lo), 0.0, 1.0)
    v_coord = np.clip(y_lo + ny * (y_hi - y_lo), pad_u, 1.0 - pad_u)

    face_front_expanded = np.repeat(is_front, 3)
    u_coord = np.where(
        face_front_expanded,
        pad_u + u_local * (0.5 - 2.0 * pad_u),
        0.5 + pad_u + u_local * (0.5 - 2.0 * pad_u),
    )
    uv = np.column_stack([u_coord, v_coord]).astype(np.float32)

    # Weld vertices that share identical quantized position AND uv side so glTF stays compact!
    key_pos = np.round(tri_verts * 1e5).astype(np.int64)
    key_side = face_front_expanded.astype(np.int64)[:, None]
    keys = np.hstack([key_pos, key_side])
    # Structured view for fast unique
    contig = np.ascontiguousarray(keys)
    dt = np.dtype((np.void, contig.dtype.itemsize * contig.shape[1]))
    _, unique_idx, inv_idx = np.unique(contig.view(dt), return_index=True, return_inverse=True)

    welded_verts = tri_verts[unique_idx]
    welded_uv = uv[unique_idx]
    welded_faces = inv_idx.reshape(-1, 3).astype(np.int64)

    material = PBRMaterial(
        name="Light3D_Material",
        baseColorTexture=atlas_img,
        metallicFactor=0.08,
        roughnessFactor=0.62,
    )
    visual = TextureVisuals(uv=welded_uv, image=atlas_img, material=material)
    tex_mesh = trimesh.Trimesh(vertices=welded_verts, faces=welded_faces, visual=visual, process=False)
    tex_mesh.fix_normals()
    return tex_mesh, atlas_img


def _apply_box_atlas_uv_and_texture(
    mesh: trimesh.Trimesh,
    texture_size: int = 1024,
) -> tuple[trimesh.Trimesh, Image.Image]:
    """Fast 3×2 triplanar box-projection UV atlas baking vertex RGB colors into PNG texture.

    Used for full 360° neural meshes (e.g. TripoSR) so game engines that ignore COLOR_0
    still display crisp albedo colors out of the box.
    """
    tex_s = int(np.clip(texture_size, 512, 2048))
    tile_w = tex_s // 3
    tile_h = tex_s // 2

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    fnorm = np.asarray(mesh.face_normals, dtype=np.float64)
    vrgb = _extract_vertex_rgb(mesh)

    # Classify each face into dominant axis: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    abs_n = np.abs(fnorm)
    axis = np.argmax(abs_n, axis=1)
    sign = np.take_along_axis(fnorm, axis[:, None], axis=1).ravel() >= 0
    face_slot = axis * 2 + np.where(sign, 0, 1)  # 0..5

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    norm_v = (verts - vmin) / span  # [0, 1]^3

    # Build atlas canvas + occupancy mask for gutter dilation
    atlas = np.zeros((tile_h * 2, tile_w * 3, 3), dtype=np.float32)
    counts = np.zeros((tile_h * 2, tile_w * 3), dtype=np.float32)

    tri_verts = verts[faces].reshape(-1, 3)
    tri_colors = vrgb[faces].reshape(-1, 3)
    tri_slot = np.repeat(face_slot, 3)
    tri_norm = norm_v[faces].reshape(-1, 3)

    # Project local (s, t) per axis
    s_all = np.empty(len(tri_verts), dtype=np.float32)
    t_all = np.empty(len(tri_verts), dtype=np.float32)
    for slot in range(6):
        m = tri_slot == slot
        if not np.any(m):
            continue
        p = tri_norm[m]
        if slot in (0, 1):
            s_all[m], t_all[m] = p[:, 2], p[:, 1]
        elif slot in (2, 3):
            s_all[m], t_all[m] = p[:, 0], p[:, 2]
        else:
            s_all[m], t_all[m] = p[:, 0], p[:, 1]

    pad = 0.03
    col_idx = tri_slot % 3
    row_idx = tri_slot // 3
    u = (col_idx + pad + s_all * (1.0 - 2.0 * pad)) / 3.0
    v = (row_idx + pad + t_all * (1.0 - 2.0 * pad)) / 2.0
    uv = np.column_stack([u, v]).astype(np.float32)

    # Splat face centroids & vertices onto atlas and dilate colors to eliminate seams
    px = np.clip(np.round(u * (atlas.shape[1] - 1)).astype(np.int32), 0, atlas.shape[1] - 1)
    py = np.clip(np.round((1.0 - v) * (atlas.shape[0] - 1)).astype(np.int32), 0, atlas.shape[0] - 1)
    np.add.at(atlas, (py, px), tri_colors.astype(np.float32))
    np.add.at(counts, (py, px), 1.0)

    # Also splat 3 interior barycentric samples per face so sparse triangles fill cleanly
    f_v0 = norm_v[faces[:, 0]]
    f_v1 = norm_v[faces[:, 1]]
    f_v2 = norm_v[faces[:, 2]]
    f_c_avg = np.mean(vrgb[faces].astype(np.float32), axis=1)
    f_center = (f_v0 + f_v1 + f_v2) / 3.0
    fs = np.empty(len(faces), dtype=np.float32)
    ft = np.empty(len(faces), dtype=np.float32)
    for slot in range(6):
        m = face_slot == slot
        if not np.any(m):
            continue
        p = f_center[m]
        if slot in (0, 1):
            fs[m], ft[m] = p[:, 2], p[:, 1]
        elif slot in (2, 3):
            fs[m], ft[m] = p[:, 0], p[:, 2]
        else:
            fs[m], ft[m] = p[:, 0], p[:, 1]
    cu = ((face_slot % 3) + pad + fs * (1.0 - 2.0 * pad)) / 3.0
    cv = ((face_slot // 3) + pad + ft * (1.0 - 2.0 * pad)) / 2.0
    cpx = np.clip(np.round(cu * (atlas.shape[1] - 1)).astype(np.int32), 0, atlas.shape[1] - 1)
    cpy = np.clip(np.round((1.0 - cv) * (atlas.shape[0] - 1)).astype(np.int32), 0, atlas.shape[0] - 1)
    np.add.at(atlas, (cpy, cpx), f_c_avg)
    np.add.at(counts, (cpy, cpx), 1.0)

    valid = counts > 0
    rgb_filled = np.zeros_like(atlas, dtype=np.uint8)
    if np.any(valid):
        rgb_filled[valid] = np.clip(atlas[valid] / counts[valid, None], 0, 255).astype(np.uint8)
        _, indices = ndimage.distance_transform_edt(~valid, return_indices=True)
        rgb_filled = rgb_filled[indices[0], indices[1]]
    else:
        rgb_filled[...] = 200

    # Gentle bilateral-like smoothing kills splat noise while preserving edges
    rgb_smooth = ndimage.gaussian_filter(rgb_filled.astype(np.float32), sigma=(0.9, 0.9, 0.0))
    atlas_img = Image.fromarray(np.clip(rgb_smooth, 0, 255).astype(np.uint8), mode="RGB")

    # Weld vertices sharing position & slot
    key_pos = np.round(tri_verts * 1e5).astype(np.int64)
    keys = np.hstack([key_pos, tri_slot[:, None].astype(np.int64)])
    contig = np.ascontiguousarray(keys)
    dt = np.dtype((np.void, contig.dtype.itemsize * contig.shape[1]))
    _, unique_idx, inv_idx = np.unique(contig.view(dt), return_index=True, return_inverse=True)

    welded_verts = tri_verts[unique_idx]
    welded_uv = uv[unique_idx]
    welded_faces = inv_idx.reshape(-1, 3).astype(np.int64)

    material = PBRMaterial(
        name="Light3D_Material",
        baseColorTexture=atlas_img,
        metallicFactor=0.05,
        roughnessFactor=0.72,
    )
    visual = TextureVisuals(uv=welded_uv, image=atlas_img, material=material)
    tex_mesh = trimesh.Trimesh(vertices=welded_verts, faces=welded_faces, visual=visual, process=False)
    tex_mesh.fix_normals()
    return tex_mesh, atlas_img


def _srgb_to_linear_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert IEC 61966-2-1 sRGB uint8 colors to linear RGB uint8 for glTF 2.0 COLOR_0."""
    c = np.clip(rgb_u8.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    return np.clip(np.round(lin * 255.0), 0, 255).astype(np.uint8)


def _rasterize_tri_zbuf(
    canvas: np.ndarray,
    zbuf: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    c0: np.ndarray,
    x1: float,
    y1: float,
    z1: float,
    c1: np.ndarray,
    x2: float,
    y2: float,
    z2: float,
    c2: np.ndarray,
) -> None:
    """Barycentric triangle rasterizer with Z-buffer into a float32 canvas."""
    h, w = zbuf.shape
    minx = max(0, int(np.floor(min(x0, x1, x2))))
    maxx = min(w - 1, int(np.ceil(max(x0, x1, x2))))
    miny = max(0, int(np.floor(min(y0, y1, y2))))
    maxy = min(h - 1, int(np.ceil(max(y0, y1, y2))))
    if maxx < minx or maxy < miny:
        return
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-8:
        return
    inv_d = 1.0 / denom
    xs = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
    ys = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
    w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) * inv_d
    w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) * inv_d
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not np.any(inside):
        return
    z = w0 * z0 + w1 * z1 + w2 * z2
    sub_z = zbuf[miny : maxy + 1, minx : maxx + 1]
    upd = inside & (z > sub_z)
    if not np.any(upd):
        return
    sub_z[upd] = z[upd]
    sub_c = canvas[miny : maxy + 1, minx : maxx + 1]
    sub_c[upd] = (w0[..., None] * c0 + w1[..., None] * c1 + w2[..., None] * c2)[upd]


def _find_best_xy_alignment(
    verts: np.ndarray,
    faces: np.ndarray,
    mask_bool: np.ndarray,
) -> tuple[float, float, float, float, tuple[int, int, int, int]]:
    """Align mesh front XY silhouette to foreground cutout crop maximizing IoU."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0 or len(ys) == 0:
        h, w = mask_bool.shape
        return 0.0, 1.0, 0.0, 0.0, (0, 0, w, h)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_m = mask_bool[y0:y1, x0:x1]

    s = 96
    m_small = np.asarray(Image.fromarray((crop_m * 255).astype(np.uint8)).resize((s, s), Image.NEAREST)) > 127

    vx0, vx1 = float(verts[:, 0].min()), float(verts[:, 0].max())
    vy0, vy1 = float(verts[:, 1].min()), float(verts[:, 1].max())
    nx = (verts[:, 0] - vx0) / max(vx1 - vx0, 1e-6)
    ny = 1.0 - (verts[:, 1] - vy0) / max(vy1 - vy0, 1e-6)

    dummy = np.zeros((s, s, 1), dtype=np.float32)
    zb = np.full((s, s), -1e9, dtype=np.float32)
    sx_p = (nx * (s - 1)).astype(np.float32)
    sy_p = (ny * (s - 1)).astype(np.float32)
    vz = verts[:, 2].astype(np.float32)
    ones = np.ones(1, dtype=np.float32)
    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        _rasterize_tri_zbuf(dummy, zb, sx_p[i0], sy_p[i0], vz[i0], ones, sx_p[i1], sy_p[i1], vz[i1], ones, sx_p[i2], sy_p[i2], vz[i2], ones)
    m_mesh = zb > -1e8

    best_iou = -1.0
    best_sc, best_dx, best_dy = 1.0, 0.0, 0.0
    grid_u, grid_v = np.meshgrid(np.linspace(0.0, 1.0, s), np.linspace(0.0, 1.0, s))
    for sc in (0.94, 0.97, 1.0, 1.03, 1.06):
        for dx in (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06):
            for dy in (-0.04, -0.02, 0.0, 0.02, 0.04):
                su = np.round((0.5 + (grid_u - 0.5) * sc + dx) * (s - 1)).astype(np.int32)
                sv = np.round((0.5 + (grid_v - 0.5) * sc + dy) * (s - 1)).astype(np.int32)
                inb = (su >= 0) & (su < s) & (sv >= 0) & (sv < s)
                sampled = np.zeros_like(m_small)
                sampled[inb] = m_small[sv[inb], su[inb]]
                inter = float(np.sum(sampled & m_mesh))
                union = float(np.sum(sampled | m_mesh))
                iou = inter / max(union, 1.0)
                if iou > best_iou:
                    best_iou = iou
                    best_sc, best_dx, best_dy = sc, dx, dy
    return best_iou, best_sc, best_dx, best_dy, (x0, y0, x1, y1)


def _apply_hybrid_front_uv_and_texture(
    mesh: trimesh.Trimesh,
    image: PreprocessedImage,
    texture_size: int = 1024,
) -> tuple[trimesh.Trimesh, Image.Image]:
    """Square 6-tile atlas combining crisp front-image projection with smooth neural colors.

    Layout inside (tex_s x tex_s):
      Top-left  (512x512 @ 1K): +Z Front (high-res input image gated by eroded mask & Z-buffer)
      Top-right (512x512 @ 1K): -Z Back  (smooth barycentric neural colors + occluded +Z faces)
      Bottom 4 strips (256x512): +X, -X, +Y, -Y (smooth barycentric neural colors, zero stretching)
    """
    tex_s = int(np.clip(texture_size, 512, 2048))
    # Round down to multiple of 4 so all tiles partition cleanly
    tex_s = (tex_s // 4) * 4
    half = tex_s // 2
    quarter = tex_s // 4

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    fnorm = np.asarray(mesh.face_normals, dtype=np.float32)
    vnorm = np.asarray(mesh.vertex_normals, dtype=np.float32)
    vrgb = _extract_vertex_rgb(mesh).astype(np.float32)

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    norm_v = (verts - vmin) / span  # [0, 1]^3

    # Build foreground alignment & eroded inner mask (prevents white anti-alias fringe bleed)
    fg = image.mask > 0.40
    use_photo = False
    crop_rgb: np.ndarray | None = None
    crop_conf: np.ndarray | None = None
    sc, dx, dy = 1.0, 0.0, 0.0
    if np.any(fg):
        iou, sc, dx, dy, (cx0, cy0, cx1, cy1) = _find_best_xy_alignment(verts, faces, fg)
        if iou >= 0.60:
            use_photo = True
            fg_inner = ndimage.binary_erosion(fg, iterations=2)
            if not np.any(fg_inner):
                fg_inner = fg
            dilated = _dilate_colors_into_background(image.rgba[..., :3], fg_inner)
            conf = ndimage.gaussian_filter(fg_inner.astype(np.float32), sigma=1.0)
            conf = np.clip((conf - 0.15) / 0.70, 0.0, 1.0)
            crop_rgb = dilated[cy0:cy1, cx0:cx1].astype(np.float32)
            crop_conf = conf[cy0:cy1, cx0:cx1]

    # Classify each face: give ALL front-facing curved surfaces (fn.z > 0.25) to the unified
    # +Z front tile so rounded visors, bevels, and snouts never tear into side tiles.
    abs_n = np.abs(fnorm)
    axis = np.argmax(abs_n, axis=1)
    sign = np.take_along_axis(fnorm, axis[:, None], axis=1).ravel() >= 0.0
    face_slot = axis * 2 + np.where(sign, 0, 1)
    face_slot[fnorm[:, 2] > 0.25] = 4

    # Reassign deeply occluded +Z faces (e.g. rear leg behind front leg) to -Z
    # so the front photo never ghosts onto hidden geometry.
    front_faces = np.where(face_slot == 4)[0]
    if use_photo and len(front_faces) > 0:
        zb_res = 256
        fzb = np.full((zb_res, zb_res), -1e9, dtype=np.float32)
        fdummy = np.zeros((zb_res, zb_res, 1), dtype=np.float32)
        fx = (norm_v[:, 0] * (zb_res - 1)).astype(np.float32)
        fy = ((1.0 - norm_v[:, 1]) * (zb_res - 1)).astype(np.float32)
        fz = verts[:, 2]
        ones = np.ones(1, dtype=np.float32)
        for tri in faces:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            _rasterize_tri_zbuf(fdummy, fzb, fx[i0], fy[i0], fz[i0], ones, fx[i1], fy[i1], fz[i1], ones, fx[i2], fy[i2], fz[i2], ones)
        c_pts = (norm_v[faces[front_faces, 0]] + norm_v[faces[front_faces, 1]] + norm_v[faces[front_faces, 2]]) / 3.0
        c_z = (fz[faces[front_faces, 0]] + fz[faces[front_faces, 1]] + fz[faces[front_faces, 2]]) / 3.0
        cpx = np.clip(np.round(c_pts[:, 0] * (zb_res - 1)).astype(np.int32), 0, zb_res - 1)
        cpy = np.clip(np.round((1.0 - c_pts[:, 1]) * (zb_res - 1)).astype(np.int32), 0, zb_res - 1)
        occ_tol = 0.12 * float(span[2])
        occluded = (fzb[cpy, cpx] - c_z) > occ_tol
        face_slot[front_faces[occluded]] = 5

    # Tile pixel boxes: (x_start, y_start, x_end, y_end)
    tile_rects = {
        4: (0, 0, half, half),                # +Z Front (full 512x512 @ 1K)
        5: (half, 0, tex_s, half),            # -Z Back  (full 512x512 @ 1K)
        0: (0, half, quarter, tex_s),         # +X Right
        1: (quarter, half, half, tex_s),      # -X Left
        2: (half, half, half + quarter, tex_s),  # +Y Top
        3: (half + quarter, half, tex_s, tex_s),  # -Y Bottom
    }

    def _project_slot(slot: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if slot == 4:  # +Z front
            return p[:, 0], p[:, 1], p[:, 2]
        if slot == 5:  # -Z back
            return 1.0 - p[:, 0], p[:, 1], -p[:, 2]
        if slot == 0:  # +X right
            return 1.0 - p[:, 2], p[:, 1], p[:, 0]
        if slot == 1:  # -X left
            return p[:, 2], p[:, 1], -p[:, 0]
        if slot == 2:  # +Y top
            return p[:, 0], 1.0 - p[:, 2], p[:, 1]
        return p[:, 0], p[:, 2], -p[:, 1]  # -Y bottom

    atlas = np.full((tex_s, tex_s, 3), 128, dtype=np.uint8)
    tri_orig_idx = faces.reshape(-1)
    tri_verts = verts[tri_orig_idx]
    tri_slot = np.repeat(face_slot, 3)
    tri_norm = norm_v[tri_orig_idx]
    uv = np.zeros((len(tri_verts), 2), dtype=np.float32)

    for slot in range(6):
        x0, y0, x1, y1 = tile_rects[slot]
        tw, th = x1 - x0, y1 - y0
        pad_x = max(3, int(tw * 0.025))
        pad_y = max(3, int(th * 0.025))
        inner_w = max(tw - 1 - 2 * pad_x, 1)
        inner_h = max(th - 1 - 2 * pad_y, 1)

        s_all, t_all, d_all = _project_slot(slot, norm_v)

        # Assign UV coordinates for all corner vertices in this slot
        m_tri = tri_slot == slot
        if np.any(m_tri):
            ms, mt, _ = _project_slot(slot, tri_norm[m_tri])
            px_u = x0 + pad_x + np.clip(ms, 0.0, 1.0) * inner_w
            py_v = y0 + pad_y + (1.0 - np.clip(mt, 0.0, 1.0)) * inner_h
            uv[m_tri, 0] = (px_u + 0.5) / tex_s
            uv[m_tri, 1] = 1.0 - ((py_v + 0.5) / tex_s)

        slot_face_ids = np.where(face_slot == slot)[0]
        if len(slot_face_ids) == 0:
            continue

        tile_c = np.zeros((th, tw, 3), dtype=np.float32)
        tile_z = np.full((th, tw), -1e9, dtype=np.float32)
        # Only track front-normal buffer on +Z when projecting the input image
        do_photo_tile = slot == 4 and use_photo and crop_rgb is not None and crop_conf is not None
        tile_aux = np.zeros((th, tw, 3), dtype=np.float32) if do_photo_tile else None
        tile_az = np.full((th, tw), -1e9, dtype=np.float32) if do_photo_tile else None

        px_loc = (pad_x + np.clip(s_all, 0.0, 1.0) * inner_w).astype(np.float32)
        py_loc = (pad_y + (1.0 - np.clip(t_all, 0.0, 1.0)) * inner_h).astype(np.float32)

        for fi in slot_face_ids:
            i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            _rasterize_tri_zbuf(
                tile_c,
                tile_z,
                px_loc[i0],
                py_loc[i0],
                float(d_all[i0]),
                vrgb[i0],
                px_loc[i1],
                py_loc[i1],
                float(d_all[i1]),
                vrgb[i1],
                px_loc[i2],
                py_loc[i2],
                float(d_all[i2]),
                vrgb[i2],
            )
            if tile_aux is not None and tile_az is not None:
                # Track exact (u_mesh, w_mesh, vertex_normal.z) across the front tile
                a0 = np.array([s_all[i0], 1.0 - t_all[i0], vnorm[i0, 2]], dtype=np.float32)
                a1 = np.array([s_all[i1], 1.0 - t_all[i1], vnorm[i1, 2]], dtype=np.float32)
                a2 = np.array([s_all[i2], 1.0 - t_all[i2], vnorm[i2, 2]], dtype=np.float32)
                _rasterize_tri_zbuf(
                    tile_aux,
                    tile_az,
                    px_loc[i0],
                    py_loc[i0],
                    float(d_all[i0]),
                    a0,
                    px_loc[i1],
                    py_loc[i1],
                    float(d_all[i1]),
                    a1,
                    px_loc[i2],
                    py_loc[i2],
                    float(d_all[i2]),
                    a2,
                )

        valid = tile_z > -1e8
        if do_photo_tile and tile_aux is not None and crop_rgb is not None and crop_conf is not None:
            ch, cw, _ = crop_rgb.shape
            u_al = 0.5 + (tile_aux[..., 0] - 0.5) * sc + dx
            w_al = 0.5 + (tile_aux[..., 1] - 0.5) * sc + dy
            inb = (u_al >= 0.0) & (u_al <= 1.0) & (w_al >= 0.0) & (w_al <= 1.0)
            su = np.clip(np.round(u_al * (cw - 1)).astype(np.int32), 0, cw - 1)
            sw = np.clip(np.round(w_al * (ch - 1)).astype(np.int32), 0, ch - 1)
            proj_rgb = crop_rgb[sw, su]
            m_conf = np.where(inb, crop_conf[sw, su], 0.0)
            nz_w = np.clip((tile_aux[..., 2] - 0.16) / 0.28, 0.0, 1.0)
            blend = (m_conf * nz_w)[..., None]
            tile_c[valid] = tile_c[valid] * (1.0 - blend[valid]) + proj_rgb[valid] * blend[valid]

        # Dilate inside THIS tile only so seams never bleed across neighboring tiles
        tile_u8 = np.clip(np.round(tile_c), 0, 255).astype(np.uint8)
        if np.any(valid):
            if not np.all(valid):
                _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
                tile_u8 = tile_u8[idx[0], idx[1]]
        else:
            tile_u8[...] = 128
        atlas[y0:y1, x0:x1] = tile_u8

    atlas_img = Image.fromarray(atlas, mode="RGB")

    # Weld vertices sharing quantized position and tile slot so GLB stays compact
    key_pos = np.round(tri_verts * 1e5).astype(np.int64)
    keys = np.hstack([key_pos, tri_slot[:, None].astype(np.int64)])
    contig = np.ascontiguousarray(keys)
    dt = np.dtype((np.void, contig.dtype.itemsize * contig.shape[1]))
    _, unique_idx, inv_idx = np.unique(contig.view(dt), return_index=True, return_inverse=True)

    welded_verts = tri_verts[unique_idx]
    welded_uv = uv[unique_idx]
    welded_normals = vnorm[tri_orig_idx[unique_idx]]
    welded_faces = inv_idx.reshape(-1, 3).astype(np.int64)

    material = PBRMaterial(
        name="Light3D_Material",
        baseColorTexture=atlas_img,
        metallicFactor=0.06,
        roughnessFactor=0.66,
    )
    visual = TextureVisuals(uv=welded_uv, image=atlas_img, material=material)
    tex_mesh = trimesh.Trimesh(
        vertices=welded_verts,
        faces=welded_faces,
        vertex_normals=welded_normals,
        visual=visual,
        process=False,
    )
    return tex_mesh, atlas_img


def _export_obj_with_mtl(mesh: trimesh.Trimesh, obj_path: Path, texture_img: Image.Image | None, tex_name: str = "albedo.png") -> None:
    """Export clean OBJ (with optional MTL + albedo texture) compatible with Blender/Unity/Godot."""
    mtl_path = obj_path.with_suffix(".mtl")
    lines = ["# Exported by Light3D — https://github.com/light3d", ""]
    if texture_img is not None and hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        lines.append(f"mtllib {mtl_path.name}")
        lines.append("usemtl Light3D_Material")
        mtl_content = "\n".join(
            [
                "# Light3D Material",
                "newmtl Light3D_Material",
                "Ka 1.000 1.000 1.000",
                "Kd 1.000 1.000 1.000",
                "Ks 0.080 0.080 0.080",
                "Ns 32.0",
                "d 1.0",
                "illum 2",
                f"map_Kd {tex_name}",
                "",
            ]
        )
        mtl_path.write_text(mtl_content, encoding="utf-8")

    verts = np.asarray(mesh.vertices)
    norms = np.asarray(mesh.vertex_normals)
    faces = np.asarray(mesh.faces)
    has_uv = texture_img is not None and hasattr(mesh.visual, "uv") and mesh.visual.uv is not None
    uvs = np.asarray(mesh.visual.uv) if has_uv else None
    has_vc = (not has_uv) and hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None
    vcs = np.asarray(mesh.visual.vertex_colors) / 255.0 if has_vc else None

    for i, v in enumerate(verts):
        if vcs is not None:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {vcs[i,0]:.4f} {vcs[i,1]:.4f} {vcs[i,2]:.4f}")
        else:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")

    if uvs is not None:
        for uv in uvs:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")

    for n in norms:
        lines.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}")

    for f in faces:
        i0, i1, i2 = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        if has_uv:
            lines.append(f"f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}")
        else:
            lines.append(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}")

    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def optimize_and_export(
    raw: RawMeshResult,
    image: PreprocessedImage,
    options: GenerationOptions,
    asset_dir: Path,
    progress: ProgressCallback,
    input_bytes: bytes | None = None,
) -> ExportBundle:
    """Run full game-ready optimization, UV baking, topology reporting, and multi-format export."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    mesh = raw.mesh.copy()
    raw_verts = len(mesh.vertices)
    raw_faces = len(mesh.faces)

    # 1. Remove floating islands
    floaters_removed = 0
    if options.remove_floaters:
        progress("optimize", 80.0, "Removing floating mesh fragments…")
        mesh, floaters_removed = _remove_floating_islands(mesh)

    # 2. Repair winding / normals / degenerate faces
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)

    # 3. Volume-preserving smoothing
    if options.smooth_iterations > 0:
        progress("optimize", 84.0, f"Taubin smoothing ({options.smooth_iterations} passes)…")
        mesh = _taubin_smooth(mesh, iterations=int(np.clip(options.smooth_iterations, 0, 8)))

    # 4. Quadric edge-collapse decimation to target game triangle budget
    if options.target_triangles > 0 and len(mesh.faces) > options.target_triangles:
        progress("optimize", 88.0, f"Decimating {len(mesh.faces):,} → {options.target_triangles:,} triangles…")
        mesh = _decimate_mesh(mesh, int(options.target_triangles))
        if not mesh.is_watertight:
            try:
                trimesh.repair.fill_holes(mesh)
            except Exception:
                pass

    # 5. Center, normalize scale, and rest cleanly on Y=0
    mesh = _normalize_and_ground(
        mesh,
        normalize_size=float(np.clip(options.normalize_size, 0.1, 20.0)),
        auto_ground=options.auto_ground,
    )
    mesh.fix_normals()

    # Keep a clean vertex-colored mesh for PLY / STL topology stats before UV seam splitting
    topo_mesh = mesh.copy()
    is_watertight = bool(topo_mesh.is_watertight)
    try:
        components = len(topo_mesh.split(only_watertight=False))
    except Exception:
        components = 1
    bounds = topo_mesh.bounds
    dims = (bounds[1] - bounds[0]).tolist() if bounds is not None else [0.0, 0.0, 0.0]

    # 6. Optional UV unwrapping & albedo texture baking
    texture_img: Image.Image | None = None
    export_mesh = mesh
    uv_mode = "vertex_color"
    if options.bake_texture and raw.projection_mode in ("dual_planar", "hybrid_front", "box_atlas"):
        progress("texture", 92.0, f"Baking {options.texture_size}px game-ready UV albedo atlas…")
        if raw.projection_mode == "dual_planar":
            export_mesh, texture_img = _apply_dual_planar_uv_and_texture(
                mesh,
                image=image,
                texture_size=options.texture_size,
                relief_mode=options.relief_mode,
            )
            uv_mode = "dual_planar_atlas"
        elif raw.projection_mode == "hybrid_front":
            export_mesh, texture_img = _apply_hybrid_front_uv_and_texture(
                mesh,
                image=image,
                texture_size=options.texture_size,
            )
            uv_mode = "hybrid_front_atlas"
        else:
            export_mesh, texture_img = _apply_box_atlas_uv_and_texture(
                mesh,
                texture_size=options.texture_size,
            )
            uv_mode = "box_triplanar_atlas"

    # Save source, cutout, optional depth preview & thumbnail
    progress("export", 96.0, "Exporting game-ready 3D assets…")
    files: dict[str, str] = {}

    if input_bytes:
        inp_path = asset_dir / "input.png"
        inp_path.write_bytes(input_bytes)
        files["input"] = inp_path.name

    cutout_path = asset_dir / "cutout.png"
    cutout_path.write_bytes(image.preview_png_bytes())
    files["cutout"] = cutout_path.name

    # Clean square thumbnail on dark studio matte for history panel
    thumb_bg = Image.new("RGBA", (256, 256), (26, 29, 33, 255))
    fg_thumb = Image.fromarray(image.rgba, mode="RGBA").resize((220, 220), Image.LANCZOS)
    thumb_bg.alpha_composite(fg_thumb, (18, 18))
    thumb_path = asset_dir / "thumb.png"
    thumb_bg.convert("RGB").save(thumb_path, optimize=True)
    files["thumb"] = thumb_path.name

    if raw.depth_map is not None:
        dm = np.clip(raw.depth_map * 255.0, 0, 255).astype(np.uint8)
        depth_path = asset_dir / "depth.png"
        Image.fromarray(dm, mode="L").save(depth_path)
        files["depth"] = depth_path.name

    if texture_img is not None:
        tex_path = asset_dir / "albedo.png"
        texture_img.save(tex_path, optimize=True)
        files["texture"] = tex_path.name

    # Primary GLB export (embedded sRGB texture OR linear COLOR_0 vertex colors per glTF 2.0 spec)
    glb_path = asset_dir / "model.glb"
    glb_mesh = export_mesh
    if (
        texture_img is None
        and raw.metadata.get("vertex_color_space") == "srgb_requires_gltf_linear"
        and hasattr(export_mesh.visual, "vertex_colors")
        and export_mesh.visual.vertex_colors is not None
    ):
        glb_mesh = export_mesh.copy()
        vc = np.asarray(glb_mesh.visual.vertex_colors).copy()
        vc[:, :3] = _srgb_to_linear_u8(vc[:, :3])
        glb_mesh.visual.vertex_colors = vc
    glb_bytes = glb_mesh.export(file_type="glb", include_normals=True)
    glb_path.write_bytes(glb_bytes)
    files["glb"] = glb_path.name

    # OBJ + MTL export
    obj_path = asset_dir / "model.obj"
    _export_obj_with_mtl(export_mesh, obj_path, texture_img, tex_name="albedo.png")
    files["obj"] = obj_path.name
    if (asset_dir / "model.mtl").exists():
        files["mtl"] = "model.mtl"

    # PLY (preserves crisp vertex colors on unified topology)
    ply_path = asset_dir / "model.ply"
    ply_path.write_bytes(topo_mesh.export(file_type="ply"))
    files["ply"] = ply_path.name

    # STL (watertight binary geometry for 3D printing / collision)
    stl_path = asset_dir / "model.stl"
    stl_path.write_bytes(topo_mesh.export(file_type="stl"))
    files["stl"] = stl_path.name

    opt_ms = int((time.monotonic() - t0) * 1000)
    report: dict[str, Any] = {
        "engine_id": raw.engine_id,
        "engine_metadata": raw.metadata,
        "uv_mode": uv_mode,
        "has_texture": texture_img is not None,
        "texture_size": options.texture_size if texture_img is not None else 0,
        "vertices_raw": raw_verts,
        "triangles_raw": raw_faces,
        "vertices": int(len(export_mesh.vertices)),
        "triangles": int(len(export_mesh.faces)),
        "vertices_topology": int(len(topo_mesh.vertices)),
        "triangles_topology": int(len(topo_mesh.faces)),
        "watertight": is_watertight,
        "connected_components": components,
        "floaters_removed": floaters_removed,
        "dimensions_m": [round(float(d), 4) for d in dims],
        "glb_size_kb": round(len(glb_bytes) / 1024.0, 1),
        "optimize_ms": opt_ms,
        "preprocess": image.stats(),
        "options": {
            "preset_id": options.preset_id,
            "bg_mode": options.bg_mode,
            "grid_resolution": options.grid_resolution,
            "depth_strength": options.depth_strength,
            "relief_mode": options.relief_mode,
            "detail_strength": options.detail_strength,
            "smooth_iterations": options.smooth_iterations,
            "target_triangles": options.target_triangles,
            "auto_ground": options.auto_ground,
            "bake_texture": options.bake_texture,
            "texture_size": options.texture_size,
        },
        "files": files,
    }

    report_path = asset_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    files["report"] = report_path.name

    return ExportBundle(asset_dir=asset_dir, files=files, report=report)


def create_obj_bundle_zip(asset_dir: Path, zip_path: Path) -> Path:
    """Bundle model.obj + model.mtl + albedo.png + report.json into a clean zip archive."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ("model.obj", "model.mtl", "albedo.png", "report.json"):
            p = asset_dir / name
            if p.exists():
                zf.write(p, arcname=name)
    return zip_path
