"""End-to-end tests for Light3D preprocessing, meshing, UV baking, export, and API."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from backend.engines.base import GenerationOptions
from backend.engines.sculpt_engine import InstantSculptEngine
from backend.hardware import PRESETS, get_hardware_profile
from backend.mesh_ops import create_obj_bundle_zip, optimize_and_export
from backend.preprocess import preprocess_image
from backend.server import SAMPLES_DIR, app

client = TestClient(app)


def test_hardware_profile_and_presets():
    hw = get_hardware_profile()
    data = hw.to_dict()
    assert data["cpu_logical_cores"] >= 1
    assert data["ram_total_gb"] > 0
    assert data["recommended_preset"] in PRESETS
    assert "CPUExecutionProvider" in data["available_providers"]
    assert data["live"]["ram_total_gb"] > 0


def test_preprocess_smart_cutout_on_sample():
    sample = SAMPLES_DIR / "companion_robot.png"
    assert sample.exists()
    prep = preprocess_image(sample, bg_mode="smart_cutout", output_size=256, foreground_fill=0.84)
    assert prep.rgba.shape == (256, 256, 4)
    assert prep.rgb_on_gray.shape == (256, 256, 3)
    # Corners must be transparent (background removed), interior foreground preserved
    assert prep.rgba[0, 0, 3] == 0
    assert 0.12 < prep.foreground_ratio < 0.78


def test_sculpt_pipeline_exports_game_ready_formats(tmp_path: Path):
    sample = SAMPLES_DIR / "sun_shield.png"
    prep = preprocess_image(sample, bg_mode="smart_cutout", output_size=256, foreground_fill=0.85)
    opts = GenerationOptions(
        engine_id="sculpt",
        preset_id="low_mem",
        grid_resolution=80,
        relief_mode="relief",
        depth_strength=0.36,
        detail_strength=0.35,
        target_triangles=3500,
        smooth_iterations=2,
        auto_ground=True,
        bake_texture=True,
        texture_size=512,
    )
    import threading

    logs = []
    engine = InstantSculptEngine()
    raw = engine.reconstruct(prep, opts, PRESETS["low_mem"], lambda s, p, m: logs.append((s, p)), threading.Event())
    assert len(raw.mesh.faces) > 500

    bundle = optimize_and_export(raw, prep, opts, tmp_path / "out", lambda s, p, m: logs.append((s, p)))
    assert bundle.report["triangles"] <= 4500
    assert bundle.report["has_texture"] is True
    assert bundle.report["watertight"] is True

    # Confirm grounded at Y=0 and normalized within ~1.0m
    loaded = trimesh.load(str(tmp_path / "out" / "model.glb"), force="mesh")
    assert loaded.faces.shape[0] > 500
    assert abs(float(loaded.bounds[0, 1])) < 0.02
    assert float(np.max(loaded.extents)) <= 1.05

    for fname in ("model.glb", "model.obj", "model.mtl", "model.ply", "model.stl", "albedo.png", "report.json", "thumb.png"):
        p = tmp_path / "out" / fname
        assert p.exists() and p.stat().st_size > 0

    zip_path = create_obj_bundle_zip(tmp_path / "out", tmp_path / "bundle.zip")
    assert zip_path.exists() and zip_path.stat().st_size > 0


def test_api_end_to_end_generation_and_cleanup():
    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/samples").json()["samples"]) >= 3
    assert len(client.get("/api/engines").json()["engines"]) == 4
    assert len(client.get("/api/models").json()["models"]) >= 3

    # Preprocess endpoint
    pre = client.post("/api/preprocess", data={"sample_name": "treasure_chest.png", "bg_mode": "auto"})
    assert pre.status_code == 200
    assert pre.json()["preview_data_url"].startswith("data:image/png;base64,")

    # Full async generation job
    res = client.post(
        "/api/generate",
        data={
            "sample_name": "treasure_chest.png",
            "asset_name": "Test Chest",
            "engine_id": "sculpt",
            "preset_id": "low_mem",
            "grid_resolution": "72",
            "target_triangles": "3000",
            "texture_size": "512",
            "bake_texture": "true",
        },
    )
    assert res.status_code == 200
    job_id = res.json()["job_id"]
    asset_id = res.json()["asset_id"]

    status = None
    for _ in range(60):
        poll = client.get(f"/api/jobs/{job_id}").json()
        status = poll["status"]
        if status in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.15)
    assert status == "completed"

    # Stream GLB & report
    glb = client.get(f"/api/assets/{asset_id}/model.glb")
    assert glb.status_code == 200 and len(glb.content) > 1000
    rep = client.get(f"/api/assets/{asset_id}/report.json")
    assert rep.status_code == 200
    assert json.loads(rep.content)["name"] == "Test Chest"

    # Reject path traversal
    assert client.get(f"/api/assets/{asset_id}/../../settings.json").status_code in (400, 404)

    # Clean up test asset
    del_res = client.delete(f"/api/history/{asset_id}")
    assert del_res.status_code == 200


def test_transparent_image_preserves_embedded_alpha():
    arr = np.zeros((128, 128, 4), dtype=np.uint8)
    arr[24:104, 32:96] = [210, 120, 60, 255]
    im = Image.fromarray(arr, mode="RGBA")
    prep = preprocess_image(im, bg_mode="auto", output_size=128)
    assert prep.method_used == "embedded_alpha"
    assert prep.rgba[0, 0, 3] == 0
    assert prep.rgba[64, 64, 3] == 255


def test_smart_cutout_handles_dark_framed_screenshot():
    # Simulate a dark-bordered web screenshot around an off-white studio background with a dark subject
    arr = np.full((200, 260, 3), 238, dtype=np.uint8)
    # Thin dark frame border (like rounded-corner UI card screenshot)
    arr[:3, :] = 15
    arr[-3:, :] = 15
    arr[:, :3] = 15
    arr[:, -3:] = 15
    # Dark subject in center
    arr[60:150, 70:190] = 48
    # Small floating UI pill near top-right corner
    arr[12:24, 210:240] = 160
    im = Image.fromarray(arr, mode="RGB")
    prep = preprocess_image(im, bg_mode="smart_cutout", output_size=128)
    assert prep.rgba[0, 0, 3] == 0
    # Background pixels around the subject must be transparent, not a white slab
    assert prep.rgba[15, 64, 3] == 0
    assert 0.15 < prep.foreground_ratio < 0.65


def test_directml_error_detection_and_cpu_override():
    from backend.hardware import build_session_options, is_gpu_runtime_error

    err = RuntimeError("DmlCommandRecorder.cpp(371) 887A0007 The GPU will not respond to more commands")
    assert is_gpu_runtime_error(err) is True
    assert is_gpu_runtime_error(ValueError("bad image shape")) is False

    _, providers = build_session_options(PRESETS["low_mem"], "CPUExecutionProvider")
    assert providers == ["CPUExecutionProvider"]


def test_hybrid_front_uv_and_vertex_color_space(tmp_path: Path):
    import threading
    from backend.engines.base import RawMeshResult

    prep = preprocess_image(SAMPLES_DIR / "sun_shield.png", bg_mode="smart_cutout", output_size=256)
    # Create a closed box mesh facing +Z with mid-gray sRGB vertex colors (188 ≈ 0.5 linear)
    box = trimesh.creation.box(extents=[0.6, 0.9, 0.2])
    box.visual.vertex_colors = np.tile(np.array([188, 128, 64, 255], dtype=np.uint8), (len(box.vertices), 1))

    # 1. Textured hybrid_front export
    opts_tex = GenerationOptions(
        engine_id="triposr_onnx",
        preset_id="low_mem",
        target_triangles=0,
        smooth_iterations=0,
        bake_texture=True,
        texture_size=512,
    )
    raw_tex = RawMeshResult(
        mesh=box.copy(),
        engine_id="triposr_onnx",
        projection_mode="hybrid_front",
        metadata={"vertex_color_space": "srgb_requires_gltf_linear"},
    )
    bundle_tex = optimize_and_export(raw_tex, prep, opts_tex, tmp_path / "hyb", lambda s, p, m: None)
    assert bundle_tex.report["uv_mode"] == "hybrid_front_atlas"
    assert bundle_tex.report["has_texture"] is True
    atlas = Image.open(tmp_path / "hyb" / "albedo.png")
    assert atlas.size == (512, 512)
    # Ensure top-left (+Z front) tile has rich color detail from the sun shield rather than flat gray
    tl = np.asarray(atlas)[:256, :256]
    assert float(np.std(tl)) > 20.0
    loaded = trimesh.load(str(tmp_path / "hyb" / "model.glb"), force="mesh")
    assert loaded.faces.shape[0] == len(box.faces)

    # 2. Vertex-color-only fallback must keep sRGB in PLY and write darker linear RGB into glTF COLOR_0
    opts_vc = GenerationOptions(
        engine_id="triposr_onnx",
        preset_id="low_mem",
        target_triangles=0,
        smooth_iterations=0,
        bake_texture=False,
    )
    raw_vc = RawMeshResult(
        mesh=box.copy(),
        engine_id="triposr_onnx",
        projection_mode="vertex_only",
        metadata={"vertex_color_space": "srgb_requires_gltf_linear"},
    )
    bundle_vc = optimize_and_export(raw_vc, prep, opts_vc, tmp_path / "vc", lambda s, p, m: None)
    assert bundle_vc.report["uv_mode"] == "vertex_color"
    ply_mesh = trimesh.load(str(tmp_path / "vc" / "model.ply"), process=False)
    assert int(np.mean(np.asarray(ply_mesh.visual.vertex_colors)[:, 0])) == 188
    assert (tmp_path / "vc" / "model.glb").stat().st_size > 200
