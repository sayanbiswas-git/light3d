"""Base interface and shared data classes for reconstruction engines."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import trimesh

from backend.hardware import HardwarePreset
from backend.preprocess import PreprocessedImage


class GenerationCancelled(Exception):
    """Raised when a user cancels an active generation job."""


ProgressCallback = Callable[[str, float, str], None]


@dataclass
class GenerationOptions:
    engine_id: str = "sculpt"
    preset_id: str = "low_mem"
    bg_mode: str = "auto"
    foreground_fill: float = 0.84
    # Engine-specific controls
    grid_resolution: int = 128  # Marching cubes / SDF grid resolution
    depth_strength: float = 0.36  # Thickness / relief depth for sculpt & depth engines
    relief_mode: str = "symmetric"  # "symmetric" | "relief" | "extrude"
    detail_strength: float = 0.32  # Micro-emboss relief from luminance & edges
    mc_threshold: float = 25.0  # TripoSR marching cubes iso-level (density space)
    seed: int = 42
    # Game-ready post-processing
    remove_floaters: bool = True
    smooth_iterations: int = 2
    target_triangles: int = 8000
    auto_ground: bool = True
    bake_texture: bool = True
    texture_size: int = 1024
    normalize_size: float = 1.0
    export_formats: list[str] = field(default_factory=lambda: ["glb", "obj", "ply", "stl"])
    provider_override: str | None = None


@dataclass
class RawMeshResult:
    mesh: trimesh.Trimesh
    engine_id: str
    projection_mode: str  # "dual_planar" | "hybrid_front" | "box_atlas" | "vertex_only"
    metadata: dict[str, Any] = field(default_factory=dict)
    depth_map: np.ndarray | None = None  # optional debug preview


class ReconstructionEngine(ABC):
    id: str = ""
    name: str = ""
    tagline: str = ""
    description: str = ""
    requires_model: str | None = None
    supports_360_hallucination: bool = False
    vram_hint: str = ""
    speed_hint: str = ""

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return (available, human-readable status message)."""

    @abstractmethod
    def reconstruct(
        self,
        image: PreprocessedImage,
        options: GenerationOptions,
        preset: HardwarePreset,
        progress: ProgressCallback,
        cancel_event: threading.Event,
    ) -> RawMeshResult:
        """Run local 3D reconstruction on a preprocessed square image."""

    def info(self) -> dict[str, Any]:
        avail, reason = self.is_available()
        return {
            "id": self.id,
            "name": self.name,
            "tagline": self.tagline,
            "description": self.description,
            "requires_model": self.requires_model,
            "supports_360_hallucination": self.supports_360_hallucination,
            "vram_hint": self.vram_hint,
            "speed_hint": self.speed_hint,
            "available": avail,
            "status_message": reason,
        }


def check_cancelled(cancel_event: threading.Event) -> None:
    if cancel_event.is_set():
        raise GenerationCancelled("Generation cancelled by user.")
