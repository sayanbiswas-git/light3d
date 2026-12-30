"""Pluggable local 3D reconstruction engines."""

from backend.engines.base import GenerationCancelled, GenerationOptions, RawMeshResult, ReconstructionEngine
from backend.engines.depth_engine import DepthAnythingEngine
from backend.engines.lux3d_engine import Lux3DGGUFEngine
from backend.engines.sculpt_engine import InstantSculptEngine
from backend.engines.triposr_engine import TripoSROnnxEngine

__all__ = [
    "GenerationCancelled",
    "GenerationOptions",
    "RawMeshResult",
    "ReconstructionEngine",
    "InstantSculptEngine",
    "DepthAnythingEngine",
    "TripoSROnnxEngine",
    "Lux3DGGUFEngine",
]
