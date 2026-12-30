"""Convert TripoSR FP32 ONNX graphs to FP16 to cut disk & VRAM usage nearly in half.

Keeps graph inputs/outputs in FP32 so runtime code stays identical.
Requires: pip install onnx onnxconverter-common
"""

from __future__ import annotations

import argparse
from pathlib import Path


def convert_pair(model_dir: Path) -> None:
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError as exc:
        raise SystemExit(
            "Missing converter packages. Install with:\n"
            "  pip install onnx onnxconverter-common"
        ) from exc

    triplane_in = model_dir / "triplane.onnx"
    if not triplane_in.exists():
        raise SystemExit(f"Could not find {triplane_in}")

    triplane_out = model_dir / "triplane_fp16.onnx"
    print(f"[optimize] Loading {triplane_in} …")
    model = onnx.load(str(triplane_in), load_external_data=True)
    print("[optimize] Converting weights to FP16 (keeping FP32 I/O) …")
    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=True,
    )
    print(f"[optimize] Saving {triplane_out} with external data sidecar …")
    onnx.save_model(
        model_fp16,
        str(triplane_out),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="triplane_fp16.onnx_data",
        size_threshold=1024,
        convert_attribute=False,
    )
    print("[optimize] Done! Light3D will automatically prefer triplane_fp16.onnx on 4GB Safe / Balanced profiles.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize TripoSR-ONNX graphs to FP16 for 4GB VRAM GPUs.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/triposr_onnx"))
    args = parser.parse_args()
    convert_pair(args.model_dir.resolve())


if __name__ == "__main__":
    main()
