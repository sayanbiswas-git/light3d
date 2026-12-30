"""Ephemeral subprocess worker for TripoSR triplane encoding.

Running the ONNX encoder in a short-lived child process guarantees the OS
(Windows 11 / Linux) reclaims 100% of ONNX Runtime, DirectML, and allocator
memory the moment the tiny ~1.9 MB triplane tensor is saved to disk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preset", default="low_mem")
    parser.add_argument("--provider", default="")
    args = parser.parse_args()

    # Ensure project root is importable when invoked as script or module
    root = str(Path(__file__).resolve().parent.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    from backend.hardware import PRESETS, run_with_provider_fallback

    preset = PRESETS.get(args.preset, PRESETS["low_mem"])
    provider = args.provider or None
    arr = np.load(args.input).astype(np.float32)

    def _run(sess, active_prov):
        print(f"PROVIDER:{active_prov}", flush=True)
        in_name = sess.get_inputs()[0].name
        out = sess.run(None, {in_name: arr})[0].astype(np.float32)
        if not np.all(np.isfinite(out)) or float(np.std(out)) < 1e-5:
            raise RuntimeError(f"DirectML returned invalid/NaN triplane on {active_prov}")
        return out

    triplane, used_prov = run_with_provider_fallback(
        Path(args.model),
        preset,
        provider,
        _run,
        on_fallback=lambda _err: print("FALLBACK:CPUExecutionProvider", flush=True),
    )
    np.save(args.output, triplane)
    print(f"DONE:{used_prov}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
