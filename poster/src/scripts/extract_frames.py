#!/usr/bin/env python3
"""Extract a crisp keyframe PNG from a RoboTwin rollout video (.mp4) or HDF5 demo.

Usage:
    python3 poster/scripts/extract_frames.py --input rollout.mp4 --output poster/assets/click_bell.png --frac 0.35
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a keyframe image into poster/assets/")
    parser.add_argument("--input", type=Path, required=True, help="Path to .mp4 video or .hdf5 episode")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    parser.add_argument("--frac", type=float, default=0.4, help="Fraction through episode/video (0..1)")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    suffix = args.input.suffix.lower()

    if suffix == ".mp4":
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(args.input),
            ],
            text=True,
        ).strip()
        ts = float(probe) * max(0.0, min(1.0, args.frac))
        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(args.input),
                "-frames:v",
                "1",
                str(args.output),
            ]
        )
        print(f"[OK] Extracted video frame at {ts:.2f}s -> {args.output}")
    elif suffix in (".hdf5", ".h5"):
        import h5py  # type: ignore
        import io
        from PIL import Image

        with h5py.File(args.input, "r") as f:
            # Handle RoboTwin compressed RGB structure
            imgs = f["observation/head_camera/rgb"]
            idx = min(len(imgs) - 1, max(0, int(len(imgs) * args.frac)))
            raw = imgs[idx]
            if raw.ndim == 1:
                im = Image.open(io.BytesIO(bytes(raw)))
            else:
                im = Image.fromarray(raw)
            im.save(args.output)
        print(f"[OK] Extracted HDF5 head_camera frame {idx} -> {args.output}")
    else:
        sys.exit(f"Unsupported input format: {suffix}")


if __name__ == "__main__":
    main()
