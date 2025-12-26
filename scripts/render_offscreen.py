from __future__ import annotations

import argparse
import os
from pathlib import Path
import time


def _write_ppm(path: Path, rgb: "object") -> None:
    import numpy as np

    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"Expected RGB image with 3 channels, got shape {arr.shape}")
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + arr.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless/offscreen render of an MJCF to PPM frames.")
    ap.add_argument("xml", help="Path to MJCF XML.")
    ap.add_argument("--out-dir", default="generated/frames", help="Output directory for .ppm frames.")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--dt", type=float, default=None, help="Override timestep for stepping.")
    ap.add_argument("--camera", default=None, help="Optional camera name.")
    ap.add_argument("--egl", action="store_true", help="Set MUJOCO_GL=egl before importing mujoco.")
    args = ap.parse_args()

    if args.egl and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    import mujoco  # type: ignore

    xml_path = Path(args.xml)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dt = float(args.dt) if args.dt is not None else float(model.opt.timestep)
    for i in range(int(args.frames)):
        t0 = time.time()
        mujoco.mj_step(model, data)
        if args.camera:
            renderer.update_scene(data, camera=args.camera)
        else:
            renderer.update_scene(data)
        rgb = renderer.render()
        _write_ppm(out_dir / f"frame_{i:05d}.ppm", rgb)
        sleep = dt - (time.time() - t0)
        if sleep > 0:
            time.sleep(sleep * 0.2)

    print(f"Wrote frames to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

