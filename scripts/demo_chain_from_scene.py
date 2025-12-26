from __future__ import annotations

import argparse
from pathlib import Path

from zbot_arm_design.mjcf.scene_chain import assemble_chain_from_scene, write_xml


def _parse_rotations(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [int(p) for p in parts]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="models/zbot/scene.xml")
    ap.add_argument("--rotations", required=True, help="Comma-separated 5 rotations in {0,90,180,270}.")
    ap.add_argument("--out", default="generated/scene_chain.xml")
    ap.add_argument("--load", action="store_true", help="Attempt to load with mujoco (if installed).")
    args = ap.parse_args()

    rotations = _parse_rotations(args.rotations)
    tree = assemble_chain_from_scene(scene_xml_path=Path(args.scene), connection_rotations_deg=rotations)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_xml(tree, out)
    print(f"Wrote: {out}")

    if args.load:
        try:
            import mujoco  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"mujoco python package not available: {exc}") from exc

        model = mujoco.MjModel.from_xml_path(str(out))
        print(f"Loaded mujoco model OK: nbody={model.nbody}, njnt={model.njnt}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

