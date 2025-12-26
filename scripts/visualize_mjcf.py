from __future__ import annotations

import argparse
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Visualize an MJCF XML using mujoco viewer.")
    ap.add_argument("xml", help="Path to MJCF XML (e.g. generated/scene_chain.xml).")
    ap.add_argument("--realtime", action="store_true", help="Sleep to approximate real-time.")
    args = ap.parse_args()

    xml_path = Path(args.xml)
    if not xml_path.exists():
        raise SystemExit(f"XML not found: {xml_path}")

    import mujoco  # type: ignore
    import mujoco.viewer  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            if args.realtime:
                time_until_next = model.opt.timestep - (time.time() - step_start)
                if time_until_next > 0:
                    time.sleep(time_until_next)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

