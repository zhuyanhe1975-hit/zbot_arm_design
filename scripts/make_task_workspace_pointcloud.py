from __future__ import annotations

import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


def _add_pointcloud(worldbody: ET.Element, points: list[tuple[float, float, float]], radius: float) -> None:
    cloud_body = ET.SubElement(worldbody, "body", {"name": "workspace_pointcloud"})
    rgba = "0.2 0.6 1.0 0.25"
    size = f"{radius}"
    for idx, (x, y, z) in enumerate(points):
        ET.SubElement(
            cloud_body,
            "geom",
            {
                "name": f"wspt_{idx}",
                "type": "sphere",
                "size": size,
                "pos": f"{x} {y} {z}",
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
            },
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Sample workspace in astronaut-mounted task scene and emit MJCF with pointcloud.")
    ap.add_argument("--rotations", required=True, help="Comma-separated 5 rotations.")
    ap.add_argument("--mount", default="right_shoulder")
    ap.add_argument("--arm-base-euler", default="-90 0 0")
    ap.add_argument("--samples", type=int, default=8000, help="Valid points to collect.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--range-rad", type=float, default=math.pi)
    ap.add_argument("--max-attempts-factor", type=int, default=250)
    ap.add_argument("--max-points-viz", type=int, default=1500)
    ap.add_argument("--point-radius", type=float, default=0.008)
    ap.add_argument("--out-scene", default="generated/task_scene.xml")
    ap.add_argument("--out-mjcf", default="generated/task_scene_pointcloud.xml")
    args = ap.parse_args()

    rotations = [int(x.strip()) for x in args.rotations.split(",") if x.strip()]
    out_scene = Path(args.out_scene)

    generate_astronaut_arm_task_scene(
        zbot_scene_path=Path("models/zbot/scene.xml"),
        human_config_path=Path("models/human/astronaut_default.json"),
        human_body_path=Path("models/human/astronaut_body.xml"),
        rotations=rotations,
        out_path=out_scene,
        mount=args.mount,
        arm_base_euler=args.arm_base_euler,
    )

    import mujoco  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(out_scene))
    data = mujoco.MjData(model)

    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site_5")
    if ee_id < 0:
        raise SystemExit("Missing site ee_site_5")

    joint_names = [f"j_ma_mb_{i}" for i in range(6)]
    qpos_adrs: list[int] = []
    joint_ranges: list[tuple[float, float] | None] = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise SystemExit(f"Missing joint: {name}")
        qpos_adrs.append(int(model.jnt_qposadr[jid]))
        lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
        if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
            joint_ranges.append((lo, hi))
        else:
            joint_ranges.append(None)

    rng = np.random.default_rng(args.seed)
    points: list[tuple[float, float, float]] = []
    attempted = 0
    rejected = 0
    max_attempts = int(args.samples) * max(1, int(args.max_attempts_factor))
    while len(points) < int(args.samples) and attempted < max_attempts:
        attempted += 1
        for idx, adr in enumerate(qpos_adrs):
            r = joint_ranges[idx]
            if r is None:
                data.qpos[adr] = float(rng.uniform(-args.range_rad, args.range_rad))
            else:
                lo, hi = r
                data.qpos[adr] = float(rng.uniform(lo, hi))
        mujoco.mj_forward(model, data)
        if int(data.ncon) > 0:
            rejected += 1
            continue
        x, y, z = data.site_xpos[int(ee_id)]
        points.append((float(x), float(y), float(z)))

    tree = ET.parse(out_scene)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")
    _add_pointcloud(worldbody, points[: int(args.max_points_viz)], radius=float(args.point_radius))

    out_mjcf = Path(args.out_mjcf)
    out_mjcf.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    out_mjcf.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")
    print(f"rotations={rotations}")
    print(f"valid_samples={len(points)} attempted={attempted} rejected_collisions={rejected}")
    print(f"scene={out_scene}")
    print(f"pointcloud_mjcf={out_mjcf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

