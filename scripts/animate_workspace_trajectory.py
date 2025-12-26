from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from zbot_arm_design.eval.workspace import estimate_workspace_volume_mujoco, sample_end_effector_points_and_qpos_mujoco
from zbot_arm_design.mjcf.scene_chain import assemble_chain_from_scene, write_xml


def _parse_rotations(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [int(p) for p in parts]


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


def _add_waypoint_markers(worldbody: ET.Element, points: list[tuple[float, float, float]], radius: float) -> None:
    body = ET.SubElement(worldbody, "body", {"name": "workspace_waypoints"})
    size = f"{radius}"
    for idx, (x, y, z) in enumerate(points):
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"wpt_{idx}",
                "type": "sphere",
                "size": size,
                "pos": f"{x} {y} {z}",
                "rgba": "1 0.2 0.2 0.9",
                "contype": "0",
                "conaffinity": "0",
            },
        )


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sample workspace, visualize pointcloud, and animate between 10 random waypoints.")
    ap.add_argument("--scene", default="models/zbot/scene.xml")
    ap.add_argument("--rotations", required=True, help="Comma-separated 5 rotations in {0,90,180,270}.")
    ap.add_argument("--samples", type=int, default=12000, help="Number of valid samples to collect.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--range-rad", type=float, default=math.pi)
    ap.add_argument("--max-attempts-factor", type=int, default=300)
    ap.add_argument("--max-points-viz", type=int, default=1500)
    ap.add_argument("--point-radius", type=float, default=0.006)
    ap.add_argument("--waypoints", type=int, default=10)
    ap.add_argument("--segment-seconds", type=float, default=1.5)
    ap.add_argument("--out-mjcf", default="generated/workspace_traj_pointcloud.xml")
    ap.add_argument("--out-points", default="generated/workspace_points.csv")
    ap.add_argument("--out-waypoints", default="generated/workspace_waypoints.csv")
    ap.add_argument("--no-viewer", action="store_true", help="Only generate files, do not open viewer.")
    args = ap.parse_args()

    rotations = _parse_rotations(args.rotations)
    base_tree = assemble_chain_from_scene(scene_xml_path=Path(args.scene), connection_rotations_deg=rotations)

    n = len(rotations) + 1
    ee_site = f"ee_site_{n - 1}"
    joint_names = [f"j_ma_mb_{i}" for i in range(n)]

    ws = estimate_workspace_volume_mujoco(
        xml_tree=base_tree,
        end_effector_site_name=ee_site,
        joint_names=joint_names,
        sample_count=args.samples,
        seed=args.seed,
        qpos_range_rad=args.range_rad,
        use_joint_ranges=True,
        reject_collisions=True,
        max_attempts_factor=args.max_attempts_factor,
        voxel_size=args.voxel,
    )

    sampled = sample_end_effector_points_and_qpos_mujoco(
        xml_tree=base_tree,
        end_effector_site_name=ee_site,
        joint_names=joint_names,
        sample_count=args.samples,
        seed=args.seed,
        qpos_range_rad=args.range_rad,
        use_joint_ranges=True,
        reject_collisions=True,
        max_attempts_factor=args.max_attempts_factor,
    )

    out_points = Path(args.out_points)
    out_points.parent.mkdir(parents=True, exist_ok=True)
    with out_points.open("w", encoding="utf-8") as f:
        f.write("x,y,z\n")
        for x, y, z in sampled.points:
            f.write(f"{x},{y},{z}\n")

    rng = random.Random(args.seed)
    waypoint_count = min(max(args.waypoints, 2), len(sampled.points))
    waypoint_indices = rng.sample(range(len(sampled.points)), k=waypoint_count)
    waypoints_xyz = [sampled.points[i] for i in waypoint_indices]
    waypoints_qpos = [sampled.qpos[i] for i in waypoint_indices]

    out_waypoints = Path(args.out_waypoints)
    out_waypoints.parent.mkdir(parents=True, exist_ok=True)
    with out_waypoints.open("w", encoding="utf-8") as f:
        f.write("idx,x,y,z," + ",".join([f"q{j}" for j in range(n)]) + "\n")
        for k, (idx, (x, y, z), q) in enumerate(zip(waypoint_indices, waypoints_xyz, waypoints_qpos, strict=True)):
            f.write(f"{k},{x},{y},{z}," + ",".join(str(v) for v in q) + "\n")

    tree = assemble_chain_from_scene(scene_xml_path=Path(args.scene), connection_rotations_deg=rotations)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    _add_pointcloud(worldbody, sampled.points[: max(0, int(args.max_points_viz))], radius=float(args.point_radius))
    _add_waypoint_markers(worldbody, waypoints_xyz, radius=float(args.point_radius) * 1.6)

    out_mjcf = Path(args.out_mjcf)
    out_mjcf.parent.mkdir(parents=True, exist_ok=True)
    write_xml(tree, out_mjcf)

    print(f"rotations={rotations}")
    print(f"volume={ws.volume} (voxel={ws.voxel_size}, occupied_voxels={ws.occupied_voxels})")
    print(f"samples={ws.sample_count}, valid={ws.valid_samples}, attempted={ws.attempted_samples}, rejected_collisions={ws.rejected_collisions}")
    print(f"points_csv={out_points}")
    print(f"waypoints_csv={out_waypoints}")
    print(f"mjcf_out={out_mjcf}")

    if args.no_viewer:
        return 0

    import mujoco  # type: ignore
    import mujoco.viewer  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(out_mjcf))
    data = mujoco.MjData(model)

    qpos_adrs: list[int] = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qpos_adrs.append(int(model.jnt_qposadr[jid]))

    steps_per_segment = max(10, int(args.segment_seconds / model.opt.timestep))

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for seg in range(len(waypoints_qpos)):
                q0 = waypoints_qpos[seg]
                q1 = waypoints_qpos[(seg + 1) % len(waypoints_qpos)]
                for step in range(steps_per_segment):
                    t = _smoothstep(step / float(steps_per_segment - 1))
                    for j, adr in enumerate(qpos_adrs):
                        data.qpos[adr] = (1.0 - t) * q0[j] + t * q1[j]
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                    time.sleep(model.opt.timestep)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

