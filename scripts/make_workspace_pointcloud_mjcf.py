from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from zbot_arm_design.eval.workspace import estimate_workspace_volume_mujoco, sample_end_effector_points_mujoco
from zbot_arm_design.mjcf.scene_chain import assemble_chain_from_scene, write_xml


def _parse_rotations(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [int(p) for p in parts]


def _add_pointcloud(tree: ET.ElementTree, points: list[tuple[float, float, float]], radius: float) -> None:
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    cloud_body = ET.SubElement(worldbody, "body", {"name": "workspace_pointcloud"})
    rgba = "0.2 0.6 1.0 0.35"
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
    ap = argparse.ArgumentParser(description="Generate chained MJCF + sampled workspace pointcloud for visualization.")
    ap.add_argument("--scene", default="models/zbot/scene.xml")
    ap.add_argument("--rotations", required=True, help="Comma-separated 5 rotations in {0,90,180,270}.")
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--range-rad", type=float, default=3.141592653589793)
    ap.add_argument("--max-attempts-factor", type=int, default=200)
    ap.add_argument("--points-out", default="generated/workspace_points.csv")
    ap.add_argument("--mjcf-out", default="generated/workspace_pointcloud.xml")
    ap.add_argument("--max-points-viz", type=int, default=1200, help="Cap points added to MJCF for speed.")
    ap.add_argument("--point-radius", type=float, default=0.006)
    args = ap.parse_args()

    rotations = _parse_rotations(args.rotations)
    tree = assemble_chain_from_scene(scene_xml_path=Path(args.scene), connection_rotations_deg=rotations)

    n = len(rotations) + 1
    ee_site = f"ee_site_{n - 1}"
    joint_names = [f"j_ma_mb_{i}" for i in range(n)]

    result = estimate_workspace_volume_mujoco(
        xml_tree=tree,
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

    sampled = sample_end_effector_points_mujoco(
        xml_tree=tree,
        end_effector_site_name=ee_site,
        joint_names=joint_names,
        sample_count=args.samples,
        seed=args.seed,
        qpos_range_rad=args.range_rad,
        use_joint_ranges=True,
        reject_collisions=True,
        max_attempts_factor=args.max_attempts_factor,
    )

    points_out = Path(args.points_out)
    points_out.parent.mkdir(parents=True, exist_ok=True)
    with points_out.open("w", encoding="utf-8") as f:
        f.write("x,y,z\n")
        for x, y, z in sampled.points:
            f.write(f"{x},{y},{z}\n")

    viz_points = sampled.points[: max(0, int(args.max_points_viz))]
    _add_pointcloud(tree, viz_points, radius=float(args.point_radius))

    mjcf_out = Path(args.mjcf_out)
    mjcf_out.parent.mkdir(parents=True, exist_ok=True)
    write_xml(tree, mjcf_out)

    print(f"rotations={rotations}")
    print(f"volume={result.volume}")
    print(f"occupied_voxels={result.occupied_voxels}")
    print(f"voxel_size={result.voxel_size}")
    print(f"samples={result.sample_count}")
    print(f"valid_samples={result.valid_samples}")
    print(f"attempted_samples={result.attempted_samples}")
    print(f"rejected_collisions={result.rejected_collisions}")
    print(f"bbox_min={result.bbox_min}")
    print(f"bbox_max={result.bbox_max}")
    print(f"points_csv={points_out}")
    print(f"pointcloud_mjcf={mjcf_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

