from __future__ import annotations

import argparse
import os
from pathlib import Path

from zbot_arm_design.config import load_generate_config
from zbot_arm_design.eval.workspace import estimate_workspace_volume_mujoco
from zbot_arm_design.mjcf.assemble import assemble_chain_mjcf, write_xml
from zbot_arm_design.mjcf.scene_chain import assemble_chain_from_scene, write_xml as write_xml_scene


def _parse_rotations(text: str) -> list[int]:
    if not text.strip():
        return []
    values: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    return values


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = load_generate_config(Path(args.config)) if args.config else None

    base = args.base or (cfg.base if cfg else None)
    if base is None:
        raise SystemExit("--base is required unless --config is provided")

    n = int(args.n if args.n is not None else (cfg.n if cfg else 6))
    rotations = _parse_rotations(args.rotations) if args.rotations is not None else []
    if not rotations and cfg is not None:
        rotations = cfg.rotations

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_path = Path(base)
    try:
        meshdir = os.path.relpath(base_path.parent, out_path.parent)
    except ValueError:
        meshdir = str(base_path.parent.resolve())

    xml = assemble_chain_mjcf(
        base_xml_path=base_path,
        n=n,
        connection_rotations_deg=rotations,
        meshdir=meshdir,
    )
    write_xml(xml, out_path)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    import xml.etree.ElementTree as ET

    ET.parse(Path(args.xml))
    return 0


def cmd_generate_scene_chain(args: argparse.Namespace) -> int:
    rotations = _parse_rotations(args.rotations)
    xml = assemble_chain_from_scene(scene_xml_path=Path(args.scene), connection_rotations_deg=rotations)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_xml_scene(xml, out_path)
    return 0


def cmd_eval_workspace(args: argparse.Namespace) -> int:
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
        use_joint_ranges=not args.no_joint_ranges,
        reject_collisions=not args.allow_collisions,
        max_attempts_factor=args.max_attempts_factor,
        voxel_size=args.voxel,
    )

    out_path = Path(args.out) if args.out else None
    line = (
        "rotations,"
        + ",".join(str(r) for r in rotations)
        + f"\nvolume,{result.volume}\noccupied_voxels,{result.occupied_voxels}\n"
        + f"voxel_size,{result.voxel_size}\nsamples,{result.sample_count}\n"
        + f"valid_samples,{result.valid_samples}\nattempted_samples,{result.attempted_samples}\n"
        + f"rejected_collisions,{result.rejected_collisions}\n"
        + f"bbox_min,{result.bbox_min[0]},{result.bbox_min[1]},{result.bbox_min[2]}\n"
        + f"bbox_max,{result.bbox_max[0]},{result.bbox_max[1]},{result.bbox_max[2]}\n"
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(line, encoding="utf-8")
    else:
        print(line, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zbot_arm_design")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate N=6 chain MJCF from ZBot.xml template.")
    p_gen.add_argument("--config", help="JSON config file (see configs/example_arm6.json).")
    p_gen.add_argument("--base", help="Path to base MJCF (e.g. models/zbot/ZBot.xml).")
    p_gen.add_argument("--n", type=int, help="Module count (v0.1 default: 6).")
    p_gen.add_argument(
        "--rotations",
        default=None,
        help="Comma-separated connection rotations (deg), length must be n-1; each in {0,90,180,270}.",
    )
    p_gen.add_argument("--out", required=True, help="Output MJCF path.")
    p_gen.set_defaults(func=cmd_generate)

    p_check = sub.add_parser("check", help="Parse an MJCF XML for basic well-formedness.")
    p_check.add_argument("--xml", required=True, help="Path to MJCF XML.")
    p_check.set_defaults(func=cmd_check)

    p_scene = sub.add_parser("generate-scene-chain", help="Generate chained MJCF from models/zbot/scene.xml template.")
    p_scene.add_argument("--scene", default="models/zbot/scene.xml", help="Path to scene.xml with <replicate>.")
    p_scene.add_argument(
        "--rotations",
        required=True,
        help="Comma-separated connection rotations (deg), length must be 5; each in {0,90,180,270}.",
    )
    p_scene.add_argument("--out", required=True, help="Output MJCF path.")
    p_scene.set_defaults(func=cmd_generate_scene_chain)

    p_eval = sub.add_parser("eval-workspace", help="Estimate workspace volume by random joint sampling in MuJoCo.")
    p_eval.add_argument("--scene", default="models/zbot/scene.xml", help="Path to scene.xml with <replicate>.")
    p_eval.add_argument(
        "--rotations",
        required=True,
        help="Comma-separated connection rotations (deg), length must be 5; each in {0,90,180,270}.",
    )
    p_eval.add_argument("--samples", type=int, default=2000, help="Random samples of joint angles.")
    p_eval.add_argument("--seed", type=int, default=0, help="RNG seed.")
    p_eval.add_argument("--range-rad", type=float, default=3.141592653589793, help="Uniform sampling range [-r, r] (rad).")
    p_eval.add_argument("--voxel", type=float, default=0.02, help="Voxel size (m) for volume estimate.")
    p_eval.add_argument("--no-joint-ranges", action="store_true", help="Ignore MJCF joint ranges and sample using --range-rad.")
    p_eval.add_argument("--allow-collisions", action="store_true", help="Do not reject samples with self-collision contacts.")
    p_eval.add_argument("--max-attempts-factor", type=int, default=50, help="Max attempts = samples * factor (for rejection sampling).")
    p_eval.add_argument("--out", help="Optional output .csv-like text file path.")
    p_eval.set_defaults(func=cmd_eval_workspace)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
