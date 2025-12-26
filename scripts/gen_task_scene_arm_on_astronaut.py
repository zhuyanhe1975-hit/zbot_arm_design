from __future__ import annotations

import argparse
from pathlib import Path

from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


def _parse_rotations(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [int(p) for p in parts]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generate a task scene: astronaut + chained arm mounted at a body site.")
    ap.add_argument("--scene", default="models/zbot/scene.xml", help="ZBOT replicate scene template.")
    ap.add_argument("--human-config", default="models/human/astronaut_default.json", help="Astronaut param config JSON.")
    ap.add_argument("--human-body", default="models/human/astronaut_body.xml", help="Astronaut <body> include fragment.")
    ap.add_argument("--rotations", required=True, help="Comma-separated 5 rotations for N=6 chain.")
    ap.add_argument("--out", default="generated/task_scene.xml")
    ap.add_argument(
        "--arm-base-euler",
        default="-90 0 0",
        help="Base orientation for arm root body (deg). Default maps arm +Z to human +Y (front).",
    )
    ap.add_argument("--mount", default="right_shoulder", help="Mount key suffix: back/waist/right_shoulder.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    generate_astronaut_arm_task_scene(
        zbot_scene_path=Path(args.scene),
        human_config_path=Path(args.human_config),
        human_body_path=Path(args.human_body),
        rotations=_parse_rotations(args.rotations),
        out_path=Path(args.out),
        mount=args.mount,
        arm_base_euler=args.arm_base_euler,
    )
    print(f"Wrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
