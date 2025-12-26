from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


def _parse_rotations(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [int(p) for p in parts]


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate reachability for backpack-pick and/or handoff zones (collision-aware).")
    ap.add_argument("--rotations", required=True, help="Comma-separated 5 rotations in {0,90,180,270}.")
    ap.add_argument("--scene-out", default="generated/task_scene.xml", help="Generated combined MJCF output.")
    ap.add_argument("--samples", type=int, default=15000, help="Number of valid samples to collect.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--range-rad", type=float, default=math.pi)
    ap.add_argument("--max-attempts-factor", type=int, default=400)
    ap.add_argument("--pick-site", default="backpack_tool_pick", help="Target site name for pickup (optional).")
    ap.add_argument("--handoff-site", default="handoff_zone", help="Target site name for handoff.")
    ap.add_argument("--pick-radius", type=float, default=0.10, help="Success radius around --pick-site (m).")
    ap.add_argument("--handoff-radius", type=float, default=0.12, help="Success radius around --handoff-site (m).")
    ap.add_argument("--handoff-only", action="store_true", help="Only evaluate reaching the handoff target (ignore pickup).")
    ap.add_argument("--mount", default="right_shoulder", help="Mount key suffix: back/waist/right_shoulder.")
    ap.add_argument("--arm-base-euler", default="-90 0 0", help="Arm base euler (deg).")
    args = ap.parse_args()

    rotations = _parse_rotations(args.rotations)
    scene_out = Path(args.scene_out)

    generate_astronaut_arm_task_scene(
        zbot_scene_path=Path("models/zbot/scene.xml"),
        human_config_path=Path("models/human/astronaut_default.json"),
        human_body_path=Path("models/human/astronaut_body.xml"),
        rotations=rotations,
        out_path=scene_out,
        mount=args.mount,
        arm_base_euler=args.arm_base_euler,
    )

    import mujoco  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(scene_out))
    data = mujoco.MjData(model)

    def site_id(name: str) -> int:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise SystemExit(f"Missing site: {name}")
        return int(sid)

    ee_id = site_id("ee_site_5")
    pick_id = site_id(args.pick_site) if not args.handoff_only else -1
    handoff_id = site_id(args.handoff_site)

    joint_names = [f"j_ma_mb_{i}" for i in range(6)]
    qpos_adrs: list[int] = []
    joint_ranges: list[tuple[float, float] | None] = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise SystemExit(f"Missing joint: {name}")
        adr = int(model.jnt_qposadr[jid])
        qpos_adrs.append(adr)
        lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
        if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
            joint_ranges.append((lo, hi))
        else:
            joint_ranges.append(None)

    mujoco.mj_forward(model, data)
    pick_pos0 = data.site_xpos[pick_id].copy() if pick_id >= 0 else None
    handoff_pos0 = data.site_xpos[handoff_id].copy()

    rng = np.random.default_rng(args.seed)
    valid = 0
    attempted = 0
    rejected = 0
    pick_hits = 0
    handoff_hits = 0
    both_hits = 0

    max_attempts = int(args.samples) * max(1, int(args.max_attempts_factor))
    while valid < int(args.samples) and attempted < max_attempts:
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

        valid += 1
        ee = data.site_xpos[ee_id]
        dp = float(np.linalg.norm(ee - pick_pos0)) if pick_pos0 is not None else float("inf")
        dh = float(np.linalg.norm(ee - handoff_pos0))
        ok_pick = (dp <= float(args.pick_radius)) if pick_pos0 is not None else False
        ok_handoff = dh <= float(args.handoff_radius)
        pick_hits += int(ok_pick)
        handoff_hits += int(ok_handoff)
        both_hits += int(ok_pick and ok_handoff)

    print(f"rotations={rotations}")
    print(f"samples_valid={valid} attempted={attempted} rejected_collisions={rejected}")
    if not args.handoff_only:
        print(f"pick_site={args.pick_site} pick_radius={args.pick_radius}")
    print(f"handoff_site={args.handoff_site} handoff_radius={args.handoff_radius}")
    if valid > 0:
        if not args.handoff_only:
            print(f"pick_reach_rate={pick_hits/valid:.4f}")
        print(f"handoff_reach_rate={handoff_hits/valid:.4f}")
        if not args.handoff_only:
            print(f"both_reach_rate={both_hits/valid:.4f}")
    print(f"scene={scene_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
