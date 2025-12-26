from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


@dataclass(frozen=True)
class Candidate:
    mount_pos: tuple[float, float, float]
    arm_base_euler: str
    ncon: int
    penetration_sum: float
    handoff_reach_rate: float


def _parse_xyz(text: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError("Expected x,y,z")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _grid(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values]


def _collision_metrics(model: "object", data: "object") -> tuple[int, float]:
    import mujoco  # type: ignore

    mujoco.mj_forward(model, data)
    ncon = int(data.ncon)
    pen = 0.0
    for i in range(ncon):
        dist = float(data.contact[i].dist)
        if dist < 0:
            pen += -dist
    return ncon, pen


def _handoff_reach_rate(
    *,
    model: "object",
    data: "object",
    joint_names: list[str],
    ee_site: str,
    target_site: str,
    samples: int,
    seed: int,
    range_rad: float,
    radius: float,
    max_attempts_factor: int,
) -> float:
    import mujoco  # type: ignore

    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
    tgt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, target_site)
    if ee_id < 0 or tgt_id < 0:
        return 0.0

    qpos_adrs: list[int] = []
    joint_ranges: list[tuple[float, float] | None] = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            return 0.0
        qpos_adrs.append(int(model.jnt_qposadr[jid]))
        lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
        if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
            joint_ranges.append((lo, hi))
        else:
            joint_ranges.append(None)

    mujoco.mj_forward(model, data)
    target = np.asarray(data.site_xpos[int(tgt_id)]).copy()

    rng = np.random.default_rng(seed)
    hits = 0
    valid = 0
    attempts = 0
    max_attempts = max(1, int(samples)) * max(1, int(max_attempts_factor))
    while valid < int(samples) and attempts < max_attempts:
        attempts += 1
        for idx, adr in enumerate(qpos_adrs):
            r = joint_ranges[idx]
            if r is None:
                data.qpos[adr] = float(rng.uniform(-range_rad, range_rad))
            else:
                lo, hi = r
                data.qpos[adr] = float(rng.uniform(lo, hi))
        mujoco.mj_forward(model, data)
        if int(data.ncon) > 0:
            continue
        valid += 1
        ee = np.asarray(data.site_xpos[int(ee_id)])
        if float(np.linalg.norm(ee - target)) <= float(radius):
            hits += 1

    return hits / float(valid) if valid > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-search a reasonable arm mount pose (collision-free + handoff reachability).")
    ap.add_argument("--rotations", required=True, help="Comma-separated 5 rotations.")
    ap.add_argument("--mount-center", default="-0.2,0,1.0", help="Center x,y,z for search (m).")
    ap.add_argument("--dx", default="0.00,0.05,0.10,0.15", help="Comma list of +X offsets to try (m).")
    ap.add_argument("--dy", default="-0.10,-0.05,0.00,0.05", help="Comma list of +Y offsets to try (m).")
    ap.add_argument("--dz", default="0.00,0.05,0.10", help="Comma list of +Z offsets to try (m).")
    ap.add_argument("--yaw", default="-30,0,30,60,90", help="Yaw degrees (around Z) added to base euler.")
    ap.add_argument("--base-euler", default="-90 0 0", help="Base euler (deg) before yaw adjustment.")
    ap.add_argument("--handoff-site", default="handoff_zone")
    ap.add_argument("--handoff-radius", type=float, default=0.15)
    ap.add_argument("--reach-samples", type=int, default=800, help="Valid samples per candidate (quick).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--range-rad", type=float, default=math.pi)
    ap.add_argument("--max-attempts-factor", type=int, default=200)
    ap.add_argument("--out-scene", default="generated/auto_mount_scene.xml")
    ap.add_argument("--render", action="store_true", help="Render a snapshot to generated/auto_mount.png (PPM).")
    ap.add_argument("--egl", action="store_true", help="Set MUJOCO_GL=egl for headless render.")
    args = ap.parse_args()

    if args.egl and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    rotations = [int(x.strip()) for x in args.rotations.split(",") if x.strip()]
    center = _parse_xyz(args.mount_center)

    dx = _grid(float(x) for x in args.dx.split(",") if x.strip())
    dy = _grid(float(x) for x in args.dy.split(",") if x.strip())
    dz = _grid(float(x) for x in args.dz.split(",") if x.strip())
    yaw_list = [int(float(x)) for x in args.yaw.split(",") if x.strip()]

    import mujoco  # type: ignore

    joint_names = [f"j_ma_mb_{i}" for i in range(6)]
    ee_site = "ee_site_5"

    best: Candidate | None = None

    for offx in dx:
        for offy in dy:
            for offz in dz:
                pos = (center[0] + offx, center[1] + offy, center[2] + offz)
                for yaw in yaw_list:
                    # euler string: roll pitch yawZ
                    base = args.base_euler.split()
                    if len(base) != 3:
                        raise SystemExit("--base-euler must be 'r p y'")
                    euler = f"{base[0]} {base[1]} {float(base[2]) + float(yaw)}"

                    out_scene = Path(args.out_scene)
                    generate_astronaut_arm_task_scene(
                        zbot_scene_path=Path("models/zbot/scene.xml"),
                        human_config_path=Path("models/human/astronaut_default.json"),
                        human_body_path=Path("models/human/astronaut_body.xml"),
                        rotations=rotations,
                        out_path=out_scene,
                        mount="waist",
                        mount_pos_override=pos,
                        arm_base_euler=euler,
                    )

                    model = mujoco.MjModel.from_xml_path(str(out_scene))
                    data = mujoco.MjData(model)
                    ncon, pen = _collision_metrics(model, data)

                    if ncon > 0:
                        cand = Candidate(pos, euler, ncon, pen, 0.0)
                    else:
                        reach = _handoff_reach_rate(
                            model=model,
                            data=data,
                            joint_names=joint_names,
                            ee_site=ee_site,
                            target_site=args.handoff_site,
                            samples=args.reach_samples,
                            seed=args.seed,
                            range_rad=args.range_rad,
                            radius=args.handoff_radius,
                            max_attempts_factor=args.max_attempts_factor,
                        )
                        cand = Candidate(pos, euler, 0, 0.0, float(reach))

                    if best is None:
                        best = cand
                        continue

                    # Prefer collision-free; then maximize reach rate; then smaller position norm.
                    if best.ncon > 0 and cand.ncon == 0:
                        best = cand
                    elif best.ncon == 0 and cand.ncon == 0:
                        if cand.handoff_reach_rate > best.handoff_reach_rate + 1e-12:
                            best = cand
                    elif best.ncon > 0 and cand.ncon > 0:
                        if cand.penetration_sum < best.penetration_sum - 1e-12:
                            best = cand

    if best is None:
        raise SystemExit("No candidates evaluated")

    print("best_mount_pos,", best.mount_pos)
    print("best_arm_base_euler,", best.arm_base_euler)
    print("best_ncon,", best.ncon)
    print("best_penetration_sum,", best.penetration_sum)
    print("best_handoff_reach_rate,", best.handoff_reach_rate)
    print("scene_xml,", args.out_scene)

    if args.render:
        # Render a single frame to PPM for quick inspection.
        out_dir = Path("generated/auto_mount_frames")
        out_dir.mkdir(parents=True, exist_ok=True)
        model = mujoco.MjModel.from_xml_path(str(Path(args.out_scene)))
        data = mujoco.MjData(model)
        # Default offscreen framebuffer is often 640x480 unless overridden in <visual><global offwidth/offheight>.
        renderer = mujoco.Renderer(model, height=480, width=640)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data)
        rgb = renderer.render()
        ppm = out_dir / "frame_00000.ppm"
        # Minimal PPM writer to avoid extra deps.
        import numpy as np

        arr = np.asarray(rgb, dtype=np.uint8)
        h, w, c = arr.shape
        if c != 3:
            raise SystemExit(f"Unexpected render shape: {arr.shape}")
        header = f"P6\n{w} {h}\n255\n".encode("ascii")
        ppm.write_bytes(header + arr.tobytes())
        print("snapshot_ppm,", str(ppm))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
