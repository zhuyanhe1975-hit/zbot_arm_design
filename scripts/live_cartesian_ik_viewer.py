from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any
import sys

import numpy as np

from zbot_arm_design.mjcf.markers import inject_mocap_frame, inject_mocap_sphere_pool
from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


@dataclass(frozen=True)
class TargetSpec:
    name: str
    pos: tuple[float, float, float]
    R: np.ndarray
    mask6: np.ndarray
    orientation_scale_m_per_rad: float
    radius_m: float


@dataclass(frozen=True)
class LiveConfig:
    rotations: list[int]
    zbot_scene_path: Path
    q_lower: np.ndarray
    q_upper: np.ndarray
    unbounded_joints: bool
    planner_mode: str
    ompl_solve_seconds: float
    ompl_simplify: bool
    ompl_validity_resolution: float
    ompl_window_deg: float
    mount_name: str
    mount_pos: tuple[float, float, float]
    mount_euler_deg: tuple[float, float, float]
    q_start_deg: list[float]
    target_pos: tuple[float, float, float]
    target_R: np.ndarray
    mask6: np.ndarray
    orientation_scale_m_per_rad: float
    target_radius_m: float
    targets: tuple[TargetSpec, ...]
    sequence_enabled: bool
    sequence_loop: bool
    sequence_start_index: int
    sequence_dwell_seconds: float
    d_safe_m: float
    num_waypoints: int
    segment_seconds: float
    ik_max_iters: int
    ik_damping: float
    ik_step_scale: float
    ik_tol_m: float
    collision_clearance_m: float
    collision_gain: float
    collision_eps_rad: float
    collision_distmax_m: float
    posture_gain: float
    posture_curvature_weight: float
    posture_magnitude_weight: float
    waypoint_marker_count: int
    waypoint_marker_radius_m: float
    waypoint_marker_rgba: str
    segment_check_steps: int
    segment_check_rad_per_step: float
    collision_highlight_rgba: tuple[float, float, float, float]
    desired_waypoint_rgba: str
    desired_waypoint_radius_m: float
    contact_marker_count: int
    contact_marker_radius_m: float
    contact_marker_rgba: str
    target_marker_prefix: str
    target_marker_rgba: str
    target_marker_radius_m: float


def _t3(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _euler_deg_to_xz_axes(euler_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    rx, ry, rz = (math.radians(euler_deg[0]), math.radians(euler_deg[1]), math.radians(euler_deg[2]))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    r00 = cz * cy
    r10 = sz * cy
    r20 = -sy
    r02 = cz * sy * cx + sz * sx
    r12 = sz * sy * cx - cz * sx
    r22 = cy * cx
    return (r00, r10, r20), (r02, r12, r22)


def _rotation_from_xz(xaxis: tuple[float, float, float], zaxis: tuple[float, float, float]) -> np.ndarray:
    x = np.asarray(xaxis, dtype=float)
    z = np.asarray(zaxis, dtype=float)
    if float(np.linalg.norm(z)) < 1e-12:
        z = np.array([0.0, 0.0, 1.0], dtype=float)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    x = x - z * float(np.dot(x, z))
    if float(np.linalg.norm(x)) < 1e-12:
        ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(float(z[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=float)
        x = ref - z * float(np.dot(ref, z))
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(z, x)
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    return np.column_stack([x, y, z])


def _quat_from_rotmat(R: np.ndarray) -> np.ndarray:
    import mujoco  # type: ignore

    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    theta0 = math.acos(dot)
    sin0 = math.sin(theta0)
    a = math.sin((1.0 - t) * theta0) / sin0
    b = math.sin(t * theta0) / sin0
    q = a * q0 + b * q1
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _rotmat_from_quat(q: np.ndarray) -> np.ndarray:
    import mujoco  # type: ignore

    R = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def _xaxis_zaxis_from_R(R: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    R = np.asarray(R, dtype=float).reshape(3, 3)
    x = R[:, 0]
    z = R[:, 2]
    return (float(x[0]), float(x[1]), float(x[2])), (float(z[0]), float(z[1]), float(z[2]))


def _so3_log_world(des_R: np.ndarray, ee_R: np.ndarray) -> np.ndarray:
    # Error as log(des^T * ee) mapped to world by des_R (consistent with q <- q - dq).
    R_err = des_R.T @ ee_R
    q_err = _quat_from_rotmat(R_err)
    if q_err[0] < 0.0:
        q_err = -q_err
    w = float(np.clip(q_err[0], -1.0, 1.0))
    angle = 2.0 * math.acos(w)
    if angle < 1e-12:
        r_des = np.zeros(3, dtype=float)
    else:
        s = math.sin(angle / 2.0)
        if abs(s) < 1e-12:
            r_des = np.zeros(3, dtype=float)
        else:
            axis = np.asarray(q_err[1:4], dtype=float) / s
            r_des = axis * angle
    return des_R @ r_des


def _wrap_to_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def load_live_config(path: Path) -> LiveConfig:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    arm = data.get("arm", {})
    planner = data.get("planner", {})
    seq = data.get("sequence", {})
    unbounded_joints = bool(planner.get("unbounded_joints", True))
    jl = data.get("joint_limits_degree", None)
    if jl is None:
        if not unbounded_joints:
            raise ValueError("Missing joint_limits_degree (required when planner.unbounded_joints=false)")
        q_lower = np.zeros((0,), dtype=float)
        q_upper = np.zeros((0,), dtype=float)
    else:
        q_lower = np.array([math.radians(float(x)) for x in jl["lower"]], dtype=float)
        q_upper = np.array([math.radians(float(x)) for x in jl["upper"]], dtype=float)
    mount = data["mount"]
    target = data["target"]
    cart = data.get("cartesian", {})
    ik = data.get("ik", {})
    anim = data.get("animation", {})
    # Avoidance knobs: prefer `collision` (new name), fall back to legacy `redundancy`.
    col_avoid = data.get("collision", data.get("redundancy", {}))
    posture = data.get("posture", {})
    viz = data.get("visualization", {})
    wpts = viz.get("waypoints", {})
    col = viz.get("collision", {})
    desired = viz.get("desired_waypoints", {})
    contacts = viz.get("contacts", {})
    targets_viz = viz.get("targets", {})

    xaxis_raw = target.get("xaxis", None)
    zaxis_raw = target.get("zaxis", None)
    if xaxis_raw is not None and zaxis_raw is not None:
        xaxis = _t3(xaxis_raw)
        zaxis = _t3(zaxis_raw)
    else:
        euler_deg = _t3(target.get("euler_deg", [0, 0, 0]))
        xaxis, zaxis = _euler_deg_to_xz_axes(euler_deg)
    target_R = _rotation_from_xz(xaxis, zaxis)

    mask6 = np.array(target.get("mask6", [1, 1, 1, 0, 0, 0]), dtype=float)
    if mask6.shape != (6,):
        raise ValueError("target.mask6 must be a list of 6 numbers")

    # Multi-target support (optional): config.targets is a list of target poses to visit in order.
    targets_in = data.get("targets", None)
    targets: list[TargetSpec] = []
    if isinstance(targets_in, list) and targets_in:
        for i, t in enumerate(targets_in):
            if not isinstance(t, dict):
                continue
            name = str(t.get("name", f"t{i:02d}"))
            pos = _t3(t.get("pos", target["pos"]))
            tx = t.get("xaxis", None)
            tz = t.get("zaxis", None)
            if tx is not None and tz is not None:
                xaxis = _t3(tx)
                zaxis = _t3(tz)
            else:
                euler_deg = _t3(t.get("euler_deg", target.get("euler_deg", [0, 0, 0])))
                xaxis, zaxis = _euler_deg_to_xz_axes(euler_deg)
            R = _rotation_from_xz(xaxis, zaxis)
            t_mask6 = np.array(t.get("mask6", mask6.tolist()), dtype=float)
            if t_mask6.shape != (6,):
                t_mask6 = mask6.copy()
            t_ori_scale = float(t.get("orientation_scale_m_per_rad", target.get("orientation_scale_m_per_rad", 0.2)))
            t_radius = float(t.get("radius_m", target.get("radius_m", 0.05)))
            targets.append(TargetSpec(name=name, pos=pos, R=R, mask6=t_mask6, orientation_scale_m_per_rad=t_ori_scale, radius_m=t_radius))

    return LiveConfig(
        rotations=[int(x) for x in data["rotations"]],
        zbot_scene_path=Path(str(arm.get("scene_xml", "models/zbot/scene.xml"))),
        q_lower=q_lower,
        q_upper=q_upper,
        unbounded_joints=unbounded_joints,
        planner_mode=str(planner.get("mode", "cartesian_ik")),
        ompl_solve_seconds=float(planner.get("solve_seconds", 15.0)),
        ompl_simplify=bool(planner.get("simplify", False)),
        ompl_validity_resolution=float(planner.get("validity_resolution", 0.01)),
        ompl_window_deg=float(planner.get("ompl_window_deg", 360.0)),
        mount_name=str(mount.get("name", "waist")),
        mount_pos=_t3(mount["pos"]),
        mount_euler_deg=_t3(mount["euler_deg"]),
        q_start_deg=[float(x) for x in data.get("initial", {}).get("qpos_degree", [0, 0, 0, 0, 0, 0])],
        target_pos=_t3(target["pos"]),
        target_R=target_R,
        mask6=mask6,
        orientation_scale_m_per_rad=float(target.get("orientation_scale_m_per_rad", 0.2)),
        target_radius_m=float(target.get("radius_m", 0.05)),
        targets=tuple(targets),
        sequence_enabled=bool(seq.get("enabled", False)),
        sequence_loop=bool(seq.get("loop", True)),
        sequence_start_index=int(seq.get("start_index", 0)),
        sequence_dwell_seconds=float(seq.get("dwell_seconds", 0.2)),
        d_safe_m=float(data.get("safety", {}).get("d_safe_m", 0.02)),
        num_waypoints=int(cart.get("num_waypoints", 50)),
        segment_seconds=float(anim.get("segment_seconds", 0.6)),
        ik_max_iters=int(ik.get("max_iters", 200)),
        ik_damping=float(ik.get("damping", 1e-3)),
        ik_step_scale=float(ik.get("step_scale", 0.6)),
        ik_tol_m=float(ik.get("tol_m", 1e-3)),
        collision_clearance_m=float(col_avoid.get("clearance_m", 0.0)),
        collision_gain=float(col_avoid.get("gain", 0.0)),
        collision_eps_rad=float(col_avoid.get("finite_diff_eps_rad", 0.01)),
        collision_distmax_m=float(col_avoid.get("distmax_m", 0.6)),
        posture_gain=float(posture.get("gain", 0.0)),
        posture_curvature_weight=float(posture.get("curvature_weight", 1.0)),
        posture_magnitude_weight=float(posture.get("magnitude_weight", 0.0)),
        waypoint_marker_count=int(wpts.get("count", 120)),
        waypoint_marker_radius_m=float(wpts.get("radius_m", 0.01)),
        waypoint_marker_rgba=str(wpts.get("rgba", "0.2 0.8 1 0.8")),
        segment_check_steps=int(planner.get("segment_check_steps", 40)),
        segment_check_rad_per_step=float(planner.get("segment_check_rad_per_step", 0.06)),
        collision_highlight_rgba=tuple(float(x) for x in col.get("highlight_rgba", [1.0, 0.2, 0.2, 1.0])),
        desired_waypoint_rgba=str(desired.get("rgba", "1 1 0 0.8")),
        desired_waypoint_radius_m=float(desired.get("radius_m", 0.008)),
        contact_marker_count=int(contacts.get("count", 32)),
        contact_marker_radius_m=float(contacts.get("radius_m", 0.01)),
        contact_marker_rgba=str(contacts.get("rgba", "1 0.2 0.2 1")),
        target_marker_prefix=str(targets_viz.get("prefix", "target_pt_")),
        target_marker_rgba=str(targets_viz.get("rgba", "1 0.8 0.1 0.9")),
        target_marker_radius_m=float(targets_viz.get("radius_m", 0.014)),
    )


def _collect_geoms(model: "object") -> tuple[list[int], list[int]]:
    """
    Return (arm_geom_ids, human_geom_ids) for clearance evaluation.

    Convention in this repo:
    - Arm geoms (ma/mb meshes) have contype=1.
    - Human collision geoms have contype=2 and names end with '_col'.
    """
    arm: list[int] = []
    human: list[int] = []
    for gid in range(int(model.ngeom)):
        contype = int(model.geom_contype[gid])
        name = model.geom(gid).name
        if contype == 1:
            arm.append(int(gid))
        elif contype == 2 and (name or "").endswith("_col"):
            human.append(int(gid))
    return arm, human


def _closest_arm_human_distance(
    *,
    model: "object",
    data: "object",
    arm_geoms: list[int],
    human_geoms: list[int],
    distmax: float,
) -> tuple[float, tuple[int, int] | None]:
    import mujoco  # type: ignore

    best = float("inf")
    pair: tuple[int, int] | None = None
    for ga in arm_geoms:
        for gh in human_geoms:
            d = float(mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(distmax), None))
            if d < best:
                best = d
                pair = (int(ga), int(gh))
    return best, pair


def _closest_arm_human_distance_value(
    *,
    model: "object",
    data: "object",
    arm_geoms: list[int],
    human_geoms: list[int],
    distmax: float,
) -> float:
    best, _ = _closest_arm_human_distance(model=model, data=data, arm_geoms=arm_geoms, human_geoms=human_geoms, distmax=distmax)
    return float(best)


def _posture_gradient(q: np.ndarray, *, curvature_weight: float, magnitude_weight: float) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    nj = int(q.shape[0])
    g = np.zeros(nj, dtype=float)
    if magnitude_weight != 0.0:
        g = g + float(magnitude_weight) * q
    w = float(curvature_weight)
    if w != 0.0 and nj >= 3:
        s = np.zeros(nj, dtype=float)
        for i in range(1, nj - 1):
            s[i] = q[i + 1] - 2.0 * q[i] + q[i - 1]
        for i in range(1, nj - 1):
            si = s[i]
            g[i - 1] += w * si
            g[i] += w * (-2.0 * si)
            g[i + 1] += w * si
    return g


def main() -> int:
    ap = argparse.ArgumentParser(description="Keep viewer open; edit/save JSON to replan and move to new target.")
    ap.add_argument("config", help="Path to cartesian IK config JSON (edit this file to move the robot).")
    ap.add_argument("--scene", default="generated/live_cartesian_ik_scene.xml")
    ap.add_argument("--poll-seconds", type=float, default=0.2)
    args = ap.parse_args()

    config_path = Path(args.config)
    scene_path = Path(args.scene)
    scene_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_live_config(config_path)

    # Build planning scene once. If you change rotations/mount/d_safe, restart this script.
    import subprocess
    import sys

    subprocess.check_call(
        [
            sys.executable,
            "scripts/gen_astronaut_mjcf.py",
            "--config",
            "models/human/astronaut_default.json",
            "--body-only",
            "--collision-inflation-m",
            str(cfg.d_safe_m),
            "--out",
            "generated/astronaut_body_planning.xml",
        ]
    )
    generate_astronaut_arm_task_scene(
        zbot_scene_path=cfg.zbot_scene_path,
        human_config_path=Path("models/human/astronaut_default.json"),
        human_body_path=Path("generated/astronaut_body_planning.xml"),
        rotations=cfg.rotations,
        out_path=scene_path,
        mount=cfg.mount_name,
        mount_pos_override=cfg.mount_pos,
        arm_base_euler=f"{cfg.mount_euler_deg[0]} {cfg.mount_euler_deg[1]} {cfg.mount_euler_deg[2]}",
    )
    inject_mocap_frame(scene_path, body_name="ee_mocap_frame", length=0.10, radius=0.006)
    inject_mocap_frame(scene_path, body_name="target_mocap_frame", length=0.12, radius=0.007)
    if cfg.targets and cfg.sequence_enabled:
        inject_mocap_sphere_pool(
            scene_path,
            prefix=str(cfg.target_marker_prefix),
            count=len(cfg.targets),
            radius=float(cfg.target_marker_radius_m),
            rgba=str(cfg.target_marker_rgba),
        )
    inject_mocap_sphere_pool(
        scene_path,
        prefix="waypoint_",
        count=int(cfg.waypoint_marker_count),
        radius=float(cfg.waypoint_marker_radius_m),
        rgba=str(cfg.waypoint_marker_rgba),
    )
    inject_mocap_sphere_pool(
        scene_path,
        prefix="waypoint_des_",
        count=int(cfg.waypoint_marker_count),
        radius=float(cfg.desired_waypoint_radius_m),
        rgba=str(cfg.desired_waypoint_rgba),
    )
    inject_mocap_sphere_pool(
        scene_path,
        prefix="contact_",
        count=int(cfg.contact_marker_count),
        radius=float(cfg.contact_marker_radius_m),
        rgba=str(cfg.contact_marker_rgba),
    )

    import mujoco  # type: ignore
    import mujoco.viewer  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    geom_rgba_base = np.array(model.geom_rgba, dtype=float).copy()
    highlighted: set[int] = set()
    geom_contype = np.asarray(model.geom_contype, dtype=int)

    ee_sites: list[tuple[int, int]] = []
    for sid in range(int(model.nsite)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid)
        if not name or not name.startswith("ee_site_"):
            continue
        suffix = name[len("ee_site_") :]
        if suffix.isdigit():
            ee_sites.append((int(suffix), int(sid)))
    ee_sites.sort(key=lambda x: x[0])
    ee_site_id = int(ee_sites[-1][1]) if ee_sites else -1
    if ee_site_id < 0:
        raise SystemExit("Missing ee_site_<i> in scene")

    joint_ids: list[tuple[int, int]] = []
    for jid in range(int(model.njnt)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not name or not name.startswith("j_ma_mb_"):
            continue
        suffix = name[len("j_ma_mb_") :]
        if suffix.isdigit():
            joint_ids.append((int(suffix), int(jid)))
    joint_ids.sort(key=lambda x: x[0])
    if not joint_ids:
        raise SystemExit("No joints found named j_ma_mb_<i>.")
    qpos_adrs = [int(model.jnt_qposadr[jid]) for _, jid in joint_ids]
    dof_adrs = [int(model.jnt_dofadr[jid]) for _, jid in joint_ids]
    nj = len(qpos_adrs)
    arm_geoms, human_geoms = _collect_geoms(model)

    ee_mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee_mocap_frame")
    ee_mocap_id = int(model.body_mocapid[ee_mocap_body_id]) if ee_mocap_body_id >= 0 else -1
    tgt_mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_mocap_frame")
    tgt_mocap_id = int(model.body_mocapid[tgt_mocap_body_id]) if tgt_mocap_body_id >= 0 else -1
    target_pt_mocap_ids: list[int] = []
    if cfg.targets and cfg.sequence_enabled:
        for bid in range(int(model.nbody)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not name or not name.startswith(str(cfg.target_marker_prefix)):
                continue
            mid = int(model.body_mocapid[bid])
            if mid >= 0:
                target_pt_mocap_ids.append(mid)
        target_pt_mocap_ids.sort()
    waypoint_mocap_ids: list[int] = []
    for bid in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if not name or not name.startswith("waypoint_"):
            continue
        mid = int(model.body_mocapid[bid])
        if mid >= 0:
            waypoint_mocap_ids.append(mid)
    waypoint_mocap_ids.sort()

    waypoint_des_mocap_ids: list[int] = []
    for bid in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if not name or not name.startswith("waypoint_des_"):
            continue
        mid = int(model.body_mocapid[bid])
        if mid >= 0:
            waypoint_des_mocap_ids.append(mid)
    waypoint_des_mocap_ids.sort()

    contact_mocap_ids: list[int] = []
    for bid in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if not name or not name.startswith("contact_"):
            continue
        mid = int(model.body_mocapid[bid])
        if mid >= 0:
            contact_mocap_ids.append(mid)
    contact_mocap_ids.sort()

    def set_q(q: np.ndarray) -> None:
        for adr, v in zip(qpos_adrs, q, strict=True):
            data.qpos[adr] = float(v)

    def sync_ee_marker() -> None:
        if ee_mocap_id < 0:
            return
        pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
        R = np.asarray(data.site_xmat[int(ee_site_id)], dtype=float).reshape(3, 3)
        data.mocap_pos[ee_mocap_id] = pos
        data.mocap_quat[ee_mocap_id] = _quat_from_rotmat(R)

    def sync_target_marker(target_pos: np.ndarray, target_R: np.ndarray) -> None:
        if tgt_mocap_id < 0:
            return
        data.mocap_pos[tgt_mocap_id] = np.asarray(target_pos, dtype=float)
        data.mocap_quat[tgt_mocap_id] = _quat_from_rotmat(target_R)

    def place_target_points(cfg_local: LiveConfig) -> None:
        if not target_pt_mocap_ids:
            return
        far = np.array([0.0, 0.0, -10.0], dtype=float)
        for mid in target_pt_mocap_ids:
            data.mocap_pos[mid] = far
        for k, t in enumerate(cfg_local.targets[: len(target_pt_mocap_ids)]):
            data.mocap_pos[target_pt_mocap_ids[k]] = np.asarray(t.pos, dtype=float)

    def update_collision_highlight() -> None:
        # Highlight only geoms involved in current contacts; restore when contact disappears.
        nonlocal highlighted
        current: set[int] = set()
        ncon = int(data.ncon)
        for i in range(ncon):
            c = data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if g1 >= 0:
                current.add(g1)
            if g2 >= 0:
                current.add(g2)

        # Restore no-longer-colliding geoms.
        for gid in list(highlighted - current):
            model.geom_rgba[gid] = geom_rgba_base[gid]
            highlighted.remove(gid)

        # Apply highlight to new colliding geoms.
        if current:
            rgba = np.array(active_cfg.collision_highlight_rgba, dtype=float)
            for gid in current - highlighted:
                model.geom_rgba[gid] = rgba
                highlighted.add(gid)

    def update_contact_markers() -> None:
        if not contact_mocap_ids:
            return
        far = np.array([0.0, 0.0, -10.0], dtype=float)
        for mid in contact_mocap_ids:
            data.mocap_pos[mid] = far
        ncon = int(data.ncon)
        if ncon <= 0:
            return
        k = 0
        for i in range(ncon):
            if k >= len(contact_mocap_ids):
                break
            c = data.contact[i]
            pos = np.asarray(c.pos, dtype=float)
            data.mocap_pos[contact_mocap_ids[k]] = pos
            k += 1

    def arm_human_in_contact() -> bool:
        ncon = int(data.ncon)
        for i in range(ncon):
            c = data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if g1 < 0 or g2 < 0:
                continue
            ct1 = int(geom_contype[g1])
            ct2 = int(geom_contype[g2])
            if (ct1 == 1 and ct2 == 2) or (ct1 == 2 and ct2 == 1):
                return True
        return False

    def clear_waypoints() -> None:
        if not waypoint_mocap_ids:
            return
        far = np.array([0.0, 0.0, -10.0], dtype=float)
        for mid in waypoint_mocap_ids:
            data.mocap_pos[mid] = far

    def clear_desired_waypoints() -> None:
        if not waypoint_des_mocap_ids:
            return
        far = np.array([0.0, 0.0, -10.0], dtype=float)
        for mid in waypoint_des_mocap_ids:
            data.mocap_pos[mid] = far

    def draw_waypoints_from_joint_path(q_list: list[np.ndarray]) -> None:
        if not waypoint_mocap_ids:
            return
        clear_waypoints()
        if not q_list:
            return
        # Subsample if too many.
        maxn = len(waypoint_mocap_ids)
        if len(q_list) > maxn:
            idxs = np.linspace(0, len(q_list) - 1, num=maxn, dtype=int).tolist()
            qs = [q_list[i] for i in idxs]
        else:
            qs = q_list
        # Compute EE positions for each waypoint without affecting on-screen pose (caller should save/restore qpos).
        for k, qk in enumerate(qs):
            set_q(np.asarray(qk, dtype=float))
            mujoco.mj_forward(model, data)
            pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
            data.mocap_pos[waypoint_mocap_ids[k]] = pos

    def draw_desired_waypoints(pts: list[np.ndarray]) -> None:
        if not waypoint_des_mocap_ids:
            return
        clear_desired_waypoints()
        if not pts:
            return
        maxn = len(waypoint_des_mocap_ids)
        if len(pts) > maxn:
            idxs = np.linspace(0, len(pts) - 1, num=maxn, dtype=int).tolist()
            pts2 = [pts[i] for i in idxs]
        else:
            pts2 = pts
        for k, p in enumerate(pts2):
            data.mocap_pos[waypoint_des_mocap_ids[k]] = np.asarray(p, dtype=float)

    def _normalize_q(q_in: np.ndarray, cfg_local: LiveConfig) -> np.ndarray:
        q = np.asarray(q_in, dtype=float).copy()
        if cfg_local.unbounded_joints:
            return q
        q = np.clip(q, cfg_local.q_lower, cfg_local.q_upper)
        for i in range(q.shape[0]):
            q[i] = _wrap_to_pi(float(q[i]))
        return q

    # Initialize qpos.
    q = np.array([math.radians(x) for x in cfg.q_start_deg], dtype=float)
    if len(q) != nj:
        raise SystemExit(f"initial.qpos_degree must have length {nj} (got {len(q)})")
    if (not cfg.unbounded_joints) and (len(cfg.q_lower) != nj or len(cfg.q_upper) != nj):
        raise SystemExit(f"joint_limits_degree must have length {nj} (got {len(cfg.q_lower)}/{len(cfg.q_upper)})")
    # ZBOT joints are continuous; by default we do not constrain angles unless planner.unbounded_joints=false.
    q = _normalize_q(q, cfg)
    set_q(q)
    mujoco.mj_forward(model, data)
    sync_ee_marker()
    if cfg.targets and cfg.sequence_enabled:
        idx0 = max(0, int(cfg.sequence_start_index))
        if idx0 >= len(cfg.targets):
            idx0 = 0
        t0 = cfg.targets[idx0]
        sync_target_marker(np.asarray(t0.pos, dtype=float), t0.R)
    else:
        sync_target_marker(np.asarray(cfg.target_pos), cfg.target_R)
    place_target_points(cfg)
    mujoco.mj_forward(model, data)
    start_in_collision = int(data.ncon) != 0
    if start_in_collision:
        print("WARNING: start state is in collision (including inflated human d_safe); viewer will still start so you can edit the config.")

    def _run_ompl_plan(config_file: Path, *, out_path_json: Path) -> list[np.ndarray]:
        """
        Run OMPL planner in a subprocess (OMPL-Python is unstable in-process) and return qpos path.
        """
        repo_root = Path(__file__).resolve().parents[1]
        payload = json.loads(config_file.read_text(encoding="utf-8"))
        payload.setdefault("output", {})
        payload["output"]["path_json"] = str(out_path_json)
        payload["planner"] = dict(payload.get("planner", {}))
        payload["planner"]["solve_seconds"] = float(active_cfg.ompl_solve_seconds)
        payload["planner"]["simplify"] = bool(active_cfg.ompl_simplify)
        payload["planner"]["validity_resolution"] = float(active_cfg.ompl_validity_resolution)

        tmp_cfg = out_path_json.with_suffix(".config.json")
        tmp_cfg.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root / 'src'}{os.pathsep}{env.get('PYTHONPATH','')}".rstrip(os.pathsep)
        proc = subprocess.run(
            [str(Path(sys.executable)), str(repo_root / "scripts/plan_ompl_handoff.py"), "--config", str(tmp_cfg)],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
        )
        if not out_path_json.exists():
            raise RuntimeError(f"OMPL planning failed (rc={proc.returncode}): {proc.stdout.strip()} {proc.stderr.strip()}")
        try:
            out = json.loads(out_path_json.read_text(encoding="utf-8"))
            qpos = out["qpos_rad"]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to read OMPL path JSON: {out_path_json}") from exc
        return [np.asarray(q, dtype=float) for q in qpos]

    def _run_ompl_plan_for_target(new_cfg: LiveConfig, *, q_start_rad: np.ndarray, out_path_json: Path) -> list[np.ndarray]:
        """
        OMPL planning uses the config file as the base, but in live/sequence mode the current target may be overridden
        in-memory. This helper writes a temporary config that reflects `new_cfg`'s current target pose/mask.
        """
        repo_root = Path(__file__).resolve().parents[1]
        payload = json.loads(config_path.read_text(encoding="utf-8"))

        # Ensure OMPL planner sees the current start state (the live viewer's current qpos).
        payload["initial"] = dict(payload.get("initial", {}))
        q_deg = (np.asarray(q_start_rad, dtype=float) * (180.0 / math.pi)).tolist()
        payload["initial"]["qpos_degree"] = [float(x) for x in q_deg]

        # For continuous joints, OMPL needs a bounded search region. Use a per-joint window around the current state
        # so the state-space extent stays reasonable (and motion checking resolution is meaningful).
        window = max(10.0, float(new_cfg.ompl_window_deg))  # degrees, half-range
        payload["joint_limits_degree"] = {
            "lower": [float(a - window) for a in q_deg],
            "upper": [float(a + window) for a in q_deg],
        }

        payload["target"] = dict(payload.get("target", {}))
        payload["target"]["pos"] = [float(x) for x in new_cfg.target_pos]
        xaxis, zaxis = _xaxis_zaxis_from_R(new_cfg.target_R)
        payload["target"]["xaxis"] = [float(x) for x in xaxis]
        payload["target"]["zaxis"] = [float(x) for x in zaxis]
        payload["target"]["mask6"] = [float(x) for x in np.asarray(new_cfg.mask6, dtype=float).tolist()]
        payload["target"]["orientation_scale_m_per_rad"] = float(new_cfg.orientation_scale_m_per_rad)
        payload["target"]["radius_m"] = float(new_cfg.target_radius_m)

        # Keep config naming consistent: if the user uses `collision` instead of legacy `redundancy`,
        # mirror it for the OMPL planner (which currently reads `redundancy`).
        if "collision" in payload and "redundancy" not in payload:
            payload["redundancy"] = payload["collision"]

        payload.setdefault("output", {})
        payload["output"]["path_json"] = str(out_path_json)
        payload["planner"] = dict(payload.get("planner", {}))
        payload["planner"]["solve_seconds"] = float(new_cfg.ompl_solve_seconds)
        payload["planner"]["simplify"] = bool(new_cfg.ompl_simplify)
        # Auto-tune validity resolution from desired joint-step resolution: OMPL uses a *fraction* of max extent.
        # With large windows this must be tiny to avoid "cutting through" the human between waypoints.
        extent_rad = 0.0
        # RealVectorStateSpace max extent is sqrt(sum(range_i^2)) for per-dimension ranges.
        range_rad = (2.0 * window) * (math.pi / 180.0)
        extent_rad = math.sqrt(float(len(q_deg))) * float(range_rad)
        rad_per = max(1e-3, float(new_cfg.segment_check_rad_per_step))
        auto_res = max(1e-4, min(0.25, 0.5 * float(rad_per) / max(1e-9, float(extent_rad))))
        payload["planner"]["validity_resolution"] = float(min(float(new_cfg.ompl_validity_resolution), auto_res))

        tmp_cfg = out_path_json.with_suffix(".config.json")
        tmp_cfg.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root / 'src'}{os.pathsep}{env.get('PYTHONPATH','')}".rstrip(os.pathsep)
        proc = subprocess.run(
            [str(Path(sys.executable)), str(repo_root / "scripts/plan_ompl_handoff.py"), "--config", str(tmp_cfg)],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
        )
        if not out_path_json.exists():
            raise RuntimeError(f"OMPL planning failed (rc={proc.returncode}): {proc.stdout.strip()} {proc.stderr.strip()}")
        try:
            out = json.loads(out_path_json.read_text(encoding="utf-8"))
            qpos = out["qpos_rad"]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to read OMPL path JSON: {out_path_json}") from exc
        return [np.asarray(q, dtype=float) for q in qpos]

    def task_error(des_pos: np.ndarray, des_R: np.ndarray) -> np.ndarray:
        ee_pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
        ee_R = np.asarray(data.site_xmat[int(ee_site_id)], dtype=float).reshape(3, 3)
        pos_err = ee_pos - des_pos
        if float(np.linalg.norm(active_cfg.mask6[3:6])) > 0.0:
            r_world = _so3_log_world(des_R, ee_R)
            ori_err_m = float(active_cfg.orientation_scale_m_per_rad) * np.asarray(r_world, dtype=float)
        else:
            ori_err_m = np.zeros(3, dtype=float)
        err6 = np.array([pos_err[0], pos_err[1], pos_err[2], ori_err_m[0], ori_err_m[1], ori_err_m[2]], dtype=float)
        return err6 * active_cfg.mask6

    def solve_ik_to(des_pos: np.ndarray, des_R: np.ndarray, waypoint_tol: float) -> tuple[np.ndarray, bool]:
        q_local = np.array([float(data.qpos[adr]) for adr in qpos_adrs], dtype=float)
        last_err_norm = float("inf")
        last_ncon = 0
        best_cost = float("inf")
        best_q = q_local.copy()
        for _ in range(int(active_cfg.ik_max_iters)):
            mujoco.mj_forward(model, data)
            err = task_error(des_pos, des_R)
            err_norm = float(np.linalg.norm(err))
            last_err_norm = err_norm
            last_ncon = int(data.ncon)
            # IMPORTANT: collisions do not affect planning/execution in live mode; they are visualization only.
            # So the objective here is purely to reduce the masked task error.
            if err_norm < best_cost:
                best_cost = float(err_norm)
                best_q = q_local.copy()
            if err_norm <= float(waypoint_tol):
                return q_local, True

            jacp = np.zeros((3, model.nv), dtype=float)
            jacr = np.zeros((3, model.nv), dtype=float)
            mujoco.mj_jacSite(model, data, jacp, jacr, int(ee_site_id))
            Jp = jacp[:, dof_adrs]
            Jr = jacr[:, dof_adrs]
            J = np.vstack([Jp, float(active_cfg.orientation_scale_m_per_rad) * Jr])
            W = np.diag(active_cfg.mask6)
            JW = W @ J
            eW = W @ err
            A = JW.T @ JW + (float(active_cfg.ik_damping) ** 2) * np.eye(nj)
            b = JW.T @ eW
            dq_task = np.linalg.solve(A, b)
            dq = dq_task

            if active_cfg.collision_gain > 0.0 or active_cfg.posture_gain > 0.0:
                Jpinv = np.linalg.solve(A, JW.T)  # (nj,6)
                P = np.eye(nj) - Jpinv @ JW

                # Redundancy resolution: push away from human when too close.
                if active_cfg.collision_gain > 0.0 and active_cfg.collision_clearance_m > 0.0 and human_geoms and arm_geoms:
                    dmin, pair = _closest_arm_human_distance(
                        model=model,
                        data=data,
                        arm_geoms=arm_geoms,
                        human_geoms=human_geoms,
                        distmax=active_cfg.collision_distmax_m,
                    )
                    margin = float(active_cfg.collision_clearance_m) - float(dmin)
                    # If currently in collision, be more aggressive (helps escape first-iteration collisions).
                    if int(data.ncon) != 0:
                        margin = max(margin, 0.02)
                    if pair is not None and margin > 0.0:
                        ga, gh = pair
                        eps = float(active_cfg.collision_eps_rad)
                        eps = max(1e-4, min(0.1, eps))
                        grad = np.zeros(nj, dtype=float)
                        q_base = q_local.copy()
                        for j in range(nj):
                            q_p = q_base.copy()
                            q_m = q_base.copy()
                            q_p[j] = float(q_p[j] + eps)
                            q_m[j] = float(q_m[j] - eps)
                            q_p = _normalize_q(q_p, active_cfg)
                            q_m = _normalize_q(q_m, active_cfg)
                            set_q(q_p)
                            mujoco.mj_forward(model, data)
                            d_p = float(
                                mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(active_cfg.collision_distmax_m), None)
                            )
                            set_q(q_m)
                            mujoco.mj_forward(model, data)
                            d_m = float(
                                mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(active_cfg.collision_distmax_m), None)
                            )
                            grad[j] = (d_p - d_m) / (2.0 * eps)
                        set_q(q_base)
                        mujoco.mj_forward(model, data)

                        g = P @ grad
                        gn = float(np.linalg.norm(g))
                        if gn > 1e-12:
                            g = g / gn
                        dq = dq + (-float(active_cfg.collision_gain) * float(margin)) * g

                # Posture smoothing: minimize curvature / large angles in nullspace.
                if active_cfg.posture_gain > 0.0:
                    grad_post = _posture_gradient(
                        q_local,
                        curvature_weight=active_cfg.posture_curvature_weight,
                        magnitude_weight=active_cfg.posture_magnitude_weight,
                    )
                    gp = P @ grad_post
                    gpn = float(np.linalg.norm(gp))
                    if gpn > 1e-12:
                        gp = gp / gpn
                        dq = dq + float(active_cfg.posture_gain) * gp

            dq = np.clip(dq, -0.5, 0.5)

            # Line-search on step to avoid "running away" from the goal.
            q_base = q_local.copy()
            base_cost = err_norm
            best_step_cost = float(base_cost)
            best_step_q = q_base.copy()

            for alpha in (
                float(active_cfg.ik_step_scale),
                0.5 * float(active_cfg.ik_step_scale),
                0.25 * float(active_cfg.ik_step_scale),
                0.12 * float(active_cfg.ik_step_scale),
            ):
                q_try = q_base - alpha * dq
                q_try = _normalize_q(q_try, active_cfg)
                set_q(q_try)
                mujoco.mj_forward(model, data)
                err_try = task_error(des_pos, des_R)
                err_try_norm = float(np.linalg.norm(err_try))
                if err_try_norm < best_step_cost - 1e-9:
                    best_step_cost = err_try_norm
                    best_step_q = q_try.copy()

            q_local = best_step_q
            set_q(q_local)
        # Return best effort solution even if not converged.
        set_q(best_q)
        mujoco.mj_forward(model, data)
        return best_q, False

    def segment_collision_free(q0: np.ndarray, q1: np.ndarray, steps: int = 20) -> bool:
        for k in range(steps):
            t = k / float(max(steps - 1, 1))
            qq = (1.0 - t) * q0 + t * q1
            set_q(qq)
            mujoco.mj_forward(model, data)
            if arm_human_in_contact():
                return False
        return True

    def plan_from_current(new_cfg: LiveConfig) -> tuple[list[np.ndarray], list[np.ndarray]]:
        mujoco.mj_forward(model, data)
        ee_pos0 = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
        ee_R0 = np.asarray(data.site_xmat[int(ee_site_id)], dtype=float).reshape(3, 3)
        ee_q0 = _quat_from_rotmat(ee_R0)

        mask_xyz = new_cfg.mask6[0:3]
        mask_r = new_cfg.mask6[3:6]
        want_pos = bool(np.any(mask_xyz != 0.0))
        want_ori = bool(np.any(mask_r != 0.0))

        start_pos = ee_pos0
        goal_pos = np.asarray(new_cfg.target_pos, dtype=float)
        if not want_pos:
            goal_pos = start_pos

        start_R = ee_R0
        goal_R = new_cfg.target_R
        if not want_ori:
            goal_R = start_R

        n = max(2, int(new_cfg.num_waypoints))
        desired_pts: list[np.ndarray] = []
        for i in range(n):
            t = i / float(n - 1)
            desired_pts.append(((1.0 - t) * start_pos + t * goal_pos).copy())
        total_pos = float(np.linalg.norm((goal_pos - start_pos) * mask_xyz))
        total_ori = 0.0
        if want_ori:
            q_rel = _quat_from_rotmat(goal_R.T @ start_R)
            if q_rel[0] < 0:
                q_rel = -q_rel
            total_ori = float(new_cfg.orientation_scale_m_per_rad) * float(2.0 * math.acos(float(np.clip(q_rel[0], -1.0, 1.0))))
        total_task = math.sqrt(total_pos * total_pos + total_ori * total_ori)
        spacing = total_task / float(max(n - 1, 1))
        waypoint_tol = min(float(new_cfg.ik_tol_m), max(1e-4, 0.25 * spacing))

        q_path: list[np.ndarray] = []
        q_prev = np.array([float(data.qpos[adr]) for adr in qpos_adrs], dtype=float)
        min_clear = float("inf")
        ik_fail = 0
        seg_collide = 0
        start_q = ee_q0
        goal_q = _quat_from_rotmat(goal_R)
        for i in range(1, n):
            t = i / float(n - 1)
            des_pos = (1.0 - t) * start_pos + t * goal_pos
            if want_ori:
                des_q = _quat_slerp(start_q, goal_q, t)
                des_R = _rotmat_from_quat(des_q)
            else:
                des_R = start_R
            q_next, ok = solve_ik_to(des_pos, des_R, waypoint_tol)
            if not ok:
                ik_fail += 1

            # Stronger continuous checking between waypoints.
            base_steps = max(10, int(new_cfg.segment_check_steps))
            rad_per = max(1e-3, float(new_cfg.segment_check_rad_per_step))
            dq_norm = float(np.linalg.norm(q_next - q_prev))
            steps = max(base_steps, int(math.ceil(dq_norm / rad_per)))
            if not segment_collision_free(q_prev, q_next, steps=steps):
                seg_collide += 1

            # Track minimum arm-human distance along the waypoints (inflated human geometry).
            set_q(q_next)
            mujoco.mj_forward(model, data)
            if human_geoms and arm_geoms:
                dmin = _closest_arm_human_distance_value(
                    model=model,
                    data=data,
                    arm_geoms=arm_geoms,
                    human_geoms=human_geoms,
                    distmax=new_cfg.collision_distmax_m,
                )
                min_clear = min(min_clear, dmin)
            q_path.append(q_next.copy())
            q_prev = q_next.copy()
        if math.isfinite(min_clear):
            print(f"min_clearance_m_inflated={min_clear:.4f} ik_fail={ik_fail} seg_collide={seg_collide}/{max(0, n-1)}")
        return q_path, desired_pts

    def plan_ompl_from_current(new_cfg: LiveConfig) -> tuple[list[np.ndarray], list[np.ndarray]]:
        # Desired points are still shown as the straight-line goal hint.
        mujoco.mj_forward(model, data)
        ee_pos0 = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
        mask_xyz = new_cfg.mask6[0:3]
        want_pos = bool(np.any(mask_xyz != 0.0))
        start_pos = ee_pos0
        goal_pos = np.asarray(new_cfg.target_pos, dtype=float)
        if not want_pos:
            goal_pos = start_pos

        n = max(2, int(new_cfg.num_waypoints))
        desired_pts = [((1.0 - t) * start_pos + t * goal_pos).copy() for t in np.linspace(0.0, 1.0, n)]

        # Subprocess OMPL plan using the current config file, writing into generated/.
        out_path = Path("generated/live_ompl_path.json")
        q_start = np.array([float(data.qpos[adr]) for adr in qpos_adrs], dtype=float)
        q_path = _run_ompl_plan_for_target(new_cfg, q_start_rad=q_start, out_path_json=out_path)

        # Post-check and densify: OMPL's motion checking resolution is fractional and can still miss collisions if the
        # state-space extent is large; validate at our joint-step resolution to avoid executing colliding segments.
        if not q_path:
            raise RuntimeError("OMPL returned an empty path.")
        dense: list[np.ndarray] = []
        prev = q_start.copy()
        for q_next in q_path:
            dq_norm = float(np.linalg.norm(q_next - prev))
            rad_per = max(1e-3, float(new_cfg.segment_check_rad_per_step))
            steps = max(2, int(math.ceil(dq_norm / rad_per)))
            for k in range(1, steps + 1):
                t = k / float(steps)
                qq = (1.0 - t) * prev + t * q_next
                set_q(qq)
                mujoco.mj_forward(model, data)
                if arm_human_in_contact():
                    dmin, pair = (float("inf"), None)
                    if human_geoms and arm_geoms:
                        dmin, pair = _closest_arm_human_distance(
                            model=model,
                            data=data,
                            arm_geoms=arm_geoms,
                            human_geoms=human_geoms,
                            distmax=new_cfg.collision_distmax_m,
                        )
                    raise RuntimeError(
                        f"OMPL path failed arm-human collision post-check at seg_step={k}/{steps} (dmin={dmin:.4f}, pair={pair}); "
                        "shrink ompl_window_deg, decrease planner.validity_resolution, or increase planner.solve_seconds."
                    )
                dense.append(np.asarray(qq, dtype=float).copy())
            prev = q_next.copy()

        return dense, desired_pts

    mtime = config_path.stat().st_mtime
    pending: list[np.ndarray] | None = None
    active_cfg = cfg
    active_target_idx = max(0, int(cfg.sequence_start_index))
    reached_time: float | None = None
    next_autoplan_time: float = 0.0
    seg_start_time: float | None = None
    seg_q0: np.ndarray | None = None
    seg_q1: np.ndarray | None = None

    def cfg_for_active_target() -> tuple[LiveConfig, TargetSpec | None]:
        nonlocal active_target_idx
        if not (active_cfg.targets and active_cfg.sequence_enabled):
            return active_cfg, None
        if active_target_idx < 0 or active_target_idx >= len(active_cfg.targets):
            active_target_idx = 0
        t = active_cfg.targets[active_target_idx]
        return (
            replace(
                active_cfg,
                target_pos=t.pos,
                target_R=t.R,
                mask6=t.mask6,
                orientation_scale_m_per_rad=float(t.orientation_scale_m_per_rad),
                target_radius_m=float(t.radius_m),
            ),
            t,
        )

    with mujoco.viewer.launch_passive(model, data) as viewer:
        fps = 60.0
        frame_dt = 1.0 / fps
        while viewer.is_running():
            t0 = time.time()
            # Poll config change.
            try:
                new_mtime = config_path.stat().st_mtime
            except FileNotFoundError:
                new_mtime = mtime
            if new_mtime != mtime:
                mtime = new_mtime
                try:
                    new_cfg = load_live_config(config_path)
                    # Only support live editing of target pose and masks. Others require restart.
                    if new_cfg.rotations != active_cfg.rotations or new_cfg.mount_pos != active_cfg.mount_pos or new_cfg.mount_euler_deg != active_cfg.mount_euler_deg:
                        print("Config changed rotations/mount; restart live viewer to apply.")
                        active_cfg = new_cfg
                    else:
                        active_cfg = new_cfg
                        if active_cfg.sequence_enabled and active_cfg.targets:
                            active_target_idx = max(0, int(active_cfg.sequence_start_index))
                            if active_target_idx >= len(active_cfg.targets):
                                active_target_idx = 0
                            tcur = active_cfg.targets[active_target_idx]
                            sync_target_marker(np.asarray(tcur.pos, dtype=float), tcur.R)
                        else:
                            sync_target_marker(np.asarray(active_cfg.target_pos), active_cfg.target_R)
                        place_target_points(active_cfg)
                        mujoco.mj_forward(model, data)
                        # If we started in collision, allow the user to fix initial.qpos_degree and apply it on the
                        # next save so the viewer can recover without a restart.
                        if start_in_collision:
                            q_try = np.array([math.radians(x) for x in active_cfg.q_start_deg], dtype=float)
                            if q_try.shape[0] == nj:
                                q_try = _normalize_q(q_try, active_cfg)
                                set_q(q_try)
                                mujoco.mj_forward(model, data)
                                if int(data.ncon) == 0:
                                    start_in_collision = False
                                    print("Recovered: initial state is now collision-free.")
                                else:
                                    print("Still in collision after applying initial.qpos_degree; adjust initial/mount/d_safe and save again.")
                        pending = []  # interrupt current motion; replanning is done online in the viewer loop
                        seg_start_time = None
                        seg_q0 = None
                        seg_q1 = None
                        reached_time = None
                        next_autoplan_time = 0.0
                except Exception as exc:  # noqa: BLE001
                    print(f"Reload/replan failed: {exc}")

            # Online per-target planning: do not pre-plan the full sequence. When idle, plan the next segment.
            if pending is None:
                pending = []
            if (not pending) and (seg_start_time is None) and (time.time() >= next_autoplan_time):
                cfg_target, t_spec = cfg_for_active_target()
                next_autoplan_time = time.time() + max(0.2, float(args.poll_seconds))
                qpos_saved = np.array(data.qpos, dtype=float).copy()
                try:
                    if cfg_target.planner_mode.lower() == "ompl":
                        new_path, desired_pts = plan_ompl_from_current(cfg_target)
                    else:
                        new_path, desired_pts = plan_from_current(cfg_target)
                    pending = list(new_path)
                    draw_waypoints_from_joint_path(pending)
                    draw_desired_waypoints(desired_pts)
                    if t_spec is not None:
                        print(f"Planned target[{active_target_idx:02d}] {t_spec.name}: pos={t_spec.pos}")
                    else:
                        print(f"Planned: target_pos={cfg_target.target_pos} mask6={cfg_target.mask6.tolist()}")
                except Exception as exc:  # noqa: BLE001
                    # Keep viewer alive; collisions are visualization-only and planning failures should not exit.
                    print(f"Plan failed: {exc}")
                    pending = []
                finally:
                    data.qpos[:] = qpos_saved
                    mujoco.mj_forward(model, data)
                    sync_ee_marker()
                    sync_target_marker(np.asarray(cfg_target.target_pos), cfg_target.target_R)
                    place_target_points(active_cfg)
                    mujoco.mj_forward(model, data)

            # If we have a pending path, advance one frame along it.
            if pending:
                # Consume one segment at a time using stable time-based interpolation.
                if seg_start_time is None or seg_q0 is None or seg_q1 is None:
                    seg_start_time = time.time()
                    seg_q0 = np.array([float(data.qpos[adr]) for adr in qpos_adrs], dtype=float)
                    seg_q1 = pending[0]
                seg_seconds = max(1e-6, float(active_cfg.segment_seconds))
                t = (time.time() - float(seg_start_time)) / seg_seconds
                if t >= 1.0:
                    t = 1.0
                q = (1.0 - t) * seg_q0 + t * seg_q1
                set_q(np.asarray(q, dtype=float))
                mujoco.mj_forward(model, data)
                sync_ee_marker()
                cfg_target, _ = cfg_for_active_target()
                sync_target_marker(np.asarray(cfg_target.target_pos), cfg_target.target_R)
                place_target_points(active_cfg)
                mujoco.mj_forward(model, data)
                update_collision_highlight()
                update_contact_markers()
                viewer.sync()
                if t >= 1.0 - 1e-9:
                    pending.pop(0)
                    seg_start_time = None
                    seg_q0 = None
                    seg_q1 = None
                else:
                    pass
            else:
                mujoco.mj_forward(model, data)
                sync_ee_marker()
                cfg_target, _ = cfg_for_active_target()
                sync_target_marker(np.asarray(cfg_target.target_pos), cfg_target.target_R)
                place_target_points(active_cfg)
                mujoco.mj_forward(model, data)
                update_collision_highlight()
                update_contact_markers()
                viewer.sync()

            # Auto-advance to the next target when reached; do not stop on collision (visualization only).
            if (not pending) and (seg_start_time is None) and active_cfg.sequence_enabled and active_cfg.targets:
                cfg_target, _ = cfg_for_active_target()
                ee_pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
                d = float(np.linalg.norm(ee_pos - np.asarray(cfg_target.target_pos, dtype=float)))
                if d <= float(cfg_target.target_radius_m):
                    if reached_time is None:
                        reached_time = time.time()
                    if (time.time() - float(reached_time)) >= float(active_cfg.sequence_dwell_seconds):
                        reached_time = None
                        active_target_idx += 1
                        if active_target_idx >= len(active_cfg.targets):
                            if active_cfg.sequence_loop:
                                active_target_idx = 0
                            else:
                                active_target_idx = len(active_cfg.targets) - 1
                        next_autoplan_time = 0.0
                else:
                    reached_time = None

            sleep = frame_dt - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
