from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys
import time

import numpy as np

from zbot_arm_design.mjcf.markers import inject_mocap_frame, inject_target_frame
from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


@dataclass(frozen=True)
class PlanConfig:
    rotations: list[int]
    q_lower: list[float]
    q_upper: list[float]
    unbounded_joints: bool
    mount_name: str
    mount_pos: tuple[float, float, float]
    mount_euler_deg: tuple[float, float, float]
    q_start_deg: list[float]
    target_name: str
    target_pos: tuple[float, float, float]
    target_euler_deg: tuple[float, float, float]
    target_xaxis: tuple[float, float, float]
    target_zaxis: tuple[float, float, float]
    target_mask6: tuple[int, int, int, int, int, int]
    target_orientation_scale: float
    target_radius_m: float
    d_safe_m: float
    num_waypoints: int
    ik_max_iters: int
    ik_damping: float
    ik_step_scale: float
    ik_tol_m: float
    redundancy_clearance_m: float
    redundancy_gain: float
    redundancy_eps_rad: float
    redundancy_distmax_m: float
    posture_gain: float
    posture_curvature_weight: float
    posture_magnitude_weight: float
    zbot_scene_path: Path
    scene_xml: Path
    path_json: Path


def _t3(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _deg_list(v: list[float]) -> list[float]:
    return [float(x) for x in v]


def load_config(path: Path) -> PlanConfig:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    arm = data.get("arm", {})
    planner = data.get("planner", {})
    unbounded_joints = bool(planner.get("unbounded_joints", True))
    jl = data.get("joint_limits_degree", None)
    if jl is None:
        if not unbounded_joints:
            raise ValueError("Missing joint_limits_degree (required when planner.unbounded_joints=false)")
        q_lower = []
        q_upper = []
    else:
        q_lower = [math.radians(float(x)) for x in jl["lower"]]
        q_upper = [math.radians(float(x)) for x in jl["upper"]]
    mount = data["mount"]
    target = data["target"]
    cart = data.get("cartesian", {})
    ik = data.get("ik", {})
    red = data.get("redundancy", {})
    posture = data.get("posture", {})
    target_euler_deg = _t3(target.get("euler_deg", [0, 0, 0]))
    xaxis_raw = target.get("xaxis", None)
    zaxis_raw = target.get("zaxis", None)
    if xaxis_raw is not None and zaxis_raw is not None:
        target_xaxis = _t3(xaxis_raw)
        target_zaxis = _t3(zaxis_raw)
    else:
        target_xaxis, target_zaxis = _euler_deg_to_xz_axes(target_euler_deg)
    return PlanConfig(
        rotations=[int(x) for x in data["rotations"]],
        q_lower=q_lower,
        q_upper=q_upper,
        unbounded_joints=unbounded_joints,
        mount_name=str(mount.get("name", "waist")),
        mount_pos=_t3(mount["pos"]),
        mount_euler_deg=_t3(mount["euler_deg"]),
        q_start_deg=_deg_list(data["initial"]["qpos_degree"]),
        target_name=str(target.get("name", "handoff_target")),
        target_pos=_t3(target["pos"]),
        target_euler_deg=target_euler_deg,
        target_xaxis=target_xaxis,
        target_zaxis=target_zaxis,
        target_mask6=tuple(int(x) for x in target.get("mask6", [1, 1, 1, 0, 0, 0])),
        target_orientation_scale=float(target.get("orientation_scale_m_per_rad", 0.2)),
        target_radius_m=float(target.get("radius_m", 0.05)),
        d_safe_m=float(data.get("safety", {}).get("d_safe_m", 0.02)),
        num_waypoints=int(cart.get("num_waypoints", 50)),
        ik_max_iters=int(ik.get("max_iters", 200)),
        ik_damping=float(ik.get("damping", 1e-3)),
        ik_step_scale=float(ik.get("step_scale", 0.6)),
        ik_tol_m=float(ik.get("tol_m", 5e-3)),
        redundancy_clearance_m=float(red.get("clearance_m", 0.0)),
        redundancy_gain=float(red.get("gain", 0.0)),
        redundancy_eps_rad=float(red.get("finite_diff_eps_rad", 0.01)),
        redundancy_distmax_m=float(red.get("distmax_m", 0.5)),
        posture_gain=float(posture.get("gain", 0.0)),
        posture_curvature_weight=float(posture.get("curvature_weight", 1.0)),
        posture_magnitude_weight=float(posture.get("magnitude_weight", 0.0)),
        zbot_scene_path=Path(str(arm.get("scene_xml", "models/zbot/scene.xml"))),
        scene_xml=Path(data.get("output", {}).get("scene_xml", "generated/cartesian_ik_scene.xml")),
        path_json=Path(data.get("output", {}).get("path_json", "generated/cartesian_ik_path.json")),
    )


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
    # Columns are x,y,z.
    return np.column_stack([x, y, z])


def _so3_log_world(des_R: np.ndarray, ee_R: np.ndarray) -> np.ndarray:
    """
    Rotation error as a 3-vector in world frame (radians), compatible with MuJoCo's site rotational Jacobian.
    """
    # MuJoCo's site rotational Jacobian maps qdot -> site angular velocity in world frame.
    # With the update rule `q <- q - dq`, define the orientation error as "current minus desired":
    #   R_err = des^T * ee (expressed in desired frame), then map axis-angle to world via des_R.
    R_err = des_R.T @ ee_R
    q_err = _quat_from_rotmat(R_err)  # wxyz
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


def _inject_target_site(
    xml_path: Path,
    *,
    name: str,
    pos: tuple[float, float, float],
    xaxis: tuple[float, float, float],
    zaxis: tuple[float, float, float],
) -> None:
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    R = _rotation_from_xz(xaxis, zaxis)
    x = R[:, 0]
    y = R[:, 1]

    ET.SubElement(
        worldbody,
        "site",
        {
            "name": name,
            "pos": f"{pos[0]} {pos[1]} {pos[2]}",
            "size": "0.02",
            "rgba": "0.2 1 0.2 0.9",
            "xyaxes": f"{x[0]} {x[1]} {x[2]} {y[0]} {y[1]} {y[2]}",
        },
    )

    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    xml_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def _wrap_to_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _normalize_q(q_in: np.ndarray, *, cfg: PlanConfig) -> np.ndarray:
    q = np.asarray(q_in, dtype=float).copy()
    if cfg.unbounded_joints:
        return q
    if cfg.q_lower and cfg.q_upper:
        q = np.clip(q, np.asarray(cfg.q_lower, dtype=float), np.asarray(cfg.q_upper, dtype=float))
    for i in range(int(q.shape[0])):
        q[i] = _wrap_to_pi(float(q[i]))
    return q


def _indexed_ids(model: "object", objtype: "object", prefix: str) -> list[tuple[int, int]]:
    import mujoco  # type: ignore

    if objtype == mujoco.mjtObj.mjOBJ_JOINT:
        count = int(model.njnt)
    elif objtype == mujoco.mjtObj.mjOBJ_SITE:
        count = int(model.nsite)
    else:
        raise ValueError("Unsupported objtype for indexed scan")

    out: list[tuple[int, int]] = []
    for obj_id in range(count):
        name = mujoco.mj_id2name(model, objtype, int(obj_id))
        if not name or not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if not suffix.isdigit():
            continue
        out.append((int(suffix), int(obj_id)))
    out.sort(key=lambda x: x[0])
    return out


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


def _posture_gradient(q: np.ndarray, *, curvature_weight: float, magnitude_weight: float) -> np.ndarray:
    """
    Gradient of a simple smoothness objective:
      f = 0.5 * w_curv * sum_i (q[i+1] - 2 q[i] + q[i-1])^2  +  0.5 * w_mag * sum_i q[i]^2
    """
    q = np.asarray(q, dtype=float)
    nj = int(q.shape[0])
    g = np.zeros(nj, dtype=float)

    if magnitude_weight != 0.0:
        g = g + float(magnitude_weight) * q

    w = float(curvature_weight)
    if w != 0.0 and nj >= 3:
        # Second differences s[i] defined for i=1..nj-2
        s = np.zeros(nj, dtype=float)
        for i in range(1, nj - 1):
            s[i] = q[i + 1] - 2.0 * q[i] + q[i - 1]
        # g += w * D^T * s
        for i in range(1, nj - 1):
            si = s[i]
            g[i - 1] += w * si
            g[i] += w * (-2.0 * si)
            g[i + 1] += w * si

    return g


def main() -> int:
    ap = argparse.ArgumentParser(description="Plan a straight-line Cartesian handoff trajectory via continuous IK (MuJoCo Jacobian) + collision checks.")
    ap.add_argument("--config", default="configs/cartesian_ik_plan_example.json")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))

    import subprocess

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

    cfg.scene_xml.parent.mkdir(parents=True, exist_ok=True)
    generate_astronaut_arm_task_scene(
        zbot_scene_path=cfg.zbot_scene_path,
        human_config_path=Path("models/human/astronaut_default.json"),
        human_body_path=Path("generated/astronaut_body_planning.xml"),
        rotations=cfg.rotations,
        out_path=cfg.scene_xml,
        mount=cfg.mount_name,
        mount_pos_override=cfg.mount_pos,
        arm_base_euler=f"{cfg.mount_euler_deg[0]} {cfg.mount_euler_deg[1]} {cfg.mount_euler_deg[2]}",
    )
    _inject_target_site(cfg.scene_xml, name=cfg.target_name, pos=cfg.target_pos, xaxis=cfg.target_xaxis, zaxis=cfg.target_zaxis)
    xaxis, zaxis = cfg.target_xaxis, cfg.target_zaxis
    inject_target_frame(cfg.scene_xml, body_name="handoff_target_frame", pos=cfg.target_pos, xaxis=xaxis, zaxis=zaxis, length=0.10, radius=0.006)
    inject_mocap_frame(cfg.scene_xml, body_name="ee_mocap_frame", length=0.10, radius=0.006)

    import mujoco  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(cfg.scene_xml))
    data = mujoco.MjData(model)

    ee_sites = _indexed_ids(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site_")
    if not ee_sites:
        raise SystemExit("Missing ee_site_<i> sites in scene (from zbot_body.xml).")
    ee_site_id = int(ee_sites[-1][1])
    tgt_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, cfg.target_name)
    if ee_site_id < 0 or tgt_site_id < 0:
        raise SystemExit("Missing ee_site_5 or target site in scene")

    joints = _indexed_ids(model, mujoco.mjtObj.mjOBJ_JOINT, "j_ma_mb_")
    if not joints:
        raise SystemExit("Missing joints named j_ma_mb_<i> in scene.")
    joint_ids = [jid for _, jid in joints]
    qpos_adrs = [int(model.jnt_qposadr[jid]) for jid in joint_ids]
    dof_adrs = [int(model.jnt_dofadr[jid]) for jid in joint_ids]
    nj = len(joint_ids)
    arm_geoms, human_geoms = _collect_geoms(model)

    ee_mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee_mocap_frame")
    ee_mocap_id = int(model.body_mocapid[ee_mocap_body_id]) if ee_mocap_body_id >= 0 else -1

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

    def collision_free() -> bool:
        mujoco.mj_forward(model, data)
        return int(data.ncon) == 0

    q = np.array([math.radians(x) for x in cfg.q_start_deg], dtype=float)
    if len(cfg.q_start_deg) != nj:
        raise SystemExit(f"initial.qpos_degree must have length {nj} (got {len(cfg.q_start_deg)})")
    if (not cfg.unbounded_joints) and (len(cfg.q_lower) != nj or len(cfg.q_upper) != nj):
        raise SystemExit(f"joint_limits_degree must have length {nj} (got {len(cfg.q_lower)}/{len(cfg.q_upper)})")
    q = _normalize_q(q, cfg=cfg)
    set_q(q)
    mujoco.mj_forward(model, data)
    sync_ee_marker()
    mujoco.mj_forward(model, data)
    if int(data.ncon) != 0:
        raise SystemExit("Start state is in collision (including inflated human d_safe). Adjust mount/initial qpos.")

    start_pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
    start_R = np.asarray(data.site_xmat[int(ee_site_id)], dtype=float).reshape(3, 3)
    start_q = _quat_from_rotmat(start_R)

    tgt_pos = np.asarray(data.site_xpos[int(tgt_site_id)], dtype=float)
    tgt_R = np.asarray(data.site_xmat[int(tgt_site_id)], dtype=float).reshape(3, 3)
    tgt_q = _quat_from_rotmat(tgt_R)

    mask = np.array(cfg.target_mask6, dtype=float)
    want_ori = bool(np.any(mask[3:6] != 0.0))
    nw = max(2, int(cfg.num_waypoints))

    def task_error(des_pos: np.ndarray, des_R: np.ndarray) -> np.ndarray:
        ee_pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
        ee_R = np.asarray(data.site_xmat[int(ee_site_id)], dtype=float).reshape(3, 3)
        pos_err = ee_pos - des_pos
        if want_ori:
            r_world = _so3_log_world(des_R, ee_R)
            ori_err_m = cfg.target_orientation_scale * np.asarray(r_world, dtype=float)
        else:
            ori_err_m = np.zeros(3, dtype=float)
        err6 = np.array([pos_err[0], pos_err[1], pos_err[2], ori_err_m[0], ori_err_m[1], ori_err_m[2]], dtype=float)
        return err6 * mask

    # Per-waypoint tolerance: if the user sets a large tol (e.g. 5mm) but the waypoint spacing is smaller,
    # IK would return immediately and the arm appears "not moving". Clamp tol to a fraction of spacing.
    dist_total = float(np.linalg.norm(tgt_pos - start_pos))
    spacing = dist_total / float(max(nw - 1, 1))
    waypoint_tol = min(float(cfg.ik_tol_m), max(1e-4, 0.25 * spacing))

    def solve_ik_to(des_pos: np.ndarray, des_R: np.ndarray) -> np.ndarray:
        q_local = np.array([float(data.qpos[adr]) for adr in qpos_adrs], dtype=float)
        for _ in range(int(cfg.ik_max_iters)):
            mujoco.mj_forward(model, data)
            err = task_error(des_pos, des_R)
            err_norm = float(np.linalg.norm(err))
            # Converge only if the task is satisfied AND the state is collision-free.
            if err_norm <= float(waypoint_tol) and int(data.ncon) == 0:
                return q_local

            jacp = np.zeros((3, model.nv), dtype=float)
            jacr = np.zeros((3, model.nv), dtype=float)
            mujoco.mj_jacSite(model, data, jacp, jacr, int(ee_site_id))
            Jp = jacp[:, dof_adrs]
            Jr = jacr[:, dof_adrs]

            J = np.vstack([Jp, cfg.target_orientation_scale * Jr])  # 6x6 in meters
            W = np.diag(mask)  # 6x6
            JW = W @ J
            eW = W @ err

            A = JW.T @ JW + (float(cfg.ik_damping) ** 2) * np.eye(nj)
            b = JW.T @ eW
            dq_task = np.linalg.solve(A, b)

            dq = dq_task
            # Redundancy resolution: use nullspace to (1) keep clearance to human and (2) keep a smooth posture.
            if cfg.redundancy_gain > 0.0 or cfg.posture_gain > 0.0:
                # Nullspace projector with our damped pseudo-inverse.
                Jpinv = np.linalg.solve(A, JW.T)  # (nj,6)
                P = np.eye(nj) - Jpinv @ JW

                # Clearance term needs geom sets; if missing, we skip it.
                if cfg.redundancy_gain > 0.0 and human_geoms and arm_geoms:
                    dmin, pair = _closest_arm_human_distance(
                        model=model,
                        data=data,
                        arm_geoms=arm_geoms,
                        human_geoms=human_geoms,
                        distmax=cfg.redundancy_distmax_m,
                    )
                    margin = float(cfg.redundancy_clearance_m) - float(dmin)
                    # If we're in collision (arm-human or arm-arm), be more aggressive in pushing away from human.
                    if int(data.ncon) != 0:
                        margin = max(margin, 0.01)

                    if pair is not None and margin > 0.0:
                        ga, gh = pair
                        eps = float(cfg.redundancy_eps_rad)
                        eps = max(1e-4, min(0.1, eps))
                        grad = np.zeros(nj, dtype=float)
                        q_base = q_local.copy()
                        for j in range(nj):
                            q_p = q_base.copy()
                            q_m = q_base.copy()
                            q_p[j] = float(q_p[j] + eps)
                            q_m[j] = float(q_m[j] - eps)
                            q_p = _normalize_q(q_p, cfg=cfg)
                            q_m = _normalize_q(q_m, cfg=cfg)
                            set_q(q_p)
                            mujoco.mj_forward(model, data)
                            d_p = float(
                                mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(cfg.redundancy_distmax_m), None)
                            )
                            set_q(q_m)
                            mujoco.mj_forward(model, data)
                            d_m = float(
                                mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(cfg.redundancy_distmax_m), None)
                            )
                            grad[j] = (d_p - d_m) / (2.0 * eps)
                        # Restore q.
                        set_q(q_base)
                        mujoco.mj_forward(model, data)

                        g = P @ grad
                        gn = float(np.linalg.norm(g))
                        if gn > 1e-12:
                            g = g / gn
                        dq = dq + (-float(cfg.redundancy_gain) * float(margin)) * g

                # Posture term: minimize curvature/large angles in nullspace (smooth, rounded shape).
                if cfg.posture_gain > 0.0:
                    grad_post = _posture_gradient(
                        q_local,
                        curvature_weight=cfg.posture_curvature_weight,
                        magnitude_weight=cfg.posture_magnitude_weight,
                    )
                    gp = P @ grad_post
                    gpn = float(np.linalg.norm(gp))
                    if gpn > 1e-12:
                        gp = gp / gpn
                        dq = dq + float(cfg.posture_gain) * gp

            dq = np.clip(dq, -0.5, 0.5)  # rad step clamp

            q_local = _normalize_q(q_local - float(cfg.ik_step_scale) * dq, cfg=cfg)
            set_q(q_local)

        raise RuntimeError("IK failed to converge")

    def segment_collision_free(q0: np.ndarray, q1: np.ndarray, steps: int = 30) -> bool:
        for k in range(steps):
            t = k / float(max(steps - 1, 1))
            qq = (1.0 - t) * q0 + t * q1
            set_q(qq)
            mujoco.mj_forward(model, data)
            if int(data.ncon) != 0:
                return False
        return True

    # Build Cartesian waypoints (straight line in position; optional slerp in orientation).
    q_path: list[list[float]] = [[float(x) for x in q]]

    q_prev = q.copy()
    t_plan0 = time.perf_counter()
    min_clear = float("inf")
    for idx in range(1, nw):
        t = idx / float(nw - 1)
        des_pos = (1.0 - t) * start_pos + t * tgt_pos
        if want_ori:
            des_q = _quat_slerp(start_q, tgt_q, t)
            des_R = _rotmat_from_quat(des_q)
        else:
            des_R = start_R

        try:
            q_next = solve_ik_to(des_pos, des_R)
        except RuntimeError as exc:
            raise SystemExit(f"IK failed at waypoint {idx}/{nw-1} (t={t:.3f}): {exc}") from exc

        if not segment_collision_free(q_prev, q_next, steps=30):
            raise SystemExit(f"Collision detected between waypoints {idx-1}->{idx}.")

        q_prev = q_next.copy()
        q_path.append([float(x) for x in q_next])
        # Track minimum clearance to human along the planned waypoints.
        set_q(q_prev)
        mujoco.mj_forward(model, data)
        if human_geoms and arm_geoms:
            dmin, _ = _closest_arm_human_distance(
                model=model,
                data=data,
                arm_geoms=arm_geoms,
                human_geoms=human_geoms,
                distmax=cfg.redundancy_distmax_m,
            )
            min_clear = min(min_clear, float(dmin))

    # Ensure final is within radius of the target (masked 6D metric).
    set_q(q_prev)
    mujoco.mj_forward(model, data)
    final_err = task_error(tgt_pos, tgt_R)
    final_d = float(np.linalg.norm(final_err))
    if final_d > float(cfg.target_radius_m) + 1e-9:
        raise SystemExit(f"Final waypoint not within target.radius_m: d={final_d:.4f} > {cfg.target_radius_m:.4f}")

    cfg.path_json.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"scene": str(cfg.scene_xml), "qpos_rad": q_path}
    payload["stats"] = {
        "dof": int(nj),
        "waypoints": int(len(q_path)),
        "min_clearance_m_inflated": float(min_clear) if math.isfinite(min_clear) else None,
        "planning_seconds": float(time.perf_counter() - t_plan0),
        "redundancy": {
            "enabled": bool(cfg.redundancy_gain > 0.0 and cfg.redundancy_clearance_m > 0.0),
            "clearance_m": float(cfg.redundancy_clearance_m),
            "gain": float(cfg.redundancy_gain),
        },
        "posture": {
            "enabled": bool(cfg.posture_gain > 0.0),
            "gain": float(cfg.posture_gain),
            "curvature_weight": float(cfg.posture_curvature_weight),
            "magnitude_weight": float(cfg.posture_magnitude_weight),
        },
    }
    cfg.path_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote path: {cfg.path_json}")
    print(f"Scene: {cfg.scene_xml}")
    if math.isfinite(min_clear):
        print(f"min_clearance_m_inflated={min_clear:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
