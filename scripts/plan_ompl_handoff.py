from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys
import os

import numpy as np

from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene
from zbot_arm_design.mjcf.markers import inject_mocap_frame, inject_target_frame


@dataclass(frozen=True)
class PlanConfig:
    rotations: list[int]
    q_lower: list[float]
    q_upper: list[float]
    mount_name: str
    mount_pos: tuple[float, float, float]
    mount_euler_deg: tuple[float, float, float]
    q_start_deg: list[float]
    target_name: str
    target_pos: tuple[float, float, float]
    target_euler_deg: tuple[float, float, float]
    target_mask6: tuple[int, int, int, int, int, int]
    target_orientation_scale: float
    target_radius_m: float
    d_safe_m: float
    redundancy_clearance_m: float
    redundancy_gain: float
    redundancy_distmax_m: float
    posture_gain: float
    posture_curvature_weight: float
    posture_magnitude_weight: float
    solve_seconds: float
    simplify: bool
    validity_resolution: float
    allow_approximate: bool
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
    jl = data["joint_limits_degree"]
    q_lower = [math.radians(float(x)) for x in jl["lower"]]
    q_upper = [math.radians(float(x)) for x in jl["upper"]]
    mount = data["mount"]
    target = data["target"]
    red = data.get("redundancy", {})
    posture = data.get("posture", {})
    planner = data.get("planner", {})
    return PlanConfig(
        rotations=[int(x) for x in data["rotations"]],
        q_lower=q_lower,
        q_upper=q_upper,
        mount_name=str(mount.get("name", "waist")),
        mount_pos=_t3(mount["pos"]),
        mount_euler_deg=_t3(mount["euler_deg"]),
        q_start_deg=_deg_list(data["initial"]["qpos_degree"]),
        target_name=str(target.get("name", "handoff_target")),
        target_pos=_t3(target["pos"]),
        target_euler_deg=_t3(target.get("euler_deg", [0, 0, 0])),
        target_mask6=tuple(int(x) for x in target.get("mask6", [1, 1, 1, 0, 0, 0])),
        target_orientation_scale=float(target.get("orientation_scale_m_per_rad", 0.2)),
        target_radius_m=float(target.get("radius_m", 0.05)),
        d_safe_m=float(data.get("safety", {}).get("d_safe_m", 0.05)),
        redundancy_clearance_m=float(red.get("clearance_m", 0.0)),
        redundancy_gain=float(red.get("gain", 0.0)),
        redundancy_distmax_m=float(red.get("distmax_m", 0.6)),
        posture_gain=float(posture.get("gain", 0.0)),
        posture_curvature_weight=float(posture.get("curvature_weight", 1.0)),
        posture_magnitude_weight=float(posture.get("magnitude_weight", 0.0)),
        solve_seconds=float(planner.get("solve_seconds", 5.0)),
        simplify=bool(planner.get("simplify", True)),
        validity_resolution=float(planner.get("validity_resolution", 0.01)),
        allow_approximate=bool(planner.get("allow_approximate", False)),
        zbot_scene_path=Path(str(arm.get("scene_xml", "models/zbot/scene.xml"))),
        scene_xml=Path(data.get("output", {}).get("scene_xml", "generated/ompl_scene.xml")),
        path_json=Path(data.get("output", {}).get("path_json", "generated/ompl_path.json")),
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


def _rotmat_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    r20 = float(R[2, 0])
    r21 = float(R[2, 1])
    r22 = float(R[2, 2])
    r10 = float(R[1, 0])
    r00 = float(R[0, 0])
    ry = math.asin(max(-1.0, min(1.0, -r20)))
    cy = math.cos(ry)
    if abs(cy) > 1e-8:
        rx = math.atan2(r21, r22)
        rz = math.atan2(r10, r00)
    else:
        rx = 0.0
        rz = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    return rx, ry, rz


def _quat_from_rotmat_mujoco(R: np.ndarray) -> np.ndarray:
    import mujoco  # type: ignore

    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def _so3_log_world(des_R: np.ndarray, ee_R: np.ndarray) -> np.ndarray:
    R_err = des_R.T @ ee_R
    q_err = _quat_from_rotmat_mujoco(R_err)  # wxyz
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
) -> float:
    import mujoco  # type: ignore

    best = float("inf")
    for ga in arm_geoms:
        for gh in human_geoms:
            d = float(mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(distmax), None))
            if d < best:
                best = d
    return best


def _posture_cost(q: np.ndarray, *, curvature_weight: float, magnitude_weight: float) -> float:
    q = np.asarray(q, dtype=float)
    nj = int(q.shape[0])
    cost = 0.0
    if magnitude_weight != 0.0:
        cost += 0.5 * float(magnitude_weight) * float(np.dot(q, q))
    w = float(curvature_weight)
    if w != 0.0 and nj >= 3:
        s = q[2:] - 2.0 * q[1:-1] + q[:-2]
        cost += 0.5 * w * float(np.dot(s, s))
    return float(cost)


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


def _inject_target_site(xml_path: Path, *, name: str, pos: tuple[float, float, float], euler_deg: tuple[float, float, float]) -> None:
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    x0, z0 = _euler_deg_to_xz_axes(euler_deg)
    x = np.array(x0, dtype=float)
    z = np.array(z0, dtype=float)
    z = z / max(np.linalg.norm(z), 1e-12)
    x = x - z * float(np.dot(x, z))
    x = x / max(np.linalg.norm(x), 1e-12)
    y = np.cross(z, x)
    y = y / max(np.linalg.norm(y), 1e-12)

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


def main() -> int:
    ap = argparse.ArgumentParser(description="Plan a collision-free path to handoff target using OMPL-Python + MuJoCo validity.")
    ap.add_argument("--config", default="configs/ompl_plan_example.json")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))

    # Generate astronaut body fragment with d_safe inflation (collision geoms only).
    # MJCF remains the single source-of-truth; this just produces a planning scene variant.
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
    _inject_target_site(cfg.scene_xml, name=cfg.target_name, pos=cfg.target_pos, euler_deg=cfg.target_euler_deg)
    # Visualization markers (viewer): target frame + end-effector frame.
    xaxis, zaxis = _euler_deg_to_xz_axes(cfg.target_euler_deg)
    inject_target_frame(
        cfg.scene_xml,
        body_name="handoff_target_frame",
        pos=cfg.target_pos,
        xaxis=xaxis,
        zaxis=zaxis,
        length=0.10,
        radius=0.006,
    )
    inject_mocap_frame(cfg.scene_xml, body_name="ee_mocap_frame", length=0.10, radius=0.006)

    # OMPL Python bindings are a native extension; if it aborts on import, detect via subprocess first.
    probe = subprocess.run([sys.executable, "-c", "import ompl"], capture_output=True, text=True)
    if probe.returncode != 0:
        print("OMPL-Python failed to import in this environment (native extension crash or missing deps).")
        if probe.stdout:
            print(probe.stdout.rstrip())
        if probe.stderr:
            print(probe.stderr.rstrip())
        print(f"Scene prepared at: {cfg.scene_xml}")
        return 2

    from ompl import base as ob  # type: ignore
    from ompl import geometric as og  # type: ignore

    import mujoco  # type: ignore

    try:
        model = mujoco.MjModel.from_xml_path(str(cfg.scene_xml))
        data = mujoco.MjData(model)

        ee_sites = _indexed_ids(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site_")
        if not ee_sites:
            print("Missing ee_site_<i> in scene")
            print(f"Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(5)
        ee_id = int(ee_sites[-1][1])
        tgt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, cfg.target_name)
        if ee_id < 0 or tgt_id < 0:
            print("Missing ee_site_5 or target site in scene")
            print(f"Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(5)

        joints = _indexed_ids(model, mujoco.mjtObj.mjOBJ_JOINT, "j_ma_mb_")
        if not joints:
            print("Missing joints j_ma_mb_<i> in scene")
            print(f"Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(5)
        joint_ids = [jid for _, jid in joints]
        qpos_adrs = [int(model.jnt_qposadr[jid]) for jid in joint_ids]
        n = len(qpos_adrs)
        if len(cfg.q_lower) != n or len(cfg.q_upper) != n or len(cfg.q_start_deg) != n:
            print(f"Config joint dims mismatch: model DoF={n}, q_lower={len(cfg.q_lower)}, q_upper={len(cfg.q_upper)}, q_start={len(cfg.q_start_deg)}")
            print(f"Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(5)

        arm_geoms, human_geoms = _collect_geoms(model)

        def set_q(q: np.ndarray) -> None:
            for adr, v in zip(qpos_adrs, q, strict=True):
                data.qpos[adr] = float(v)

        def goal_distance(q: np.ndarray) -> float:
            set_q(q)
            mujoco.mj_forward(model, data)
            ee_pos = np.asarray(data.site_xpos[int(ee_id)], dtype=float)
            tgt_pos = np.asarray(data.site_xpos[int(tgt_id)], dtype=float)
            pos_err = ee_pos - tgt_pos

            ee_R = np.asarray(data.site_xmat[int(ee_id)], dtype=float).reshape(3, 3)
            tgt_R = np.asarray(data.site_xmat[int(tgt_id)], dtype=float).reshape(3, 3)
            r_world = _so3_log_world(tgt_R, ee_R)
            ori_err_m = cfg.target_orientation_scale * np.asarray(r_world, dtype=float)

            m = np.array(cfg.target_mask6, dtype=float)
            err6 = np.array([pos_err[0], pos_err[1], pos_err[2], ori_err_m[0], ori_err_m[1], ori_err_m[2]], dtype=float)
            return float(np.linalg.norm(err6 * m))

        def clearance_penalty(q: np.ndarray) -> float:
            if cfg.redundancy_gain <= 0.0 or cfg.redundancy_clearance_m <= 0.0 or not human_geoms or not arm_geoms:
                return 0.0
            set_q(q)
            mujoco.mj_forward(model, data)
            dmin = _closest_arm_human_distance(
                model=model,
                data=data,
                arm_geoms=arm_geoms,
                human_geoms=human_geoms,
                distmax=cfg.redundancy_distmax_m,
            )
            margin = float(cfg.redundancy_clearance_m) - float(dmin)
            if margin <= 0.0:
                return 0.0
            return float(cfg.redundancy_gain) * float(margin * margin)

        def valid_state(q: np.ndarray) -> bool:
            set_q(q)
            mujoco.mj_forward(model, data)
            return int(data.ncon) == 0

        # OMPL setup (SimpleSetup)
        space = ob.RealVectorStateSpace(n)
        bounds = ob.RealVectorBounds(n)
        for i in range(n):
            bounds.setLow(i, float(cfg.q_lower[i]))
            bounds.setHigh(i, float(cfg.q_upper[i]))
        space.setBounds(bounds)

        ss = og.SimpleSetup(space)
        # Increase motion checking resolution to reduce "cutting through" obstacles between waypoints.
        # This is a fraction of the space extent; smaller -> more checks.
        res = float(cfg.validity_resolution)
        res = max(1e-4, min(0.25, res))
        ss.getSpaceInformation().setStateValidityCheckingResolution(res)

        class ValidityChecker(ob.StateValidityChecker):
            def isValid(self, state) -> bool:  # type: ignore[override]
                q = np.array([state[i] for i in range(n)], dtype=float)
                return bool(valid_state(q))

        ss.setStateValidityChecker(ValidityChecker(ss.getSpaceInformation()))

        start = ob.State(space)
        q_start = np.array([math.radians(x) for x in cfg.q_start_deg], dtype=float)
        for i in range(n):
            start[i] = float(q_start[i])
        if not valid_state(q_start):
            rng = np.random.default_rng(0)
            found = False
            for _ in range(50000):
                q_try = np.array([rng.uniform(cfg.q_lower[i], cfg.q_upper[i]) for i in range(n)], dtype=float)
                if valid_state(q_try):
                    q_start = q_try
                    for i in range(n):
                        start[i] = float(q_start[i])
                    found = True
                    break
            if not found:
                print("Start state is in collision (including d_safe inflated human), and no collision-free start was found by random sampling.")
                print(f"Scene: {cfg.scene_xml}")
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(3)

        ss.setStartState(start)

        # If the start already satisfies the (masked) 6D task-space goal, return a trivial path.
        if valid_state(q_start) and goal_distance(q_start) <= float(cfg.target_radius_m):
            cfg.path_json.parent.mkdir(parents=True, exist_ok=True)
            cfg.path_json.write_text(
                json.dumps({"scene": str(cfg.scene_xml), "qpos_rad": [[float(x) for x in q_start]]}, indent=2),
                encoding="utf-8",
            )
            print(f"Wrote path: {cfg.path_json}")
            print(f"Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)

        class GoalRegion(ob.GoalSampleableRegion):
            def __init__(self, si_):
                super().__init__(si_)
                self.setThreshold(float(cfg.target_radius_m))
                self._rng = np.random.default_rng(1234)

            def distanceGoal(self, state) -> float:  # type: ignore[override]
                q = np.array([state[i] for i in range(n)], dtype=float)
                return float(goal_distance(q))

            def maxSampleCount(self) -> int:  # type: ignore[override]
                return 10_000_000

            def sampleGoal(self, state) -> None:  # type: ignore[override]
                # Rejection sample joint-space goal states that are collision-free and within the task-space radius.
                # This keeps the model source-of-truth in MuJoCo while providing OMPL a sampleable goal.
                # Prefer goal samples that are close to the start in joint-space (reduces "unnecessary" motion
                # when multiple IK solutions satisfy the same 6D pose target).
                for _ in range(6000):
                    q = q_start + self._rng.normal(0.0, 0.25, size=(n,))
                    for i in range(n):
                        q[i] = float(np.clip(q[i], cfg.q_lower[i], cfg.q_upper[i]))
                    if not valid_state(q):
                        continue
                    if float(goal_distance(q)) <= float(cfg.target_radius_m):
                        for i in range(n):
                            state[i] = float(q[i])
                        return

                for _ in range(20000):
                    q = np.array([self._rng.uniform(cfg.q_lower[i], cfg.q_upper[i]) for i in range(n)], dtype=float)
                    if not valid_state(q):
                        continue
                    if float(goal_distance(q)) <= float(cfg.target_radius_m):
                        for i in range(n):
                            state[i] = float(q[i])
                        return
                # Fallback: sample any collision-free state (planner may still progress).
                for _ in range(20000):
                    q = np.array([self._rng.uniform(cfg.q_lower[i], cfg.q_upper[i]) for i in range(n)], dtype=float)
                    if not valid_state(q):
                        continue
                    for i in range(n):
                        state[i] = float(q[i])
                    return

        ss.setGoal(GoalRegion(ss.getSpaceInformation()))

        # If secondary objectives are enabled, switch to an optimizing planner.
        use_objective = bool(
            (cfg.redundancy_gain > 0.0 and cfg.redundancy_clearance_m > 0.0)
            or (cfg.posture_gain > 0.0 and (cfg.posture_curvature_weight > 0.0 or cfg.posture_magnitude_weight > 0.0))
        )
        if use_objective:
            class ClearancePostureObjective(ob.OptimizationObjective):
                def __init__(self, si_):
                    super().__init__(si_)

                def stateCost(self, state) -> ob.Cost:  # type: ignore[override]
                    q = np.array([state[i] for i in range(n)], dtype=float)
                    c = 0.0
                    if cfg.posture_gain > 0.0:
                        c += float(cfg.posture_gain) * _posture_cost(
                            q,
                            curvature_weight=cfg.posture_curvature_weight,
                            magnitude_weight=cfg.posture_magnitude_weight,
                        )
                    c += clearance_penalty(q)
                    return ob.Cost(float(c))

                def motionCost(self, s1, s2) -> ob.Cost:  # type: ignore[override]
                    q1 = np.array([s1[i] for i in range(n)], dtype=float)
                    q2 = np.array([s2[i] for i in range(n)], dtype=float)
                    # Base motion cost: joint-space length.
                    c = float(np.linalg.norm(q2 - q1))
                    # Add average state costs.
                    c += 0.5 * float(self.stateCost(s1).value()) + 0.5 * float(self.stateCost(s2).value())
                    return ob.Cost(float(c))

            obj = ClearancePostureObjective(ss.getSpaceInformation())
            ss.setOptimizationObjective(obj)
            try:
                ss.getProblemDefinition().setOptimizationObjective(obj)
            except Exception:
                pass
            ss.setPlanner(og.RRTstar(ss.getSpaceInformation()))
        else:
            ss.setPlanner(og.RRTConnect(ss.getSpaceInformation()))

        status = ss.solve(float(cfg.solve_seconds))
        if not status:
            print(f"Planning failed within {cfg.solve_seconds}s. Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(4)

        if not ss.haveSolutionPath():
            print(f"Planner reported success but no solution path is available. Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(4)

        # OMPL can return approximate solutions that do not satisfy the goal threshold.
        if (not cfg.allow_approximate) and (not ss.haveExactSolutionPath()):
            print("Planner returned an approximate solution (goal not reached within target.radius_m). Increase solve_seconds, relax target, or adjust planner settings.")
            print(f"Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(4)

        # Validate path segments at the configured motion-checking resolution.
        def path_is_valid(p: "object") -> bool:
            si = ss.getSpaceInformation()
            states = p.getStates()
            if not states:
                return False
            # Ensure all states are valid.
            for st in states:
                if not si.isValid(st):
                    return False
            # Ensure all motions between consecutive states are valid (no collision between waypoints).
            for i in range(len(states) - 1):
                if not si.checkMotion(states[i], states[i + 1]):
                    return False
            return True

        # Keep an unsimplified copy as a fallback in case simplification introduces invalid edges.
        path = ss.getSolutionPath()
        original_path = og.PathGeometric(path)

        if not path_is_valid(path):
            print("Planner returned a path but it failed segment validation; retry with different settings.")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(4)

        # Verify the last state satisfies the task-space goal threshold (defensive: ensures no approximate solution slips through).
        states_pre = path.getStates()
        if not states_pre:
            print("Empty solution path.")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(4)
        q_last = np.array([float(states_pre[-1][i]) for i in range(n)], dtype=float)
        d_last = float(goal_distance(q_last))
        if d_last > float(cfg.target_radius_m) + 1e-9:
            print(f"Solution end is not within target.radius_m: d={d_last:.4f} > {cfg.target_radius_m:.4f}")
            print(f"Scene: {cfg.scene_xml}")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(4)

        if cfg.simplify:
            ss.simplifySolution()
            path = ss.getSolutionPath()
            if not path_is_valid(path):
                print("Simplified path failed segment validation; falling back to unsimplified path.")
                path = original_path

        states = path.getStates()
        q_path = [[float(s[i]) for i in range(n)] for s in states]
        cfg.path_json.parent.mkdir(parents=True, exist_ok=True)
        cfg.path_json.write_text(json.dumps({"scene": str(cfg.scene_xml), "qpos_rad": q_path}, indent=2), encoding="utf-8")
        print(f"Wrote path: {cfg.path_json}")
        print(f"Scene: {cfg.scene_xml}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except BaseException as exc:  # noqa: BLE001
        # Avoid OMPL-Python shutdown crashes even on exceptions.
        print(f"Planning crashed: {exc}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(6)


if __name__ == "__main__":
    raise SystemExit(main())
