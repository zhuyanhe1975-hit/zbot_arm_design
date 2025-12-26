from __future__ import annotations

import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zbot_arm_design.mjcf.markers import inject_mocap_frame, inject_mocap_sphere_pool
from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


@dataclass(frozen=True)
class DemoConfig:
    zbot_scene_path: Path
    rotations: list[int]
    mount_name: str
    mount_pos: tuple[float, float, float]
    mount_euler_deg: tuple[float, float, float]
    q_start_deg: list[float]
    d_safe_m: float
    unbounded_joints: bool
    ik_max_iters: int
    ik_damping: float
    ik_step_scale: float
    ik_tol_m: float
    ik_dq_clamp_rad: float
    ik_line_search_scales: tuple[float, ...]
    segment_check_steps: int
    segment_check_rad_per_step: float
    strategy_try_direct: bool
    strategy_try_pre_approach: bool
    strategy_try_retreat_then_approach: bool
    num_targets: int
    surface_offset_m: float
    outward_retry_step_m: float
    outward_retry_count: int
    waypoints_per_target: int
    retreat_m: float
    approach_m: float
    target_site_size_m: float
    target_marker_rgba: str
    redundancy_clearance_m: float
    redundancy_gain: float
    redundancy_eps_rad: float
    redundancy_distmax_m: float
    posture_gain: float
    posture_curvature_weight: float
    posture_magnitude_weight: float
    targets: tuple[tuple[str, tuple[float, float, float]], ...]
    out_scene_xml: Path
    out_path_json: Path


def _t3(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def load_config(path: Path) -> DemoConfig:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    arm = data.get("arm", {})
    planner = data.get("planner", {})
    strategies = planner.get("strategies", {})
    mount = data["mount"]
    initial = data["initial"]
    demo = data.get("demo", {})
    ik = data.get("ik", {})
    red = data.get("redundancy", {})
    posture = data.get("posture", {})
    out = data.get("output", {})
    targets_in = data.get("targets", [])
    targets: list[tuple[str, tuple[float, float, float]]] = []
    for i, t in enumerate(targets_in):
        name = str(t.get("name", f"t{i:02d}"))
        pos = _t3(t["pos"])
        targets.append((name, pos))
    return DemoConfig(
        zbot_scene_path=Path(str(arm.get("scene_xml", "models/zbot/scene_8.xml"))),
        rotations=[int(x) for x in data["rotations"]],
        mount_name=str(mount.get("name", "waist")),
        mount_pos=_t3(mount["pos"]),
        mount_euler_deg=_t3(mount["euler_deg"]),
        q_start_deg=[float(x) for x in initial["qpos_degree"]],
        d_safe_m=float(data.get("safety", {}).get("d_safe_m", 0.02)),
        unbounded_joints=bool(planner.get("unbounded_joints", True)),
        ik_max_iters=int(ik.get("max_iters", 250)),
        ik_damping=float(ik.get("damping", 1e-3)),
        ik_step_scale=float(ik.get("step_scale", 0.6)),
        ik_tol_m=float(ik.get("tol_m", 0.002)),
        ik_dq_clamp_rad=float(ik.get("dq_clamp_rad", 0.6)),
        ik_line_search_scales=tuple(float(x) for x in ik.get("line_search_scales", [1.0, 0.5, 0.25])),
        segment_check_steps=int(planner.get("segment_check_steps", 60)),
        segment_check_rad_per_step=float(planner.get("segment_check_rad_per_step", 0.06)),
        strategy_try_direct=bool(strategies.get("try_direct", True)),
        strategy_try_pre_approach=bool(strategies.get("try_pre_approach", True)),
        strategy_try_retreat_then_approach=bool(strategies.get("try_retreat_then_approach", True)),
        num_targets=int(demo.get("num_targets", 12)),
        surface_offset_m=float(demo.get("surface_offset_m", 0.01)),
        outward_retry_step_m=float(demo.get("outward_retry_step_m", 0.02)),
        outward_retry_count=int(demo.get("outward_retry_count", 4)),
        waypoints_per_target=int(demo.get("waypoints_per_target", 18)),
        retreat_m=float(demo.get("retreat_m", 0.12)),
        approach_m=float(demo.get("approach_m", 0.14)),
        target_site_size_m=float(demo.get("target_site_size_m", 0.015)),
        target_marker_rgba=str(demo.get("target_marker_rgba", "1 0.8 0.1 0.9")),
        redundancy_clearance_m=float(red.get("clearance_m", 0.0)),
        redundancy_gain=float(red.get("gain", 0.0)),
        redundancy_eps_rad=float(red.get("finite_diff_eps_rad", 0.01)),
        redundancy_distmax_m=float(red.get("distmax_m", 0.6)),
        posture_gain=float(posture.get("gain", 0.0)),
        posture_curvature_weight=float(posture.get("curvature_weight", 1.0)),
        posture_magnitude_weight=float(posture.get("magnitude_weight", 0.0)),
        targets=tuple(targets),
        out_scene_xml=Path(str(out.get("scene_xml", "generated/demo_surface_targets_8_scene.xml"))),
        out_path_json=Path(str(out.get("path_json", "generated/demo_surface_targets_8_path.json"))),
    )


def _wrap_to_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _normalize_q(q_in: np.ndarray, *, unbounded: bool) -> np.ndarray:
    q = np.asarray(q_in, dtype=float).copy()
    if unbounded:
        return q
    for i in range(int(q.shape[0])):
        q[i] = _wrap_to_pi(float(q[i]))
    return q


def _parse_astronaut_collision_geoms(body_xml: Path) -> dict[str, dict[str, Any]]:
    """
    Return a dict keyed by geom name (e.g. torso_col) containing:
      - type: "sphere"|"capsule"
      - radius: float
      - pos: (sphere)
      - p1,p2: (capsule endpoints)
    """
    root = ET.fromstring(body_xml.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for geom in root.iter("geom"):
        name = geom.attrib.get("name", "")
        if not name.endswith("_col"):
            continue
        gtype = geom.attrib.get("type", "")
        if gtype == "sphere":
            pos = tuple(float(x) for x in geom.attrib["pos"].split())
            r = float(geom.attrib["size"].split()[0])
            out[name] = {"type": "sphere", "radius": r, "pos": np.array(pos, dtype=float)}
        elif gtype == "capsule":
            ft = tuple(float(x) for x in geom.attrib["fromto"].split())
            p1 = np.array(ft[0:3], dtype=float)
            p2 = np.array(ft[3:6], dtype=float)
            r = float(geom.attrib["size"].split()[0])
            out[name] = {"type": "capsule", "radius": r, "p1": p1, "p2": p2}
    return out


def _perp_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(u, dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    x = np.array([1.0, 0.0, 0.0], dtype=float)
    x = x - u * float(np.dot(u, x))
    if float(np.linalg.norm(x)) < 1e-8:
        x = np.array([0.0, 1.0, 0.0], dtype=float)
        x = x - u * float(np.dot(u, x))
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(u, x)
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    return x, y


def _collect_geoms(model: "object") -> tuple[list[int], list[int]]:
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


def _candidate_surface_points(geoms: dict[str, dict[str, Any]], *, offset: float) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """
    Returns list of (point, outward_dir, label).
    outward_dir is a unit vector that points away from the local geom surface.
    """
    pts: list[tuple[np.ndarray, np.ndarray, str]] = []
    torso = geoms.get("torso_col")
    if torso and torso["type"] == "capsule":
        p1 = np.asarray(torso["p1"], dtype=float)
        p2 = np.asarray(torso["p2"], dtype=float)
        r = float(torso["radius"])
        u = p2 - p1
        x, y = _perp_basis(u)  # roughly world x/y for torso

        # Bias candidates towards the astronaut's front (+Y) and right side (-X), since typical mounts are on the waist/shoulder.
        # theta=0 -> +Y (front); theta=-90 -> -X (right).
        thetas_deg = [-110, -90, -60, -30, 0, 30, 60, 90]
        heights = [(0.20, "low"), (0.45, "mid"), (0.70, "high"), (0.88, "top")]
        for t, zlab in heights:
            c = (1.0 - t) * p1 + t * p2
            for th in thetas_deg:
                rad = math.radians(float(th))
                d = math.sin(rad) * x + math.cos(rad) * y
                d = d / max(float(np.linalg.norm(d)), 1e-12)
                p = c + (r + offset) * d
                pts.append((p, d, f"torso_{zlab}_th{int(th):+d}"))

    head = geoms.get("head_col")
    if head and head["type"] == "sphere":
        c = np.asarray(head["pos"], dtype=float)
        r = float(head["radius"])
        for d, lab in (
            (np.array([0.0, 1.0, 0.0]), "front"),
            (np.array([-1.0, 0.0, 0.0]), "right"),
            (np.array([0.0, 0.0, 1.0]), "top"),
        ):
            d = d / max(float(np.linalg.norm(d)), 1e-12)
            pts.append((c + (r + offset) * d, d, f"head_{lab}"))

    # Limbs: take midpoints and offset away from torso centerline.
    torso_mid = np.array([0.0, 0.0, 1.25], dtype=float)
    for key in (
        "upperarm_L_col",
        "upperarm_R_col",
        "forearm_L_col",
        "forearm_R_col",
        "upperleg_L_col",
        "upperleg_R_col",
    ):
        g = geoms.get(key)
        if not g or g["type"] != "capsule":
            continue
        p1 = np.asarray(g["p1"], dtype=float)
        p2 = np.asarray(g["p2"], dtype=float)
        r = float(g["radius"])
        c = 0.5 * (p1 + p2)
        u = p2 - p1
        x, y = _perp_basis(u)
        away = c - torso_mid
        away = away - u * (float(np.dot(away, u)) / max(float(np.dot(u, u)), 1e-12))
        if float(np.linalg.norm(away)) < 1e-6:
            away = x
        away = away / max(float(np.linalg.norm(away)), 1e-12)
        # Ensure away is in the span of (x,y).
        away = (float(np.dot(away, x)) * x + float(np.dot(away, y)) * y)
        if float(np.linalg.norm(away)) < 1e-6:
            away = x
        away = away / max(float(np.linalg.norm(away)), 1e-12)
        pts.append((c + (r + offset) * away, away, f"{key}_side"))

    # Return in a stable order.
    pts.sort(key=lambda t: t[2])
    return pts


def main() -> int:
    ap = argparse.ArgumentParser(description="Demo: 8-module arm visits 12 near-surface human targets with collision-checked Cartesian IK.")
    ap.add_argument("--config", default="configs/demo_surface_targets_8.json")
    ap.add_argument(
        "--autogen-targets",
        action="store_true",
        help="Ignore config.targets and auto-generate near-surface targets (prints the candidate list).",
    )
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    cfg.out_scene_xml.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_path_json.parent.mkdir(parents=True, exist_ok=True)

    # Generate inflated human collision body (planning geometry).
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

    # Assemble arm + human scene.
    generate_astronaut_arm_task_scene(
        zbot_scene_path=cfg.zbot_scene_path,
        human_config_path=Path("models/human/astronaut_default.json"),
        human_body_path=Path("generated/astronaut_body_planning.xml"),
        rotations=cfg.rotations,
        out_path=cfg.out_scene_xml,
        mount=cfg.mount_name,
        mount_pos_override=cfg.mount_pos,
        arm_base_euler=f"{cfg.mount_euler_deg[0]} {cfg.mount_euler_deg[1]} {cfg.mount_euler_deg[2]}",
    )
    inject_mocap_frame(cfg.out_scene_xml, body_name="ee_mocap_frame", length=0.10, radius=0.006)
    # Visualize targets without baking coordinates into MJCF: add a pool of mocap spheres and set their positions at runtime.
    inject_mocap_sphere_pool(
        cfg.out_scene_xml,
        prefix="demo_target",
        count=max(1, int(cfg.num_targets)),
        radius=float(cfg.target_site_size_m),
        rgba=str(cfg.target_marker_rgba),
    )

    # Targets come from config.targets (editable). Optionally auto-generate near-surface candidates.
    targets_src: list[tuple[str, tuple[float, float, float]]]
    if bool(args.autogen_targets) or (not cfg.targets):
        geoms = _parse_astronaut_collision_geoms(Path("generated/astronaut_body_planning.xml"))
        candidates = _candidate_surface_points(geoms, offset=float(cfg.surface_offset_m))
        targets_src = [(label, (float(p[0]), float(p[1]), float(p[2]))) for (p, _out, label) in candidates]
        print("Auto-generated candidates (edit config.targets to use a custom list):")
        for i, (name, pos) in enumerate(targets_src[: int(cfg.num_targets)]):
            print(f"  - {i:02d} {name}: {list(pos)}")
    else:
        targets_src = [(name, pos) for (name, pos) in cfg.targets]

    import mujoco  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(cfg.out_scene_xml))
    data = mujoco.MjData(model)
    geom_contype = np.asarray(model.geom_contype, dtype=int)
    arm_geoms, human_geoms = _collect_geoms(model)

    # Arm DoFs from joints named j_ma_mb_<i>.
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

    # Use the last ee_site_<i> as end-effector site.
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

    # Target marker mocap ids (demo_target000, demo_target001, ...).
    target_mocap_ids: list[int] = []
    for bid in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if not name or not name.startswith("demo_target"):
            continue
        mid = int(model.body_mocapid[bid])
        if mid >= 0:
            target_mocap_ids.append(mid)
    target_mocap_ids.sort()

    def set_q(q: np.ndarray) -> None:
        for adr, v in zip(qpos_adrs, q, strict=True):
            data.qpos[adr] = float(v)

    def get_q() -> np.ndarray:
        return np.array([float(data.qpos[adr]) for adr in qpos_adrs], dtype=float)

    q = np.array([math.radians(x) for x in cfg.q_start_deg], dtype=float)
    if q.shape[0] != nj:
        raise SystemExit(f"initial.qpos_degree must have length {nj} (got {q.shape[0]})")
    q = _normalize_q(q, unbounded=cfg.unbounded_joints)
    set_q(q)
    mujoco.mj_forward(model, data)
    if int(data.ncon) != 0:
        print("WARNING: start state is in collision (inflated human d_safe). Demo will still attempt to plan targets.")

    def place_target_markers(pts: list[np.ndarray]) -> None:
        if not target_mocap_ids:
            return
        far = np.array([0.0, 0.0, -10.0], dtype=float)
        for mid in target_mocap_ids:
            data.mocap_pos[mid] = far
        for k, p in enumerate(pts[: len(target_mocap_ids)]):
            data.mocap_pos[target_mocap_ids[k]] = np.asarray(p, dtype=float)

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

    def collision_free() -> bool:
        mujoco.mj_forward(model, data)
        return not arm_human_in_contact()

    def segment_collision_free(q0: np.ndarray, q1: np.ndarray, steps: int) -> bool:
        for k in range(steps):
            t = k / float(max(steps - 1, 1))
            qq = (1.0 - t) * q0 + t * q1
            set_q(qq)
            mujoco.mj_forward(model, data)
            if arm_human_in_contact():
                return False
        return True

    def solve_ik_position(des_pos: np.ndarray, *, waypoint_tol: float) -> tuple[np.ndarray, bool]:
        q_local = get_q().copy()
        best_q = q_local.copy()
        best_cost = float("inf")
        for _ in range(int(cfg.ik_max_iters)):
            ee_pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
            pos_err = ee_pos - des_pos
            err_norm = float(np.linalg.norm(pos_err))
            if err_norm < best_cost:
                best_cost = err_norm
                best_q = q_local.copy()
            if err_norm <= float(waypoint_tol):
                return q_local, True

            jacp = np.zeros((3, model.nv), dtype=float)
            jacr = np.zeros((3, model.nv), dtype=float)
            mujoco.mj_jacSite(model, data, jacp, jacr, int(ee_site_id))
            Jp = jacp[:, dof_adrs]
            A = Jp.T @ Jp + (float(cfg.ik_damping) ** 2) * np.eye(nj)
            b = Jp.T @ pos_err
            dq_task = np.linalg.solve(A, b)
            dq = dq_task

            # Optional redundancy resolution in the nullspace of Jp: keep clearance from human + smooth posture.
            if (cfg.redundancy_gain > 0.0 and cfg.redundancy_clearance_m > 0.0 and arm_geoms and human_geoms) or cfg.posture_gain > 0.0:
                Jpinv = np.linalg.solve(A, Jp.T)  # (nj,3)
                P = np.eye(nj) - Jpinv @ Jp

                if cfg.redundancy_gain > 0.0 and cfg.redundancy_clearance_m > 0.0 and arm_geoms and human_geoms:
                    dmin, pair = _closest_arm_human_distance(
                        model=model,
                        data=data,
                        arm_geoms=arm_geoms,
                        human_geoms=human_geoms,
                        distmax=float(cfg.redundancy_distmax_m),
                    )
                    margin = float(cfg.redundancy_clearance_m) - float(dmin)
                    if pair is not None and margin > 0.0:
                        ga, gh = pair
                        eps = max(1e-4, min(0.1, float(cfg.redundancy_eps_rad)))
                        grad = np.zeros(nj, dtype=float)
                        q_base = q_local.copy()
                        for j in range(nj):
                            q_p = q_base.copy()
                            q_m = q_base.copy()
                            q_p[j] = float(q_p[j] + eps)
                            q_m[j] = float(q_m[j] - eps)
                            q_p = _normalize_q(q_p, unbounded=cfg.unbounded_joints)
                            q_m = _normalize_q(q_m, unbounded=cfg.unbounded_joints)
                            set_q(q_p)
                            mujoco.mj_forward(model, data)
                            d_p = float(mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(cfg.redundancy_distmax_m), None))
                            set_q(q_m)
                            mujoco.mj_forward(model, data)
                            d_m = float(mujoco.mj_geomDistance(model, data, int(ga), int(gh), float(cfg.redundancy_distmax_m), None))
                            grad[j] = (d_p - d_m) / (2.0 * eps)
                        set_q(q_base)
                        mujoco.mj_forward(model, data)
                        g = P @ grad
                        gn = float(np.linalg.norm(g))
                        if gn > 1e-12:
                            g = g / gn
                        # Update rule is q <- q - dq; subtracting (-g) makes q move in +g direction (increase distance).
                        dq = dq - float(cfg.redundancy_gain) * float(margin) * g

                if cfg.posture_gain > 0.0:
                    grad_post = _posture_gradient(
                        q_local,
                        curvature_weight=float(cfg.posture_curvature_weight),
                        magnitude_weight=float(cfg.posture_magnitude_weight),
                    )
                    gp = P @ grad_post
                    gpn = float(np.linalg.norm(gp))
                    if gpn > 1e-12:
                        gp = gp / gpn
                        # Add gradient term so q <- q - dq descends posture cost.
                        dq = dq + float(cfg.posture_gain) * gp

            dq = np.clip(dq, -float(cfg.ik_dq_clamp_rad), float(cfg.ik_dq_clamp_rad))

            # Simple backtracking line search (position-only).
            q_base = q_local.copy()
            best_step_cost = err_norm
            best_step_q = q_base.copy()
            for s in cfg.ik_line_search_scales:
                alpha = float(cfg.ik_step_scale) * float(s)
                q_try = _normalize_q(q_base - alpha * dq, unbounded=cfg.unbounded_joints)
                set_q(q_try)
                mujoco.mj_forward(model, data)
                ee_pos_try = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
                err_try = float(np.linalg.norm(ee_pos_try - des_pos))
                if err_try < best_step_cost - 1e-9:
                    best_step_cost = err_try
                    best_step_q = q_try.copy()
            q_local = best_step_q
            set_q(q_local)
            mujoco.mj_forward(model, data)
        set_q(best_q)
        mujoco.mj_forward(model, data)
        return best_q, False

    def plan_to_target(target_pos: np.ndarray, *, num_waypoints: int) -> list[np.ndarray] | None:
        mujoco.mj_forward(model, data)
        start_pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
        q_prev = get_q().copy()
        torso_mid = np.array([0.0, 0.0, 1.25], dtype=float)

        def run_waypoints(pts: list[np.ndarray]) -> list[np.ndarray] | None:
            nonlocal q_prev
            q_path: list[np.ndarray] = []
            total = sum(float(np.linalg.norm(pts[i] - pts[i - 1])) for i in range(1, len(pts)))
            spacing = total / float(max(len(pts) - 1, 1))
            waypoint_tol = min(float(cfg.ik_tol_m), max(1e-4, 0.25 * spacing))
            for des_pos in pts:
                q_next, ok = solve_ik_position(des_pos, waypoint_tol=waypoint_tol)
                if not ok:
                    return None
                if not collision_free():
                    return None
                dq_norm = float(np.linalg.norm(q_next - q_prev))
                steps = max(int(cfg.segment_check_steps), int(math.ceil(dq_norm / max(1e-6, float(cfg.segment_check_rad_per_step)))))
                if not segment_collision_free(q_prev, q_next, steps=steps):
                    return None
                q_path.append(q_next.copy())
                q_prev = q_next.copy()
            return q_path

        def interp(a: np.ndarray, b: np.ndarray, n: int) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            for i in range(1, n + 1):
                t = i / float(n)
                out.append(((1.0 - t) * a + t * b).copy())
            return out

        if cfg.strategy_try_direct:
            # Strategy A: direct (fastest, sometimes intersects inflated body).
            nA = max(6, int(num_waypoints))
            ptsA = interp(start_pos, target_pos, nA)
            saved_q = get_q().copy()
            saved_prev = q_prev.copy()
            outA = run_waypoints(ptsA)
            if outA is not None:
                return outA
            set_q(saved_q)
            mujoco.mj_forward(model, data)
            q_prev = saved_prev

        # Strategy B: via a pre-approach point outside the surface.
        app = target_pos - torso_mid
        if float(np.linalg.norm(app)) < 1e-8:
            app = np.array([0.0, 1.0, 0.0], dtype=float)
        app = app / max(float(np.linalg.norm(app)), 1e-12)
        pre_pos = target_pos + float(cfg.approach_m) * app
        if cfg.strategy_try_pre_approach:
            nB1 = max(4, int(num_waypoints // 2))
            nB2 = max(4, int(num_waypoints) - nB1)
            ptsB = interp(start_pos, pre_pos, nB1) + interp(pre_pos, target_pos, nB2)
            saved_q = get_q().copy()
            saved_prev = q_prev.copy()
            outB = run_waypoints(ptsB)
            if outB is not None:
                return outB
            set_q(saved_q)
            mujoco.mj_forward(model, data)
            q_prev = saved_prev

        if cfg.strategy_try_retreat_then_approach:
            # Strategy C: retreat towards +Y (front), then pre-approach, then target.
            retreat_pos = start_pos + float(cfg.retreat_m) * np.array([0.0, 1.0, 0.0], dtype=float)
            nC1 = max(3, int(num_waypoints // 3))
            nC2 = max(3, int(num_waypoints // 3))
            nC3 = max(3, int(num_waypoints) - nC1 - nC2)
            ptsC = interp(start_pos, retreat_pos, nC1) + interp(retreat_pos, pre_pos, nC2) + interp(pre_pos, target_pos, nC3)
            saved_q = get_q().copy()
            saved_prev = q_prev.copy()
            outC = run_waypoints(ptsC)
            if outC is not None:
                return outC
            set_q(saved_q)
            mujoco.mj_forward(model, data)
            q_prev = saved_prev

        return None

    labels: list[str] = []
    targets: list[np.ndarray] = []
    for i, (name, pos) in enumerate(targets_src[: int(cfg.num_targets)]):
        labels.append(str(name))
        targets.append(np.asarray(pos, dtype=float))
        print(f"target[{i:02d}] {name}: pos={[float(x) for x in pos]}")
    if len(targets) < int(cfg.num_targets):
        raise SystemExit(f"Need at least demo.num_targets={cfg.num_targets} targets, got {len(targets)}.")

    place_target_markers(targets)
    mujoco.mj_forward(model, data)

    global_path: list[np.ndarray] = [get_q().copy()]
    t0 = time.perf_counter()
    for i, tgt in enumerate(targets):
        q_saved = get_q().copy()
        seg = plan_to_target(tgt, num_waypoints=int(cfg.waypoints_per_target))
        if seg is None:
            set_q(q_saved)
            mujoco.mj_forward(model, data)
            raise SystemExit(f"Failed to plan a collision-free path to target[{i:02d}] {labels[i]}")
        global_path.extend([q.copy() for q in seg])

    # Write path JSON in the format expected by play_path_mujoco.py.
    payload = {
        "scene": str(cfg.out_scene_xml),
        "qpos_rad": [[float(x) for x in q] for q in global_path],
        "meta": {
            "labels": labels,
            "targets_xyz": [[float(x) for x in p] for p in targets],
            "target_marker_prefix": "demo_target",
            "d_safe_m": float(cfg.d_safe_m),
            "unbounded_joints": bool(cfg.unbounded_joints),
        },
    }
    cfg.out_path_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    dt = time.perf_counter() - t0
    print(f"Wrote scene: {cfg.out_scene_xml}")
    print(f"Wrote path : {cfg.out_path_json} (waypoints={len(global_path)})")
    print(f"Planning time: {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
