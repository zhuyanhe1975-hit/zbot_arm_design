from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np
import xml.etree.ElementTree as ET

from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene
from zbot_arm_design.mjcf.markers import inject_mocap_frame, inject_target_frame


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _write_ppm(path: Path, rgb: "object") -> None:
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"Expected RGB image, got {arr.shape}")
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + arr.tobytes())


def _quat_from_rotmat(R: np.ndarray) -> tuple[float, float, float, float]:
    # Return (w,x,y,z) from 3x3.
    xx, xy, xz = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    yx, yy, yz = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    zx, zy, zz = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    tr = xx + yy + zz
    if tr > 0:
        S = (tr + 1.0) ** 0.5 * 2.0
        qw = 0.25 * S
        qx = (zy - yz) / S
        qy = (xz - zx) / S
        qz = (yx - xy) / S
    elif (xx > yy) and (xx > zz):
        S = (1.0 + xx - yy - zz) ** 0.5 * 2.0
        qw = (zy - yz) / S
        qx = 0.25 * S
        qy = (xy + yx) / S
        qz = (xz + zx) / S
    elif yy > zz:
        S = (1.0 + yy - xx - zz) ** 0.5 * 2.0
        qw = (xz - zx) / S
        qx = (xy + yx) / S
        qy = 0.25 * S
        qz = (yz + zy) / S
    else:
        S = (1.0 + zz - xx - yy) ** 0.5 * 2.0
        qw = (yx - xy) / S
        qx = (xz + zx) / S
        qy = (yz + zy) / S
        qz = 0.25 * S
    return (float(qw), float(qx), float(qy), float(qz))


def _parse_rotations(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [int(p) for p in parts]


def _load_json(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _t3(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _t3i(v) -> tuple[int, int, int]:
    return (int(v[0]), int(v[1]), int(v[2]))


def _euler_deg_to_axes(euler_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """
    Convert an (x,y,z) Euler rotation in degrees to (xaxis, zaxis).

    Convention used here is intrinsic rotations about X then Y then Z, matching the common MJCF `euler="x y z"` usage.
    """
    rx, ry, rz = (math.radians(float(euler_deg[0])), math.radians(float(euler_deg[1])), math.radians(float(euler_deg[2])))

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    # R = Rz * Ry * Rx applied to basis vectors.
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx

    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx

    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    xaxis = (r00, r10, r20)
    zaxis = (r02, r12, r22)
    return xaxis, zaxis


def _rotmat_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """
    Convert rotation matrix to intrinsic XYZ euler (radians), matching MJCF `euler="x y z"`.
    """
    # For R = Rz*Ry*Rx, we have:
    # sy = -r20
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
        # Gimbal lock: ry ~= +-90deg; choose rz=0 and solve rx from other terms.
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


def _inject_target_site(xml_path: Path, *, name: str, pos: tuple[float, float, float], xaxis: tuple[float, float, float], zaxis: tuple[float, float, float]) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    x = np.asarray(xaxis, dtype=float)
    z = np.asarray(zaxis, dtype=float)
    if np.linalg.norm(z) < 1e-9:
        z = np.array([0.0, 0.0, 1.0])
    z = z / np.linalg.norm(z)
    # Make x orthogonal to z
    x = x - z * float(np.dot(x, z))
    if np.linalg.norm(x) < 1e-9:
        # Pick any axis orthogonal to z
        ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = ref - z * float(np.dot(ref, z))
    x = x / np.linalg.norm(x)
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


def _set_arm_qpos(data: "object", qpos_adrs: list[int], q: list[float]) -> None:
    for adr, v in zip(qpos_adrs, q, strict=True):
        data.qpos[adr] = float(v)


def _collision_free(model: "object", data: "object") -> bool:
    import mujoco  # type: ignore

    mujoco.mj_forward(model, data)
    return int(data.ncon) == 0


def _interp_path_collision_free(
    *,
    model: "object",
    data: "object",
    qpos_adrs: list[int],
    q0: list[float],
    q1: list[float],
    steps: int,
) -> bool:
    import mujoco  # type: ignore

    for i in range(steps):
        t = _smoothstep(i / float(max(steps - 1, 1)))
        q = [(1.0 - t) * a + t * b for a, b in zip(q0, q1, strict=True)]
        _set_arm_qpos(data, qpos_adrs, q)
        mujoco.mj_forward(model, data)
        if int(data.ncon) > 0:
            return False
    return True


def _find_reaching_qpos(
    *,
    model: "object",
    data: "object",
    qpos_adrs: list[int],
    joint_ranges: list[tuple[float, float] | None],
    ee_site_id: int,
    target_site_id: int,
    q_start: list[float],
    seed: int,
    range_rad: float,
    radius: float,
    mask6: tuple[int, int, int, int, int, int],
    orientation_scale_m_per_rad: float,
    samples: int,
    max_attempts_factor: int,
) -> tuple[list[float], float, int, int]:
    import mujoco  # type: ignore

    rng = np.random.default_rng(seed)
    best_q: list[float] = list(q_start)
    valid = 0
    attempted = 0
    rejected = 0
    max_attempts = max(1, samples) * max(1, max_attempts_factor)

    def score_current() -> tuple[float, float]:
        ee = np.asarray(data.site_xpos[ee_site_id], dtype=float)
        target_pos = np.asarray(data.site_xpos[target_site_id], dtype=float)
        dx = ee - target_pos
        pos_err = np.array([dx[0], dx[1], dx[2]], dtype=float)

        ee_R = np.asarray(data.site_xmat[ee_site_id], dtype=float).reshape(3, 3)
        tgt_R = np.asarray(data.site_xmat[target_site_id], dtype=float).reshape(3, 3)
        r_world = _so3_log_world(tgt_R, ee_R)
        ori_err_m = orientation_scale_m_per_rad * np.asarray(r_world, dtype=float)

        m = np.array(mask6, dtype=float)
        err6 = np.array([pos_err[0], pos_err[1], pos_err[2], ori_err_m[0], ori_err_m[1], ori_err_m[2]], dtype=float)
        task_d = float(np.linalg.norm(err6 * m))

        q = np.array([float(data.qpos[adr]) for adr in qpos_adrs], dtype=float)
        q0 = np.array(q_start, dtype=float)
        joint_d = float(np.linalg.norm(q - q0))
        return task_d, joint_d

    _set_arm_qpos(data, qpos_adrs, best_q)
    mujoco.mj_forward(model, data)
    if int(data.ncon) > 0:
        best_task = float("inf")
        best_joint = float("inf")
    else:
        best_task, best_joint = score_current()

    while valid < samples and attempted < max_attempts:
        attempted += 1
        for idx, adr in enumerate(qpos_adrs):
            r = joint_ranges[idx]
            if r is None:
                data.qpos[adr] = float(rng.uniform(-range_rad, range_rad))
            else:
                lo, hi = r
                data.qpos[adr] = float(rng.uniform(lo, hi))
        mujoco.mj_forward(model, data)
        if int(data.ncon) > 0:
            rejected += 1
            continue
        valid += 1
        task_d, joint_d = score_current()

        # Prefer better task score; tie-break by smaller joint motion w.r.t q_start.
        if (task_d + 1e-12) < best_task or (abs(task_d - best_task) <= 1e-12 and joint_d < best_joint - 1e-12):
            best_task = task_d
            best_joint = joint_d
            best_q = [float(data.qpos[adr]) for adr in qpos_adrs]

        if task_d <= radius:
            break
    return best_q, best_task, attempted, rejected


def main() -> int:
    ap = argparse.ArgumentParser(description="Animate the arm moving to reach the chest-front handoff target.")
    ap.add_argument("--config", help="JSON config file (see configs/reach_handoff_example.json).")
    ap.add_argument("--rotations", help="Comma-separated 5 rotations (overrides config).")
    ap.add_argument("--mount", help="Mount key suffix: back/waist/right_shoulder (overrides config).")
    ap.add_argument("--mount-pos", help="Override mount position x,y,z (m).")
    ap.add_argument("--arm-base-euler", help="Arm base euler 'r p y' (deg).")
    ap.add_argument("--target-pos", help="Override target pos x,y,z (m).")
    ap.add_argument("--target-xaxis", help="Override target xaxis x,y,z.")
    ap.add_argument("--target-zaxis", help="Override target zaxis x,y,z.")
    ap.add_argument("--target-euler-deg", help="Override target euler x,y,z (deg). If set, xaxis/zaxis are derived from it.")
    ap.add_argument("--handoff-site", help="Target site name (default: handoff_target).")
    ap.add_argument("--radius", type=float, help="Success radius (m).")
    ap.add_argument("--seed", type=int, help="RNG seed.")
    ap.add_argument("--range-rad", type=float, help="Uniform sampling range [-r, r] (rad) when ignoring joint ranges.")
    ap.add_argument("--ignore-joint-ranges", action="store_true", help="Ignore MJCF joint ranges for sampling/search.")
    ap.add_argument("--search-valid-samples", type=int, help="Collision-free samples for target search.")
    ap.add_argument("--search-max-attempts-factor", type=int, help="Max attempts factor.")
    ap.add_argument("--segment-seconds", type=float, help="Seconds per segment.")
    ap.add_argument("--out-scene", help="Output combined scene MJCF path.")
    ap.add_argument("--out-frames", help="If rendering offscreen, output dir.")
    ap.add_argument("--offscreen", action="store_true", help="Render offscreen frames (PPM) instead of opening viewer.")
    ap.add_argument("--egl", action="store_true", help="Set MUJOCO_GL=egl before importing mujoco.")
    ap.add_argument("--width", type=int, help="Offscreen render width.")
    ap.add_argument("--height", type=int, help="Offscreen render height.")
    args = ap.parse_args()

    cfg: dict = {}
    if args.config:
        cfg = _load_json(Path(args.config))

    def cfg_get(path: tuple[str, ...], default):
        cur = cfg
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    rotations = args.rotations
    if rotations is None:
        rlist = cfg_get(("rotations",), None)
        if rlist is not None:
            rotations = ",".join(str(int(x)) for x in rlist)
    if rotations is None:
        raise SystemExit("--rotations is required (or provide it in --config)")

    mount = args.mount or cfg_get(("mount", "name"), "waist")
    mount_pos = _t3(cfg_get(("mount", "pos"), [-0.2, 0.1, 1.05]))
    if args.mount_pos:
        mount_pos = _t3(args.mount_pos.split(","))

    base_euler = args.arm_base_euler or " ".join(str(x) for x in cfg_get(("mount", "euler_deg"), [-90, 0, 60]))

    target_name = args.handoff_site or cfg_get(("target", "name"), "handoff_target")
    target_pos = _t3(cfg_get(("target", "pos"), [0.0, 0.2, 1.2]))
    if args.target_pos:
        target_pos = _t3(args.target_pos.split(","))
    euler = cfg_get(("target", "euler_deg"), None)
    if args.target_euler_deg:
        euler = [float(x) for x in args.target_euler_deg.split(",")]
    if euler is not None:
        target_xaxis, target_zaxis = _euler_deg_to_axes(_t3(euler))
    else:
        target_xaxis = _t3(cfg_get(("target", "xaxis"), [1.0, 0.0, 0.0]))
        if args.target_xaxis:
            target_xaxis = _t3(args.target_xaxis.split(","))
        target_zaxis = _t3(cfg_get(("target", "zaxis"), [0.0, 0.0, 1.0]))
        if args.target_zaxis:
            target_zaxis = _t3(args.target_zaxis.split(","))

    radius = float(args.radius if args.radius is not None else cfg_get(("animation", "radius_m"), 0.15))
    segment_seconds = float(args.segment_seconds if args.segment_seconds is not None else cfg_get(("animation", "segment_seconds"), 2.5))

    mask6_list = cfg_get(("target", "mask6"), [1, 1, 1, 0, 0, 0])
    if not isinstance(mask6_list, list) or len(mask6_list) != 6:
        raise SystemExit("target.mask6 must be a list of 6 numbers, e.g. [1,1,1,0,0,0]")
    mask6 = tuple(int(x) for x in mask6_list)
    orientation_scale = float(cfg_get(("target", "orientation_scale_m_per_rad"), 0.2))

    seed = int(args.seed if args.seed is not None else cfg_get(("search", "seed"), 0))
    range_rad = float(args.range_rad if args.range_rad is not None else cfg_get(("search", "range_rad"), math.pi))
    search_valid_samples = int(args.search_valid_samples if args.search_valid_samples is not None else cfg_get(("search", "valid_samples"), 4000))
    search_max_attempts_factor = int(
        args.search_max_attempts_factor if args.search_max_attempts_factor is not None else cfg_get(("search", "max_attempts_factor"), 300)
    )
    ignore_joint_ranges = bool(args.ignore_joint_ranges or cfg_get(("search", "ignore_joint_ranges"), False))

    out_scene = Path(args.out_scene or cfg_get(("output", "scene_xml"), "generated/reach_handoff_scene.xml"))
    out_frames = args.out_frames or cfg_get(("output", "offscreen_frames_dir"), "generated/reach_handoff_frames")
    width = int(args.width if args.width is not None else cfg_get(("output", "width"), 640))
    height = int(args.height if args.height is not None else cfg_get(("output", "height"), 480))

    offscreen = bool(args.offscreen or cfg_get(("output", "offscreen"), False))
    egl = bool(args.egl or cfg_get(("output", "egl"), False))

    if egl and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    out_scene.parent.mkdir(parents=True, exist_ok=True)

    generate_astronaut_arm_task_scene(
        zbot_scene_path=Path("models/zbot/scene.xml"),
        human_config_path=Path("models/human/astronaut_default.json"),
        human_body_path=Path("models/human/astronaut_body.xml"),
        rotations=_parse_rotations(rotations),
        out_path=out_scene,
        mount=mount,
        mount_pos_override=mount_pos,
        arm_base_euler=base_euler,
    )
    _inject_target_site(out_scene, name=target_name, pos=target_pos, xaxis=target_xaxis, zaxis=target_zaxis)
    inject_target_frame(out_scene, body_name=f"{target_name}_frame", pos=target_pos, xaxis=target_xaxis, zaxis=target_zaxis, length=0.10, radius=0.006)
    inject_mocap_frame(out_scene, body_name="ee_mocap_frame", length=0.10, radius=0.006)

    import mujoco  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(out_scene))
    data = mujoco.MjData(model)

    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site_5")
    tgt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, target_name)
    if ee_id < 0 or tgt_id < 0:
        raise SystemExit("Missing ee_site_5 or handoff target site in scene")

    ee_mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee_mocap_frame")
    ee_mocap_id = int(model.body_mocapid[ee_mocap_body_id]) if ee_mocap_body_id >= 0 else -1

    def sync_ee_marker() -> None:
        if int(ee_id) < 0 or ee_mocap_id < 0:
            return
        pos = np.asarray(data.site_xpos[int(ee_id)], dtype=float)
        R = np.asarray(data.site_xmat[int(ee_id)], dtype=float).reshape(3, 3)
        qw, qx, qy, qz = _quat_from_rotmat(R)
        data.mocap_pos[ee_mocap_id] = pos
        data.mocap_quat[ee_mocap_id] = np.array([qw, qx, qy, qz], dtype=float)

    qpos_adrs: list[int] = []
    joint_ranges: list[tuple[float, float] | None] = []
    for i in range(6):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_ma_mb_{i}")
        if jid < 0:
            raise SystemExit(f"Missing joint j_ma_mb_{i}")
        adr = int(model.jnt_qposadr[jid])
        qpos_adrs.append(adr)
        if ignore_joint_ranges:
            joint_ranges.append(None)
        else:
            lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                joint_ranges.append((lo, hi))
            else:
                joint_ranges.append(None)

    mujoco.mj_forward(model, data)

    q_start_cfg = cfg_get(("initial", "qpos_degree"), None)
    if q_start_cfg is not None:
        q_start = [math.radians(float(x)) for x in q_start_cfg]
        if len(q_start) != len(qpos_adrs):
            raise SystemExit(f"initial.qpos_degree must have length {len(qpos_adrs)} (got {len(q_start)})")
    else:
        q_start = [0.0 for _ in qpos_adrs]

    _set_arm_qpos(data, qpos_adrs, q_start)
    mujoco.mj_forward(model, data)
    sync_ee_marker()
    mujoco.mj_forward(model, data)
    if int(data.ncon) > 0:
        # Try to find a nearby collision-free start by small perturbations; otherwise fall back to zeros.
        rng = np.random.default_rng(seed + 999)
        found = False
        for _ in range(200):
            q_try = [q_start[i] + float(rng.normal(0.0, 0.15)) for i in range(len(q_start))]
            _set_arm_qpos(data, qpos_adrs, q_try)
            mujoco.mj_forward(model, data)
            sync_ee_marker()
            mujoco.mj_forward(model, data)
            if int(data.ncon) == 0:
                q_start = q_try
                found = True
                break
        if not found:
            q_start = [0.0 for _ in qpos_adrs]
            _set_arm_qpos(data, qpos_adrs, q_start)
            mujoco.mj_forward(model, data)
            sync_ee_marker()
            mujoco.mj_forward(model, data)

    # If we already satisfy the target at start, don't move.
    def task_distance_current() -> float:
        ee = np.asarray(data.site_xpos[int(ee_id)], dtype=float)
        tgt = np.asarray(data.site_xpos[int(tgt_id)], dtype=float)
        dx = ee - tgt
        pos_err = np.array([dx[0], dx[1], dx[2]], dtype=float)

        ee_R = np.asarray(data.site_xmat[int(ee_id)], dtype=float).reshape(3, 3)
        tgt_R = np.asarray(data.site_xmat[int(tgt_id)], dtype=float).reshape(3, 3)
        r_world = _so3_log_world(tgt_R, ee_R)
        ori_err_m = orientation_scale * np.asarray(r_world, dtype=float)

        m = np.array(mask6, dtype=float)
        err6 = np.array([pos_err[0], pos_err[1], pos_err[2], ori_err_m[0], ori_err_m[1], ori_err_m[2]], dtype=float)
        return float(np.linalg.norm(err6 * m))

    mujoco.mj_forward(model, data)
    sync_ee_marker()
    mujoco.mj_forward(model, data)
    start_d = task_distance_current() if int(data.ncon) == 0 else float("inf")

    if start_d <= radius:
        q_goal = list(q_start)
        best_d = start_d
        attempted = 0
        rejected = 0
    else:
        q_goal, best_d, attempted, rejected = _find_reaching_qpos(
            model=model,
            data=data,
            qpos_adrs=qpos_adrs,
            joint_ranges=joint_ranges,
            ee_site_id=int(ee_id),
            target_site_id=int(tgt_id),
            q_start=q_start,
            seed=seed,
            range_rad=range_rad,
            radius=radius,
            mask6=mask6,  # type: ignore[arg-type]
            orientation_scale_m_per_rad=orientation_scale,
            samples=search_valid_samples,
            max_attempts_factor=search_max_attempts_factor,
        )

    steps = max(10, int(segment_seconds / float(model.opt.timestep)))
    ok_direct = _interp_path_collision_free(model=model, data=data, qpos_adrs=qpos_adrs, q0=q_start, q1=q_goal, steps=max(30, steps // 2))

    q_mid: list[float] | None = None
    if not ok_direct:
        # Try to find a collision-free intermediate configuration.
        rng = np.random.default_rng(args.seed + 123)
        for _ in range(200):
            q_try = []
            for r in joint_ranges:
                if r is None:
                    q_try.append(float(rng.uniform(-args.range_rad, args.range_rad)))
                else:
                    lo, hi = r
                    q_try.append(float(rng.uniform(lo, hi)))
            _set_arm_qpos(data, qpos_adrs, q_try)
            mujoco.mj_forward(model, data)
            if int(data.ncon) > 0:
                continue
            if _interp_path_collision_free(model=model, data=data, qpos_adrs=qpos_adrs, q0=q_start, q1=q_try, steps=40) and _interp_path_collision_free(
                model=model, data=data, qpos_adrs=qpos_adrs, q0=q_try, q1=q_goal, steps=40
            ):
                q_mid = q_try
                break

    path = [q_start] + ([q_mid] if q_mid is not None else []) + [q_goal]

    print(f"scene={out_scene}")
    print(f"target_site={target_name} radius={radius}")
    print(f"start_distance={start_d}")
    print(f"best_distance={best_d}")
    print(f"search_attempted={attempted} search_rejected_collisions={rejected}")
    print(f"path_segments={len(path) - 1} direct_ok={ok_direct}")

    if offscreen:
        out_dir = Path(out_frames)
        out_dir.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=height, width=width)
        frame_idx = 0
        for seg in range(len(path) - 1):
            q0 = path[seg]
            q1 = path[seg + 1]
            for i in range(steps):
                t = _smoothstep(i / float(max(steps - 1, 1)))
                q = [(1.0 - t) * a + t * b for a, b in zip(q0, q1, strict=True)]
                _set_arm_qpos(data, qpos_adrs, q)
                mujoco.mj_forward(model, data)
                sync_ee_marker()
                mujoco.mj_forward(model, data)
                renderer.update_scene(data)
                rgb = renderer.render()
                _write_ppm(out_dir / f"frame_{frame_idx:05d}.ppm", rgb)
                frame_idx += 1
        print(f"frames_dir={out_dir}")
        return 0

    import mujoco.viewer  # type: ignore

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for seg in range(len(path) - 1):
                q0 = path[seg]
                q1 = path[seg + 1]
                for i in range(steps):
                    t0 = time.time()
                    t = _smoothstep(i / float(max(steps - 1, 1)))
                q = [(1.0 - t) * a + t * b for a, b in zip(q0, q1, strict=True)]
                _set_arm_qpos(data, qpos_adrs, q)
                mujoco.mj_forward(model, data)
                sync_ee_marker()
                mujoco.mj_forward(model, data)
                viewer.sync()
                dt = float(model.opt.timestep)
                sleep = dt - (time.time() - t0)
                if sleep > 0:
                    time.sleep(sleep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
