from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from zbot_arm_design.mjcf.markers import inject_mocap_frame, inject_target_frame
from zbot_arm_design.mjcf.task_scene import generate_astronaut_arm_task_scene


def _t3(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _euler_deg_to_xz_axes(euler_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    # Matches MJCF `euler="x y z"`: intrinsic rotations about X then Y then Z (R = Rz * Ry * Rx).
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


def _angle_from_quat(q: np.ndarray) -> float:
    w = float(np.clip(q[0], -1.0, 1.0))
    ang = 2.0 * math.acos(w)
    if ang > math.pi:
        ang = 2.0 * math.pi - ang
    return ang


def _inject_target_site(xml_path: Path, *, name: str, pos: tuple[float, float, float], xaxis: tuple[float, float, float], zaxis: tuple[float, float, float]) -> None:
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect end-effector ee_site_<last> and target frames (axes/quats/relative angle).")
    ap.add_argument("--config", required=True, help="Config JSON (cartesian_ik / ompl style).")
    ap.add_argument("--out-scene", default="generated/inspect_scene.xml")
    ap.add_argument("--path", help="Optional path JSON; if set, use its last qpos_rad as the arm state.")
    args = ap.parse_args()

    data: dict[str, Any] = json.loads(Path(args.config).read_text(encoding="utf-8"))
    arm = data.get("arm", {})
    rotations = [int(x) for x in data["rotations"]]
    mount = data["mount"]
    target = data["target"]

    mount_pos = _t3(mount["pos"])
    mount_euler_deg = _t3(mount["euler_deg"])

    target_name = str(target.get("name", "handoff_target"))
    target_pos = _t3(target["pos"])
    xaxis_raw = target.get("xaxis", None)
    zaxis_raw = target.get("zaxis", None)
    if xaxis_raw is not None and zaxis_raw is not None:
        target_xaxis = _t3(xaxis_raw)
        target_zaxis = _t3(zaxis_raw)
    else:
        target_euler_deg = _t3(target.get("euler_deg", [0, 0, 0]))
        target_xaxis, target_zaxis = _euler_deg_to_xz_axes(target_euler_deg)

    out_scene = Path(args.out_scene)
    out_scene.parent.mkdir(parents=True, exist_ok=True)

    # Use non-inflated human by default; this is just an inspector.
    generate_astronaut_arm_task_scene(
        zbot_scene_path=Path(str(arm.get("scene_xml", "models/zbot/scene.xml"))),
        human_config_path=Path("models/human/astronaut_default.json"),
        human_body_path=Path("models/human/astronaut_body.xml"),
        rotations=rotations,
        out_path=out_scene,
        mount=str(mount.get("name", "waist")),
        mount_pos_override=mount_pos,
        arm_base_euler=f"{mount_euler_deg[0]} {mount_euler_deg[1]} {mount_euler_deg[2]}",
    )
    _inject_target_site(out_scene, name=target_name, pos=target_pos, xaxis=target_xaxis, zaxis=target_zaxis)
    inject_target_frame(out_scene, body_name="handoff_target_frame", pos=target_pos, xaxis=target_xaxis, zaxis=target_zaxis, length=0.10, radius=0.006)
    inject_mocap_frame(out_scene, body_name="ee_mocap_frame", length=0.10, radius=0.006)

    import mujoco  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(out_scene))
    mj_data = mujoco.MjData(model)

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
    tgt_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, target_name)
    if ee_site_id < 0 or tgt_site_id < 0:
        raise SystemExit("Missing ee_site_<i> or target site")

    # Apply initial qpos if provided.
    joint_ids: list[tuple[int, int]] = []
    for jid in range(int(model.njnt)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not name or not name.startswith("j_ma_mb_"):
            continue
        suffix = name[len("j_ma_mb_") :]
        if suffix.isdigit():
            joint_ids.append((int(suffix), int(jid)))
    joint_ids.sort(key=lambda x: x[0])
    qpos_adrs = [int(model.jnt_qposadr[jid]) for _, jid in joint_ids]

    if args.path:
        payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
        q_last = payload["qpos_rad"][-1]
        for adr, v in zip(qpos_adrs, q_last, strict=True):
            mj_data.qpos[adr] = float(v)
    else:
        q_start_deg = data.get("initial", {}).get("qpos_degree", None)
        if q_start_deg is not None:
            for adr, deg in zip(qpos_adrs, q_start_deg, strict=True):
                mj_data.qpos[adr] = math.radians(float(deg))

    mujoco.mj_forward(model, mj_data)

    ee_pos = np.asarray(mj_data.site_xpos[int(ee_site_id)], dtype=float)
    ee_R = np.asarray(mj_data.site_xmat[int(ee_site_id)], dtype=float).reshape(3, 3)
    ee_q = _quat_from_rotmat(ee_R)

    tgt_pos_w = np.asarray(mj_data.site_xpos[int(tgt_site_id)], dtype=float)
    tgt_R = np.asarray(mj_data.site_xmat[int(tgt_site_id)], dtype=float).reshape(3, 3)
    tgt_q = _quat_from_rotmat(tgt_R)

    q_rel = _quat_from_rotmat(tgt_R.T @ ee_R)  # desired->current
    if q_rel[0] < 0.0:
        q_rel = -q_rel
    ang = _angle_from_quat(q_rel)

    def fmt(v: np.ndarray) -> str:
        return " ".join(f"{float(x): .6f}" for x in v.tolist())

    print(f"scene={out_scene}")
    ee_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, int(ee_site_id)) or "ee_site"
    print(f"ee_site={ee_name} pos={fmt(ee_pos)} quat(wxyz)={fmt(ee_q)}")
    print(f"ee_axes x={fmt(ee_R[:,0])} y={fmt(ee_R[:,1])} z={fmt(ee_R[:,2])}")
    print(f"target_site={target_name} pos={fmt(tgt_pos_w)} quat(wxyz)={fmt(tgt_q)}")
    print(f"target_axes x={fmt(tgt_R[:,0])} y={fmt(tgt_R[:,1])} z={fmt(tgt_R[:,2])}")
    print(f"relative(des^T*ee) angle_deg={math.degrees(ang):.3f} quat={fmt(q_rel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
