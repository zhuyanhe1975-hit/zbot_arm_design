from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Play a joint-space path in MuJoCo (viewer or offscreen).")
    ap.add_argument("--path", required=True, help="Path JSON produced by plan_ompl_handoff.py (contains scene + qpos_rad).")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    ap.add_argument("--hold-seconds", type=float, default=0.5, help="Hold at end (seconds).")
    ap.add_argument("--segment-seconds", type=float, default=2.0, help="Seconds per waypoint segment (viewer/offscreen).")
    ap.add_argument("--offscreen", action="store_true", help="Render offscreen frames (PPM) instead of opening viewer.")
    ap.add_argument("--egl", action="store_true", help="Set MUJOCO_GL=egl for headless render.")
    ap.add_argument("--out-frames", default="generated/path_frames")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--interpolate", type=int, default=0, help="Fixed linear interpolation steps per segment (0 = derive from --segment-seconds).")
    args = ap.parse_args()

    if args.egl and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
    scene = Path(payload["scene"])
    qpos_rad = payload["qpos_rad"]
    meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
    if not qpos_rad:
        raise SystemExit("Empty path")

    import mujoco  # type: ignore

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)

    # Determine arm DoFs from joints named j_ma_mb_<i>.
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
    n = len(qpos_adrs)

    # Validate path dimension matches arm DoF count.
    for k, q in enumerate(qpos_rad[:3]):  # sample first few
        if len(q) != n:
            raise SystemExit(f"Path waypoint dim mismatch at {k}: expected {n}, got {len(q)}")

    def set_q(q: list[float]) -> None:
        for adr, v in zip(qpos_adrs, q, strict=True):
            data.qpos[adr] = float(v)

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
    ee_mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee_mocap_frame")
    ee_mocap_id = int(model.body_mocapid[ee_mocap_body_id]) if ee_mocap_body_id >= 0 else -1

    # Optional: place target markers if the scene contains a mocap pool (e.g. demo_target000) and the path JSON provides points.
    target_prefix = str(meta.get("target_marker_prefix", ""))
    targets_xyz = meta.get("targets_xyz", None)
    target_mocap_ids: list[int] = []
    if target_prefix and isinstance(targets_xyz, list):
        for bid in range(int(model.nbody)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not name or not name.startswith(target_prefix):
                continue
            mid = int(model.body_mocapid[bid])
            if mid >= 0:
                target_mocap_ids.append(mid)
        target_mocap_ids.sort()

        pts: list[np.ndarray] = []
        for p in targets_xyz:
            try:
                pts.append(np.asarray(p, dtype=float).reshape(3))
            except Exception:  # noqa: BLE001
                continue
        far = np.array([0.0, 0.0, -10.0], dtype=float)
        for mid in target_mocap_ids:
            data.mocap_pos[mid] = far
        for k, p in enumerate(pts[: len(target_mocap_ids)]):
            data.mocap_pos[target_mocap_ids[k]] = p

    def sync_ee_marker() -> None:
        if ee_site_id < 0 or ee_mocap_id < 0:
            return
        pos = np.asarray(data.site_xpos[int(ee_site_id)], dtype=float)
        R = np.asarray(data.site_xmat[int(ee_site_id)], dtype=float).reshape(3, 3)
        qw, qx, qy, qz = _quat_from_rotmat(R)
        data.mocap_pos[ee_mocap_id] = pos
        data.mocap_quat[ee_mocap_id] = np.array([qw, qx, qy, qz], dtype=float)

    mujoco.mj_forward(model, data)
    dt = float(model.opt.timestep) / max(args.speed, 1e-6)

    if args.offscreen:
        # Offscreen: pre-expand waypoints by interpolation for smooth playback.
        expanded: list[list[float]] = []
        for i in range(len(qpos_rad) - 1):
            q0 = np.asarray(qpos_rad[i], dtype=float)
            q1 = np.asarray(qpos_rad[i + 1], dtype=float)
            if int(args.interpolate) > 0:
                steps = int(args.interpolate)
            else:
                steps = max(2, int(max(0.01, float(args.segment_seconds)) / dt))
            for k in range(steps):
                t = k / float(max(steps - 1, 1))
                q = (1.0 - t) * q0 + t * q1
                expanded.append([float(x) for x in q])
        if not expanded:
            expanded.append([float(x) for x in qpos_rad[0]])

        out_dir = Path(args.out_frames)
        out_dir.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=args.height, width=args.width)
        frame_idx = 0
        for q in expanded:
            set_q(q)
            mujoco.mj_forward(model, data)
            sync_ee_marker()
            mujoco.mj_forward(model, data)
            renderer.update_scene(data)
            rgb = renderer.render()
            _write_ppm(out_dir / f"frame_{frame_idx:05d}.ppm", rgb)
            frame_idx += 1
        # Hold at end
        for _ in range(int(args.hold_seconds / dt)):
            renderer.update_scene(data)
            rgb = renderer.render()
            _write_ppm(out_dir / f"frame_{frame_idx:05d}.ppm", rgb)
            frame_idx += 1
        print(f"frames_dir={out_dir}")
        return 0

    import mujoco.viewer  # type: ignore

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Viewer: time-based interpolation (stable 60Hz) to avoid "jumping" even if the model timestep is tiny.
        fps = 60.0
        frame_dt = 1.0 / fps

        if len(qpos_rad) == 1:
            set_q([float(x) for x in qpos_rad[0]])
            mujoco.mj_forward(model, data)
            sync_ee_marker()
            mujoco.mj_forward(model, data)
            viewer.sync()
        else:
            for i in range(len(qpos_rad) - 1):
                q0 = np.asarray(qpos_rad[i], dtype=float)
                q1 = np.asarray(qpos_rad[i + 1], dtype=float)
                seg_seconds = max(1e-6, float(args.segment_seconds) / max(args.speed, 1e-6))
                seg_t0 = time.time()
                while True:
                    if not viewer.is_running():
                        return 0
                    frame_t0 = time.time()
                    t = (frame_t0 - seg_t0) / seg_seconds
                    if t >= 1.0:
                        t = 1.0
                    q = (1.0 - t) * q0 + t * q1
                    set_q([float(x) for x in q])
                    mujoco.mj_forward(model, data)
                    sync_ee_marker()
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                    if t >= 1.0:
                        break
                    sleep = frame_dt - (time.time() - frame_t0)
                    if sleep > 0:
                        time.sleep(sleep)

        if viewer.is_running() and float(args.hold_seconds) > 0:
            time.sleep(max(0.0, float(args.hold_seconds)))
        # Keep the viewer open after reaching the end until user closes it.
        while viewer.is_running():
            t0 = time.time()
            viewer.sync()
            sleep = frame_dt - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
