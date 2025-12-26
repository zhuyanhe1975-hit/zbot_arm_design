from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class WorkspaceResult:
    sample_count: int
    valid_samples: int
    attempted_samples: int
    rejected_collisions: int
    voxel_size: float
    occupied_voxels: int
    volume: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]


@dataclass(frozen=True)
class SampledPointsResult:
    points: list[tuple[float, float, float]]
    attempted_samples: int
    rejected_collisions: int


@dataclass(frozen=True)
class SampledConfigsResult:
    points: list[tuple[float, float, float]]
    qpos: list[list[float]]
    attempted_samples: int
    rejected_collisions: int


def _xml_to_string(tree: ET.ElementTree) -> str:
    return ET.tostring(tree.getroot(), encoding="unicode")


def _unique_voxel_count(points: Iterable[tuple[float, float, float]], voxel_size: float) -> tuple[int, tuple[float, float, float], tuple[float, float, float]]:
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")

    voxels: set[tuple[int, int, int]] = set()
    minx = miny = minz = float("inf")
    maxx = maxy = maxz = float("-inf")

    inv = 1.0 / voxel_size
    for x, y, z in points:
        minx = min(minx, x)
        miny = min(miny, y)
        minz = min(minz, z)
        maxx = max(maxx, x)
        maxy = max(maxy, y)
        maxz = max(maxz, z)
        voxels.add((math.floor(x * inv), math.floor(y * inv), math.floor(z * inv)))

    if not voxels:
        return 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    return len(voxels), (minx, miny, minz), (maxx, maxy, maxz)


def estimate_workspace_volume_mujoco(
    *,
    xml_tree: ET.ElementTree,
    end_effector_site_name: str,
    joint_names: list[str],
    sample_count: int,
    seed: int,
    qpos_range_rad: float = math.pi,
    use_joint_ranges: bool = True,
    reject_collisions: bool = True,
    max_attempts_factor: int = 50,
    voxel_size: float = 0.02,
) -> WorkspaceResult:
    if sample_count <= 0:
        raise ValueError("sample_count must be > 0")
    if qpos_range_rad <= 0:
        raise ValueError("qpos_range_rad must be > 0")

    sampled = sample_end_effector_points_mujoco(
        xml_tree=xml_tree,
        end_effector_site_name=end_effector_site_name,
        joint_names=joint_names,
        sample_count=sample_count,
        seed=seed,
        qpos_range_rad=qpos_range_rad,
        use_joint_ranges=use_joint_ranges,
        reject_collisions=reject_collisions,
        max_attempts_factor=max_attempts_factor,
    )

    occupied, bmin, bmax = _unique_voxel_count(sampled.points, voxel_size=voxel_size)
    volume = occupied * (voxel_size**3)
    return WorkspaceResult(
        sample_count=sample_count,
        valid_samples=len(sampled.points),
        attempted_samples=sampled.attempted_samples,
        rejected_collisions=sampled.rejected_collisions,
        voxel_size=voxel_size,
        occupied_voxels=occupied,
        volume=volume,
        bbox_min=bmin,
        bbox_max=bmax,
    )


def sample_end_effector_points_mujoco(
    *,
    xml_tree: ET.ElementTree,
    end_effector_site_name: str,
    joint_names: list[str],
    sample_count: int,
    seed: int,
    qpos_range_rad: float = math.pi,
    use_joint_ranges: bool = True,
    reject_collisions: bool = True,
    max_attempts_factor: int = 50,
) -> SampledPointsResult:
    if sample_count <= 0:
        raise ValueError("sample_count must be > 0")
    if qpos_range_rad <= 0:
        raise ValueError("qpos_range_rad must be > 0")

    import numpy as np
    import mujoco  # type: ignore

    xml = _xml_to_string(xml_tree)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, end_effector_site_name)
    if site_id < 0:
        raise ValueError(f"End-effector site not found: {end_effector_site_name!r}")

    qpos_adrs: list[int] = []
    joint_ranges: list[tuple[float, float] | None] = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint not found: {name!r}")
        qpos_adrs.append(int(model.jnt_qposadr[jid]))
        if use_joint_ranges:
            lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                joint_ranges.append((lo, hi))
            else:
                joint_ranges.append(None)
        else:
            joint_ranges.append(None)

    rng = np.random.default_rng(seed)

    points: list[tuple[float, float, float]] = []
    attempted = 0
    rejected_coll = 0
    max_attempts = max(sample_count, 1) * max(max_attempts_factor, 1)
    while len(points) < sample_count and attempted < max_attempts:
        attempted += 1
        for idx, adr in enumerate(qpos_adrs):
            r = joint_ranges[idx]
            if r is None:
                data.qpos[adr] = float(rng.uniform(-qpos_range_rad, qpos_range_rad))
            else:
                lo, hi = r
                data.qpos[adr] = float(rng.uniform(lo, hi))

        mujoco.mj_forward(model, data)
        if reject_collisions and int(data.ncon) > 0:
            rejected_coll += 1
            continue

        x, y, z = data.site_xpos[site_id]
        points.append((float(x), float(y), float(z)))

    return SampledPointsResult(points=points, attempted_samples=attempted, rejected_collisions=rejected_coll)


def sample_end_effector_points_and_qpos_mujoco(
    *,
    xml_tree: ET.ElementTree,
    end_effector_site_name: str,
    joint_names: list[str],
    sample_count: int,
    seed: int,
    qpos_range_rad: float = math.pi,
    use_joint_ranges: bool = True,
    reject_collisions: bool = True,
    max_attempts_factor: int = 50,
) -> SampledConfigsResult:
    """
    Same as `sample_end_effector_points_mujoco`, but also returns the joint `qpos` vector for each sample.
    """
    if sample_count <= 0:
        raise ValueError("sample_count must be > 0")
    if qpos_range_rad <= 0:
        raise ValueError("qpos_range_rad must be > 0")

    import numpy as np
    import mujoco  # type: ignore

    xml = _xml_to_string(xml_tree)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, end_effector_site_name)
    if site_id < 0:
        raise ValueError(f"End-effector site not found: {end_effector_site_name!r}")

    qpos_adrs: list[int] = []
    joint_ranges: list[tuple[float, float] | None] = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint not found: {name!r}")
        qpos_adrs.append(int(model.jnt_qposadr[jid]))
        if use_joint_ranges:
            lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                joint_ranges.append((lo, hi))
            else:
                joint_ranges.append(None)
        else:
            joint_ranges.append(None)

    rng = np.random.default_rng(seed)

    points: list[tuple[float, float, float]] = []
    qpos_samples: list[list[float]] = []
    attempted = 0
    rejected_coll = 0
    max_attempts = max(sample_count, 1) * max(max_attempts_factor, 1)
    while len(points) < sample_count and attempted < max_attempts:
        attempted += 1
        for idx, adr in enumerate(qpos_adrs):
            r = joint_ranges[idx]
            if r is None:
                data.qpos[adr] = float(rng.uniform(-qpos_range_rad, qpos_range_rad))
            else:
                lo, hi = r
                data.qpos[adr] = float(rng.uniform(lo, hi))

        mujoco.mj_forward(model, data)
        if reject_collisions and int(data.ncon) > 0:
            rejected_coll += 1
            continue

        x, y, z = data.site_xpos[site_id]
        points.append((float(x), float(y), float(z)))
        qpos_samples.append([float(data.qpos[adr]) for adr in qpos_adrs])

    return SampledConfigsResult(
        points=points,
        qpos=qpos_samples,
        attempted_samples=attempted,
        rejected_collisions=rejected_coll,
    )
