from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET


def _find_body(root: ET.Element, name: str) -> ET.Element | None:
    for el in root.iter("body"):
        if el.attrib.get("name") == name:
            return el
    return None


def _rotation_from_xz(xaxis: tuple[float, float, float], zaxis: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    # Orthonormalize: z then x, y = z x x
    zx, zy, zz = zaxis
    zn = math.sqrt(zx * zx + zy * zy + zz * zz) or 1.0
    zx, zy, zz = zx / zn, zy / zn, zz / zn

    xx, xy, xz = xaxis
    dot = xx * zx + xy * zy + xz * zz
    xx, xy, xz = xx - dot * zx, xy - dot * zy, xz - dot * zz
    xn = math.sqrt(xx * xx + xy * xy + xz * xz) or 1.0
    xx, xy, xz = xx / xn, xy / xn, xz / xn

    yx, yy, yz = (
        zy * xz - zz * xy,
        zz * xx - zx * xz,
        zx * xy - zy * xx,
    )
    yn = math.sqrt(yx * yx + yy * yy + yz * yz) or 1.0
    yx, yy, yz = yx / yn, yy / yn, yz / yn

    return (xx, xy, xz), (yx, yy, yz), (zx, zy, zz)


def _quat_from_rot(R: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]) -> tuple[float, float, float, float]:
    # R columns are x,y,z in world.
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = R
    # Convert rotation matrix to quaternion (w,x,y,z)
    tr = xx + yy + zz
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (zy - yz) / S
        qy = (xz - zx) / S
        qz = (yx - xy) / S
    elif (xx > yy) and (xx > zz):
        S = math.sqrt(1.0 + xx - yy - zz) * 2.0
        qw = (zy - yz) / S
        qx = 0.25 * S
        qy = (xy + yx) / S
        qz = (xz + zx) / S
    elif yy > zz:
        S = math.sqrt(1.0 + yy - xx - zz) * 2.0
        qw = (xz - zx) / S
        qx = (xy + yx) / S
        qy = 0.25 * S
        qz = (yz + zy) / S
    else:
        S = math.sqrt(1.0 + zz - xx - yy) * 2.0
        qw = (yx - xy) / S
        qx = (xz + zx) / S
        qy = (yz + zy) / S
        qz = 0.25 * S
    return (qw, qx, qy, qz)


def _add_axis_capsules(parent: ET.Element, prefix: str, *, length: float, radius: float) -> None:
    # X (red), Y (green), Z (blue) in the parent body frame.
    axes = [
        ("x", (1.0, 0.0, 0.0), "1 0 0 1"),
        ("y", (0.0, 1.0, 0.0), "0 1 0 1"),
        ("z", (0.0, 0.0, 1.0), "0 0 1 1"),
    ]
    for name, axis, rgba in axes:
        ax, ay, az = axis
        ET.SubElement(
            parent,
            "geom",
            {
                "name": f"{prefix}_{name}",
                "type": "capsule",
                "fromto": f"0 0 0 {ax*length} {ay*length} {az*length}",
                "size": f"{radius}",
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
            },
        )


def inject_target_frame(
    xml_path: Path,
    *,
    body_name: str = "target_frame",
    pos: tuple[float, float, float],
    xaxis: tuple[float, float, float],
    zaxis: tuple[float, float, float],
    length: float = 0.08,
    radius: float = 0.005,
) -> None:
    """
    Add a fixed coordinate frame (RGB axes) at the target pose for viewer visualization.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    existing = _find_body(root, body_name)
    if existing is not None:
        # Remove old marker to avoid duplicates.
        parent = root.find("worldbody")
        if parent is not None:
            parent.remove(existing)

    R = _rotation_from_xz(xaxis, zaxis)
    qw, qx, qy, qz = _quat_from_rot(R)
    body = ET.SubElement(
        worldbody,
        "body",
        {"name": body_name, "pos": f"{pos[0]} {pos[1]} {pos[2]}", "quat": f"{qw} {qx} {qy} {qz}"},
    )
    _add_axis_capsules(body, body_name, length=length, radius=radius)

    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    xml_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def inject_end_effector_frame(
    xml_path: Path,
    *,
    parent_body_name: str = "mb_5",
    child_body_name: str = "ee_frame",
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.106),
    length: float = 0.08,
    radius: float = 0.005,
) -> None:
    """
    Attach a moving coordinate frame (RGB axes) to the end-effector parent body.

    This assumes the end-effector site is aligned with the parent body frame.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    parent = _find_body(root, parent_body_name)
    if parent is None:
        raise ValueError(f"Body not found: {parent_body_name}")

    for child in list(parent):
        if child.tag == "body" and child.attrib.get("name") == child_body_name:
            parent.remove(child)

    body = ET.SubElement(
        parent,
        "body",
        {"name": child_body_name, "pos": f"{local_pos[0]} {local_pos[1]} {local_pos[2]}"},
    )
    _add_axis_capsules(body, child_body_name, length=length, radius=radius)

    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    xml_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def inject_mocap_frame(
    xml_path: Path,
    *,
    body_name: str,
    length: float = 0.08,
    radius: float = 0.005,
) -> None:
    """
    Add a mocap body with an RGB axis frame for runtime pose updates.

    Use `data.mocap_pos/mocap_quat` to drive it each simulation step.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    existing = _find_body(root, body_name)
    if existing is not None:
        parent = root.find("worldbody")
        if parent is not None:
            parent.remove(existing)

    body = ET.SubElement(worldbody, "body", {"name": body_name, "mocap": "true", "pos": "0 0 0"})
    _add_axis_capsules(body, body_name, length=length, radius=radius)

    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    xml_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def inject_mocap_sphere_pool(
    xml_path: Path,
    *,
    prefix: str,
    count: int,
    radius: float = 0.008,
    rgba: str = "1 1 1 0.8",
) -> None:
    """
    Add a pool of mocap spheres for runtime waypoint visualization.

    At runtime, set each body's mocap_pos to place the marker. To "clear" markers, move them far away.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    # Remove existing pool bodies with this prefix.
    for b in list(worldbody):
        if b.tag == "body" and (b.attrib.get("name") or "").startswith(prefix):
            worldbody.remove(b)

    n = max(0, int(count))
    for i in range(n):
        name = f"{prefix}{i:03d}"
        body = ET.SubElement(worldbody, "body", {"name": name, "mocap": "true", "pos": "0 0 -10"})
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_geom",
                "type": "sphere",
                "pos": "0 0 0",
                "size": f"{float(radius)}",
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
            },
        )

    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    xml_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")
