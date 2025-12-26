from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class ZbotTemplateParams:
    link_offset_z: float
    joint_pos_z: float
    base_alignment_deg: int


DEFAULT_TEMPLATE_PARAMS = ZbotTemplateParams(
    link_offset_z=0.106,
    joint_pos_z=0.053,
    base_alignment_deg=180,
)


def _find_child(parent: ET.Element, tag: str) -> ET.Element | None:
    for child in parent:
        if child.tag == tag:
            return child
    return None


def _copy_optional_section(base_root: ET.Element, tag: str) -> ET.Element | None:
    el = _find_child(base_root, tag)
    if el is None:
        return None
    return copy.deepcopy(el)


def _validate_rotations(n: int, rotations: list[int]) -> None:
    if n <= 0:
        raise ValueError("n must be positive")
    if len(rotations) not in (0, n - 1):
        raise ValueError(f"Expected 0 or {n - 1} rotations, got {len(rotations)}")
    allowed = {0, 90, 180, 270}
    for r in rotations:
        if r not in allowed:
            raise ValueError(f"Invalid rotation {r}; allowed: {sorted(allowed)}")


def assemble_chain_mjcf(
    *,
    base_xml_path: Path,
    n: int = 6,
    connection_rotations_deg: list[int] | None = None,
    meshdir: str | None = None,
    params: ZbotTemplateParams = DEFAULT_TEMPLATE_PARAMS,
) -> ET.ElementTree:
    """
    Generate an MJCF model for an N-module serial chain.

    Interpretation of `connection_rotations_deg`:
    - Each value applies at the interface between module i and i+1 (i=0..n-2)
    - Rotation is around the aligned connection-face normal (MJCF z-axis here),
      with an additional base alignment rotation inferred from the provided template.
    """
    rotations = list(connection_rotations_deg or [])
    _validate_rotations(n, rotations)
    if not rotations:
        rotations = [0] * (n - 1)

    base_tree = ET.parse(base_xml_path)
    base_root = base_tree.getroot()

    new_root = ET.Element("mujoco", {"model": f"zbot_chain_n{n}"})

    for tag in ("option", "compiler", "default", "visual", "asset"):
        section = _copy_optional_section(base_root, tag)
        if section is not None:
            new_root.append(section)

    compiler = _find_child(new_root, "compiler")
    if compiler is not None and "meshdir" not in compiler.attrib:
        compiler.set("meshdir", meshdir or str(base_xml_path.parent.resolve()))

    worldbody = ET.SubElement(new_root, "worldbody")
    base_worldbody = _find_child(base_root, "worldbody")
    if base_worldbody is not None:
        for child in base_worldbody:
            if child.tag == "body" and child.attrib.get("name") == "root":
                continue
            worldbody.append(copy.deepcopy(child))

    root_body = ET.SubElement(worldbody, "body", {"name": "root", "pos": "0 0 0.0", "euler": "0 0 0"})
    if base_worldbody is not None:
        base_root_body = None
        for child in base_worldbody:
            if child.tag == "body" and child.attrib.get("name") == "root":
                base_root_body = child
                break
        if base_root_body is not None:
            for child in base_root_body:
                if child.tag == "body":
                    continue
                root_body.append(copy.deepcopy(child))

    current_parent = root_body
    for i in range(n):
        body_attrib: dict[str, str] = {"name": f"body_{i}"}
        if i == 0:
            body_attrib.update({"pos": "0 0 0.0"})
        else:
            angle = params.base_alignment_deg + rotations[i - 1]
            body_attrib.update({"pos": f"0 0 {params.link_offset_z}", "euler": f"0 0 {angle}"})

        body = ET.SubElement(current_parent, "body", body_attrib)
        ET.SubElement(
            body,
            "joint",
            {
                "name": f"joint_{i}",
                "type": "hinge",
                "pos": f"0 0 {params.joint_pos_z}",
                "axis": "0 -1 1",
            },
        )
        ET.SubElement(body, "geom", {"class": "visual_b", "pos": "0 0 0"})
        ET.SubElement(body, "geom", {"class": "coliision_b", "pos": "0 0 0"})

        if i != n - 1:
            ET.SubElement(body, "geom", {"class": "visual_a", "pos": f"0 0 {params.link_offset_z}", "euler": "0 0 180"})
            ET.SubElement(body, "geom", {"class": "coliision_a", "pos": f"0 0 {params.link_offset_z}", "euler": "0 0 180"})

        current_parent = body

    base_actuator = _find_child(base_root, "actuator")
    if base_actuator is not None:
        actuator = ET.SubElement(new_root, "actuator")
        template_motor = None
        for child in base_actuator:
            if child.tag == "motor":
                template_motor = child
                break
        for i in range(n):
            attrib = {"name": f"motor_{i}", "joint": f"joint_{i}"}
            if template_motor is not None and "gear" in template_motor.attrib:
                attrib["gear"] = template_motor.attrib["gear"]
            ET.SubElement(actuator, "motor", attrib)

    return ET.ElementTree(new_root)


def write_xml(tree: ET.ElementTree, path: Path) -> None:
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    data = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    path.write_bytes(data + b"\n")
