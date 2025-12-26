from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class SceneTemplate:
    meshdir: str | None
    asset: ET.Element | None
    module_body: ET.Element
    module_count: int
    module_offset: tuple[float, float, float]
    name_sep: str


def _find_child(parent: ET.Element, tag: str) -> ET.Element | None:
    for child in parent:
        if child.tag == tag:
            return child
    return None


def _parse_floats3(text: str) -> tuple[float, float, float]:
    parts = [p for p in text.strip().split() if p]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 floats, got: {text!r}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _get_pos(el: ET.Element) -> tuple[float, float, float]:
    return _parse_floats3(el.attrib.get("pos", "0 0 0"))


def _find_site_pos(root: ET.Element, site_name: str) -> tuple[float, float, float] | None:
    for el in root.iter("site"):
        if el.attrib.get("name") == site_name:
            return _get_pos(el)
    return None


def _load_included_xml(scene_path: Path, include_el: ET.Element) -> ET.Element:
    file_attr = include_el.attrib.get("file")
    if not file_attr:
        raise ValueError("<include> missing 'file' attribute")
    inc_path = (scene_path.parent / file_attr).resolve()
    return ET.parse(inc_path).getroot()


def load_scene_template(scene_xml_path: Path) -> SceneTemplate:
    scene_tree = ET.parse(scene_xml_path)
    scene_root = scene_tree.getroot()

    compiler = _find_child(scene_root, "compiler")
    meshdir = compiler.attrib.get("meshdir") if compiler is not None else None

    asset: ET.Element | None = None
    module_body: ET.Element | None = None

    for child in scene_root:
        if child.tag == "include":
            inc_root = _load_included_xml(scene_xml_path, child)
            inc_asset = _find_child(inc_root, "asset")
            if inc_asset is not None and asset is None:
                asset = copy.deepcopy(inc_asset)
            inc_body = _find_child(inc_root, "body")
            if inc_body is not None and module_body is None:
                module_body = copy.deepcopy(inc_body)

    worldbody = _find_child(scene_root, "worldbody")
    if worldbody is None:
        raise ValueError("scene.xml missing <worldbody>")
    replicate = _find_child(worldbody, "replicate")
    if replicate is None:
        raise ValueError("scene.xml missing <worldbody>/<replicate>")

    count = int(replicate.attrib.get("count", "0"))
    if count <= 0:
        raise ValueError("replicate@count must be > 0")
    offset = _parse_floats3(replicate.attrib.get("offset", "0 0 0"))
    sep = replicate.attrib.get("sep", "_")

    if module_body is None:
        for child in replicate:
            if child.tag == "include":
                inc_root = _load_included_xml(scene_xml_path, child)
                inc_body = _find_child(inc_root, "body")
                if inc_body is not None:
                    module_body = copy.deepcopy(inc_body)
                    break

    if module_body is None:
        raise ValueError("Unable to find module <body> template from includes")

    return SceneTemplate(
        meshdir=meshdir,
        asset=asset,
        module_body=module_body,
        module_count=count,
        module_offset=offset,
        name_sep=sep,
    )


def _build_rename_map(root: ET.Element, suffix: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for el in root.iter():
        name = el.attrib.get("name")
        if name:
            mapping[name] = f"{name}{suffix}"
    return mapping


_REF_ATTRS = {
    "joint",
    "joint1",
    "joint2",
    "body",
    "geom",
    "site",
    "tendon",
    "actuator",
    "sensor",
    "target",
}


def _apply_rename(root: ET.Element, mapping: dict[str, str]) -> None:
    for el in root.iter():
        if "name" in el.attrib and el.attrib["name"] in mapping:
            el.set("name", mapping[el.attrib["name"]])
        for attr, value in list(el.attrib.items()):
            if attr in _REF_ATTRS and value in mapping:
                el.set(attr, mapping[value])


def _set_body_pose(body: ET.Element, *, pos: tuple[float, float, float] | None, euler_deg: int | None) -> None:
    if pos is not None:
        body.set("pos", f"{pos[0]} {pos[1]} {pos[2]}")
    if euler_deg is not None:
        body.set("euler", f"0 0 {int(euler_deg)}")


def assemble_chain_from_scene(
    *,
    scene_xml_path: Path,
    connection_rotations_deg: list[int],
) -> ET.ElementTree:
    """
    Convert `models/zbot/scene.xml` (<replicate> copies) into a true kinematic chain.

    The i-th rotation value applies between module i and i+1 as a relative rotation
    around Z at the attachment (0/90/180/270 degrees).
    """
    tmpl = load_scene_template(scene_xml_path)
    n = tmpl.module_count

    if len(connection_rotations_deg) != n - 1:
        raise ValueError(f"Expected {n - 1} rotations for n={n}, got {len(connection_rotations_deg)}")
    allowed = {0, 90, 180, 270}
    for r in connection_rotations_deg:
        if r not in allowed:
            raise ValueError(f"Invalid rotation {r}; allowed: {sorted(allowed)}")

    root = ET.Element("mujoco", {"model": f"zbot_chain_scene_n{n}"})

    compiler = ET.SubElement(root, "compiler")
    if tmpl.meshdir is not None:
        meshdir_path = Path(tmpl.meshdir)
        if not meshdir_path.is_absolute():
            meshdir_path = (scene_xml_path.parent / meshdir_path).resolve()
        compiler.set("meshdir", str(meshdir_path))

    if tmpl.asset is not None:
        root.append(copy.deepcopy(tmpl.asset))

    contact = ET.SubElement(root, "contact")
    sep = tmpl.name_sep
    for i in range(n):
        ET.SubElement(contact, "exclude", {"body1": f"ma{sep}{i}", "body2": f"mb{sep}{i}"})
    for i in range(n - 1):
        ET.SubElement(contact, "exclude", {"body1": f"mb{sep}{i}", "body2": f"ma{sep}{i + 1}"})
        ET.SubElement(contact, "exclude", {"body1": f"ma{sep}{i}", "body2": f"ma{sep}{i + 1}"})

    worldbody = ET.SubElement(root, "worldbody")

    ma_face_pos = _find_site_pos(tmpl.module_body, "ma_face")
    mb_face_pos = _find_site_pos(tmpl.module_body, "mb_face")
    use_sites = ma_face_pos is not None and mb_face_pos is not None

    parent_mb: ET.Element | None = None
    for i in range(n):
        module = copy.deepcopy(tmpl.module_body)

        suffix = f"{tmpl.name_sep}{i}"
        mapping = _build_rename_map(module, suffix)
        _apply_rename(module, mapping)

        if i == 0:
            _set_body_pose(module, pos=(0.0, 0.0, 0.0), euler_deg=0)
            worldbody.append(module)
        else:
            if parent_mb is None:
                raise RuntimeError("Internal error: missing parent mb body")

            pos = tmpl.module_offset
            if use_sites:
                # Attach so that child ma_face coincides with parent mb_face, then rotate about Z.
                # Translation: p = p_parent_mb_face - Rz(rot) * p_child_ma_face
                from math import cos, radians, sin

                rot = int(connection_rotations_deg[i - 1])
                c = cos(radians(rot))
                s = sin(radians(rot))
                px, py, pz = mb_face_pos  # type: ignore[misc]
                cx, cy, cz = ma_face_pos  # type: ignore[misc]
                pos = (px - (c * cx - s * cy), py - (s * cx + c * cy), pz - cz)

            _set_body_pose(module, pos=pos, euler_deg=connection_rotations_deg[i - 1])
            parent_mb.append(module)

        parent_mb = None
        for child in module:
            if child.tag == "body" and child.attrib.get("name", "").startswith(f"mb{suffix}"):
                parent_mb = child
                break
        if parent_mb is None:
            for child in module:
                if child.tag == "body":
                    parent_mb = child
                    break
        if parent_mb is None:
            raise ValueError("Module template has no nested <body> to serve as 'mb' attachment point")

    return ET.ElementTree(root)


def write_xml(tree: ET.ElementTree, path: Path) -> None:
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    data = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    path.write_bytes(data + b"\n")
