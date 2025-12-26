from __future__ import annotations

import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from zbot_arm_design.mjcf.scene_chain import assemble_chain_from_scene


def _fmt3(v: tuple[float, float, float]) -> str:
    return f"{v[0]} {v[1]} {v[2]}"


def get_mount_from_config(cfg_path: Path, mount_name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    key = f"mount_{mount_name}_site"
    if key not in data:
        raise ValueError(f"Missing {key} in {cfg_path}")
    site = data[key]
    pos = (float(site["pos"][0]), float(site["pos"][1]), float(site["pos"][2]))
    zaxis = tuple(float(x) for x in site.get("zaxis", [0.0, 0.0, 1.0]))
    return pos, (float(zaxis[0]), float(zaxis[1]), float(zaxis[2]))


def write_xml(tree: ET.ElementTree, path: Path) -> None:
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    data = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    path.write_bytes(data + b"\n")


def generate_astronaut_arm_task_scene(
    *,
    zbot_scene_path: Path,
    human_config_path: Path,
    human_body_path: Path,
    rotations: list[int],
    out_path: Path,
    mount: str = "right_shoulder",
    mount_pos_override: tuple[float, float, float] | None = None,
    arm_base_euler: str = "-90 0 0",
) -> None:
    arm_tree = assemble_chain_from_scene(scene_xml_path=zbot_scene_path, connection_rotations_deg=rotations)

    if mount_pos_override is not None:
        mount_pos = mount_pos_override
    else:
        mount_pos, _ = get_mount_from_config(human_config_path, mount)

    arm_root_body = arm_tree.getroot().find("worldbody/body")
    if arm_root_body is None:
        raise ValueError("Arm MJCF has no root body under <worldbody>")
    arm_root_body.set("pos", _fmt3(mount_pos))
    arm_root_body.set("euler", arm_base_euler)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = out_path.parent.resolve()

    def rel(p: Path) -> str:
        try:
            return os.path.relpath(p.resolve(), out_dir)
        except ValueError:
            return str(p.resolve())

    root = ET.Element("mujoco", {"model": "task_astronaut_arm"})
    ET.SubElement(root, "compiler", {"meshdir": rel(zbot_scene_path.parent), "angle": "degree"})
    ET.SubElement(root, "include", {"file": rel(Path("models/human/astronaut_assets.xml"))})
    ET.SubElement(root, "include", {"file": rel(Path("models/zbot/zbot_assets.xml"))})

    contact = arm_tree.getroot().find("contact")
    if contact is not None:
        root.append(contact)

    worldbody = ET.SubElement(root, "worldbody")
    worldbody.append(ET.Element("include", {"file": rel(human_body_path)}))
    worldbody.append(arm_root_body)

    write_xml(ET.ElementTree(root), out_path)
