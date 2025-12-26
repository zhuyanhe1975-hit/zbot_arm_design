from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class SiteSpec:
    name: str
    pos: tuple[float, float, float]
    zaxis: tuple[float, float, float]


@dataclass(frozen=True)
class AstronautSpec:
    name: str
    pos: tuple[float, float, float]
    yaw_deg: float

    suit_thickness_m: float
    torso_radius_m: float
    torso_length_m: float
    head_radius_m: float

    shoulder_half_width_m: float
    upper_arm_length_m: float
    forearm_length_m: float
    arm_radius_m: float

    hip_half_width_m: float
    upper_leg_length_m: float
    lower_leg_length_m: float
    leg_radius_m: float

    mount_back_site: SiteSpec
    mount_waist_site: SiteSpec
    mount_right_shoulder_site: SiteSpec | None
    task_sites: tuple[SiteSpec, ...]
    collision_inflation_m: float


def _t3(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def load_spec(path: Path) -> AstronautSpec:
    data = json.loads(path.read_text(encoding="utf-8"))
    right_shoulder = data.get("mount_right_shoulder_site")
    task_sites = data.get("task_sites", [])
    return AstronautSpec(
        name=str(data.get("name", "astronaut")),
        pos=_t3(data.get("pos", [0.0, 0.0, 0.0])),
        yaw_deg=float(data.get("yaw_deg", 0.0)),
        suit_thickness_m=float(data.get("suit_thickness_m", 0.02)),
        torso_radius_m=float(data.get("torso_radius_m", 0.18)),
        torso_length_m=float(data.get("torso_length_m", 0.55)),
        head_radius_m=float(data.get("head_radius_m", 0.12)),
        shoulder_half_width_m=float(data.get("shoulder_half_width_m", 0.22)),
        upper_arm_length_m=float(data.get("upper_arm_length_m", 0.28)),
        forearm_length_m=float(data.get("forearm_length_m", 0.26)),
        arm_radius_m=float(data.get("arm_radius_m", 0.07)),
        hip_half_width_m=float(data.get("hip_half_width_m", 0.16)),
        upper_leg_length_m=float(data.get("upper_leg_length_m", 0.40)),
        lower_leg_length_m=float(data.get("lower_leg_length_m", 0.40)),
        leg_radius_m=float(data.get("leg_radius_m", 0.09)),
        mount_back_site=SiteSpec(
            name=str(data["mount_back_site"]["name"]),
            pos=_t3(data["mount_back_site"]["pos"]),
            zaxis=_t3(data["mount_back_site"].get("zaxis", [0.0, 0.0, 1.0])),
        ),
        mount_waist_site=SiteSpec(
            name=str(data["mount_waist_site"]["name"]),
            pos=_t3(data["mount_waist_site"]["pos"]),
            zaxis=_t3(data["mount_waist_site"].get("zaxis", [0.0, 0.0, 1.0])),
        ),
        mount_right_shoulder_site=(
            SiteSpec(
                name=str(right_shoulder["name"]),
                pos=_t3(right_shoulder["pos"]),
                zaxis=_t3(right_shoulder.get("zaxis", [0.0, 0.0, 1.0])),
            )
            if right_shoulder is not None
            else None
        ),
        task_sites=tuple(
            SiteSpec(
                name=str(s["name"]),
                pos=_t3(s["pos"]),
                zaxis=_t3(s.get("zaxis", [0.0, 0.0, 1.0])),
            )
            for s in task_sites
        ),
        collision_inflation_m=float(data.get("collision_inflation_m", 0.0)),
    )


def _fmt3(v: tuple[float, float, float]) -> str:
    return f"{v[0]} {v[1]} {v[2]}"


def _add_capsule(
    parent: ET.Element,
    *,
    name: str,
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    radius: float,
    rgba: str,
    contype: int,
    conaffinity: int,
    material: str | None = None,
) -> None:
    attrib = {
        "name": name,
        "type": "capsule",
        "fromto": f"{p1[0]} {p1[1]} {p1[2]} {p2[0]} {p2[1]} {p2[2]}",
        "size": f"{radius}",
        "rgba": rgba,
        "contype": str(contype),
        "conaffinity": str(conaffinity),
    }
    if material is not None:
        attrib["material"] = material
    ET.SubElement(parent, "geom", attrib)


def _add_sphere(
    parent: ET.Element,
    *,
    name: str,
    pos: tuple[float, float, float],
    radius: float,
    rgba: str,
    contype: int,
    conaffinity: int,
    material: str | None = None,
) -> None:
    attrib = {
        "name": name,
        "type": "sphere",
        "pos": _fmt3(pos),
        "size": f"{radius}",
        "rgba": rgba,
        "contype": str(contype),
        "conaffinity": str(conaffinity),
    }
    if material is not None:
        attrib["material"] = material
    ET.SubElement(parent, "geom", attrib)


def build_astronaut_mjcf(spec: AstronautSpec) -> ET.ElementTree:
    root = ET.Element("mujoco", {"model": spec.name})
    ET.SubElement(root, "compiler", {"angle": "degree"})
    ET.SubElement(root, "include", {"file": "models/human/astronaut_assets.xml"})
    worldbody = ET.SubElement(root, "worldbody")
    worldbody.append(build_astronaut_body_fragment(spec))
    return ET.ElementTree(root)


def build_astronaut_body_fragment(spec: AstronautSpec) -> ET.Element:
    body = ET.Element("body", {"name": spec.name, "pos": _fmt3(spec.pos), "euler": f"0 0 {spec.yaw_deg}"})
    collision_rgba = "0.9 0.3 0.3 0.12"
    visual_rgba = "0.9 0.9 0.95 0.4"
    # Collision mask policy:
    # - Human self-collision disabled by giving human geoms contype=2, conaffinity=1 (no 2-bit affinity).
    # - Arm geoms use contype=1, conaffinity includes bit 2 (see models/zbot/zbot_body.xml).
    #   This keeps arm-arm collisions (bit1) and arm-human collisions (bit2) on.
    contype = 2
    conaffinity = 1

    suit = max(spec.suit_thickness_m, 0.0)
    inflate = max(spec.collision_inflation_m, 0.0)
    torso_r = spec.torso_radius_m + suit
    arm_r = spec.arm_radius_m + suit
    leg_r = spec.leg_radius_m + suit
    head_r = spec.head_radius_m + suit

    torso_r_col = torso_r + inflate
    arm_r_col = arm_r + inflate
    leg_r_col = leg_r + inflate
    head_r_col = head_r + inflate

    pelvis_z = 0.95
    torso_bottom = (0.0, 0.0, pelvis_z)
    torso_top = (0.0, 0.0, pelvis_z + spec.torso_length_m)
    _add_capsule(
        body,
        name="torso_col",
        p1=torso_bottom,
        p2=torso_top,
        radius=torso_r_col,
        rgba=collision_rgba,
        contype=contype,
        conaffinity=conaffinity,
        material="human_collision",
    )
    _add_capsule(
        body,
        name="torso_vis",
        p1=torso_bottom,
        p2=torso_top,
        radius=torso_r,
        rgba=visual_rgba,
        contype=0,
        conaffinity=0,
        material="human_visual",
    )

    head_center = (0.0, 0.0, torso_top[2] + head_r * 0.9)
    _add_sphere(
        body,
        name="head_col",
        pos=head_center,
        radius=head_r_col,
        rgba=collision_rgba,
        contype=contype,
        conaffinity=conaffinity,
        material="human_collision",
    )
    _add_sphere(
        body,
        name="head_vis",
        pos=head_center,
        radius=head_r,
        rgba=visual_rgba,
        contype=0,
        conaffinity=0,
        material="human_visual",
    )

    shoulder_z = torso_top[2] - 0.05
    shoulder_y = 0.0
    for side, sx in (("L", +spec.shoulder_half_width_m), ("R", -spec.shoulder_half_width_m)):
        shoulder = (sx, shoulder_y, shoulder_z)
        elbow = (sx, shoulder_y + spec.upper_arm_length_m, shoulder_z - 0.04)
        wrist = (sx, shoulder_y + spec.upper_arm_length_m + spec.forearm_length_m, shoulder_z - 0.08)
        _add_capsule(
            body,
            name=f"upperarm_{side}_col",
            p1=shoulder,
            p2=elbow,
            radius=arm_r_col,
            rgba=collision_rgba,
            contype=contype,
            conaffinity=conaffinity,
            material="human_collision",
        )
        _add_capsule(
            body,
            name=f"forearm_{side}_col",
            p1=elbow,
            p2=wrist,
            radius=arm_r_col * 0.95,
            rgba=collision_rgba,
            contype=contype,
            conaffinity=conaffinity,
            material="human_collision",
        )
        _add_capsule(
            body,
            name=f"upperarm_{side}_vis",
            p1=shoulder,
            p2=elbow,
            radius=arm_r,
            rgba=visual_rgba,
            contype=0,
            conaffinity=0,
            material="human_visual",
        )
        _add_capsule(
            body,
            name=f"forearm_{side}_vis",
            p1=elbow,
            p2=wrist,
            radius=arm_r * 0.95,
            rgba=visual_rgba,
            contype=0,
            conaffinity=0,
            material="human_visual",
        )

    hip_z = pelvis_z
    hip_y = 0.0
    for side, sx in (("L", +spec.hip_half_width_m), ("R", -spec.hip_half_width_m)):
        hip = (sx, hip_y, hip_z)
        knee = (sx, hip_y + spec.upper_leg_length_m * 0.15, hip_z - spec.upper_leg_length_m)
        ankle = (sx, hip_y + spec.upper_leg_length_m * 0.2, hip_z - spec.upper_leg_length_m - spec.lower_leg_length_m)
        _add_capsule(
            body,
            name=f"upperleg_{side}_col",
            p1=hip,
            p2=knee,
            radius=leg_r_col,
            rgba=collision_rgba,
            contype=contype,
            conaffinity=conaffinity,
            material="human_collision",
        )
        _add_capsule(
            body,
            name=f"lowerleg_{side}_col",
            p1=knee,
            p2=ankle,
            radius=leg_r_col * 0.95,
            rgba=collision_rgba,
            contype=contype,
            conaffinity=conaffinity,
            material="human_collision",
        )
        _add_capsule(
            body,
            name=f"upperleg_{side}_vis",
            p1=hip,
            p2=knee,
            radius=leg_r,
            rgba=visual_rgba,
            contype=0,
            conaffinity=0,
            material="human_visual",
        )
        _add_capsule(
            body,
            name=f"lowerleg_{side}_vis",
            p1=knee,
            p2=ankle,
            radius=leg_r * 0.95,
            rgba=visual_rgba,
            contype=0,
            conaffinity=0,
            material="human_visual",
        )

    for site in (spec.mount_back_site, spec.mount_waist_site):
        ET.SubElement(
            body,
            "site",
            {
                "name": site.name,
                "pos": _fmt3(site.pos),
                "size": "0.02",
                "rgba": "1 1 0 0.8",
                "zaxis": _fmt3(site.zaxis),
            },
        )

    if spec.mount_right_shoulder_site is not None:
        site = spec.mount_right_shoulder_site
        ET.SubElement(
            body,
            "site",
            {
                "name": site.name,
                "pos": _fmt3(site.pos),
                "size": "0.02",
                "rgba": "1 1 0 0.8",
                "zaxis": _fmt3(site.zaxis),
            },
        )

    for site in spec.task_sites:
        ET.SubElement(
            body,
            "site",
            {
                "name": site.name,
                "pos": _fmt3(site.pos),
                "size": "0.018",
                "rgba": "0.2 1 0.2 0.9",
                "zaxis": _fmt3(site.zaxis),
            },
        )

    return body


def write_xml(tree: ET.ElementTree, path: Path) -> None:
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    data = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    path.write_bytes(data + b"\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON config (see models/human/astronaut_default.json).")
    ap.add_argument("--out", required=True, help="Output MJCF path.")
    ap.add_argument("--body-only", action="store_true", help="Write only a <body> fragment for <worldbody> include.")
    ap.add_argument("--collision-inflation-m", type=float, help="Inflate only collision geoms by this margin (m).")
    args = ap.parse_args()

    spec0 = load_spec(Path(args.config))
    spec = (
        AstronautSpec(
            **{**spec0.__dict__, "collision_inflation_m": float(args.collision_inflation_m)}
        )
        if args.collision_inflation_m is not None
        else spec0
    )
    if args.body_only:
        root = build_astronaut_body_fragment(spec)
        tree = ET.ElementTree(root)
    else:
        tree = build_astronaut_mjcf(spec)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_xml(tree, out)
    print(f"Wrote: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
