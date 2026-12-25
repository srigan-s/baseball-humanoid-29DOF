"""Explicit derived models. The pinned vendor files are never modified."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from .model import ASSETS, load_model, reset_data

ARM_SUFFIXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                "wrist_roll", "wrist_pitch", "wrist_yaw")


def arm_joints(side: str = "left") -> list[str]:
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    return [f"{side}_{suffix}_joint" for suffix in ARM_SUFFIXES]


def variant_xml(kind: str) -> str:
    if kind not in ("floating-kinematics", "fixed-position", "fixed-torque", "floating-torque"):
        raise ValueError(f"Unknown variant: {kind}")
    tree = ET.parse(ASSETS / "vendor/unitree_g1/g1.xml").getroot()
    tree.set("model", f"g1_{kind}")
    tree.find("compiler").set("meshdir", str((ASSETS / "vendor/unitree_g1/assets").resolve()))
    tree.find("option").set("timestep", "0.002")
    visual = ET.SubElement(tree, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.8 0.8 0.8", ambient="0.5 0.5 0.5", specular="0.3 0.3 0.3")
    for side in ("left", "right"):
        body = tree.find(f".//body[@name='{side}_wrist_yaw_link']")
        ET.SubElement(body, "site", name=f"{side}_hand", pos="0.08 0 0", size="0.012")
    if kind.startswith("fixed"):
        upstream = load_model()
        reference = reset_data(upstream)
        active = set(arm_joints("left") + arm_joints("right"))
        # Bake every frozen body's reference pose relative to its parent before
        # removing its joint. This also handles nonzero parked joint angles.
        for body in tree.findall(".//body"):
            frozen = [j for j in body if j.tag in ("joint", "freejoint") and j.get("name") not in active]
            if not frozen:
                continue
            bid = upstream.body(body.get("name")).id
            parent = upstream.body_parentid[bid]
            parent_rotation = reference.xmat[parent].reshape(3, 3)
            local_position = parent_rotation.T @ (reference.xpos[bid] - reference.xpos[parent])
            local_rotation = parent_rotation.T @ reference.xmat[bid].reshape(3, 3)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, local_rotation.ravel())
            body.set("pos", " ".join(map(str, local_position)))
            body.set("quat", " ".join(map(str, quat)))
            for joint in frozen:
                body.remove(joint)
        actuators = tree.find("actuator")
        for actuator in list(actuators):
            if actuator.get("joint") not in active:
                actuators.remove(actuator)
            elif kind == "fixed-torque":
                actuator.tag = "motor"
                actuator.attrib.pop("class", None)
                actuator.set("gear", "1")
                actuator.set("ctrllimited", "true")
                actuator.set("ctrlrange", actuator.get("forcerange"))
                actuator.set("forcelimited", "true")
        joint_order = [j.get("name") for j in tree.findall(".//worldbody//joint")]
        key = tree.find("keyframe/key[@name='stand']")
        q = [reference.qpos[upstream.joint(name).qposadr[0]] for name in joint_order]
        key.set("qpos", " ".join(map(str, q)))
        key.set("ctrl", " ".join(map(str, q if kind == "fixed-position" else np.zeros(len(q)))))
    if kind == "floating-torque":
        for actuator in tree.find("actuator"):
            actuator.tag = "motor"
            actuator.attrib.pop("class", None)
            actuator.set("gear", "1")
            actuator.set("ctrllimited", "true")
            actuator.set("ctrlrange", actuator.get("forcerange"))
            actuator.set("forcelimited", "true")
        tree.find("keyframe/key[@name='stand']").set("ctrl", " ".join(["0"]*29))
        for side in ("left", "right"):
            body = tree.find(f".//body[@name='{side}_ankle_roll_link']")
            for i, geom in enumerate(body.findall("geom[@class='foot']")):
                geom.set("name", f"{side}_contact_{i}")
                ET.SubElement(body, "site", name=f"{side}_contact_{i}", pos=geom.get("pos"), size="0.003")
    world = tree.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05", rgba="0.2 0.25 0.3 1")
    ET.SubElement(world, "light", pos="1 0 3", dir="0 0 -1")
    return ET.tostring(tree, encoding="unicode")


def load_variant(kind: str, save_to: Path | None = None) -> mujoco.MjModel:
    xml = variant_xml(kind)
    model = mujoco.MjModel.from_xml_string(xml)
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        save_to.write_text(xml + "\n")
    return model
