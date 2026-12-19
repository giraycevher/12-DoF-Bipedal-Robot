#!/usr/bin/env python3
"""Write robot_walk.xml from the CAD export (cad/parts.json + assets/meshes).

Every CAD part becomes one visual mesh geom in the body that carries it, with
no extra offset, because the meshes are already expressed in the body frames.
Body masses, centres of mass and inertias are summed from the parts. The feet
collide with the floor through their rubber sole pads.

Run from the repository root after cad/build_cad.py:  python cad/build_mjcf.py
"""

import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from config.parameters import RobotConfig  # noqa: E402
from frames import JOINTS, LINKS, TORSO_POS_M, body_frames_m, local_chain  # noqa: E402

CFG = RobotConfig()


def fmt(v, nd=7):
    return " ".join(f"{float(x):.{nd}g}" for x in np.atleast_1d(v))


def body_inertial(parts):
    """Sum part masses / inertias (all in the same body frame)."""
    m = sum(p["mass"] for p in parts)
    c = sum(p["mass"] * np.array(p["com"]) for p in parts) / m
    inert = np.zeros((3, 3))
    for p in parts:
        d = np.array(p["com"]) - c
        inert += np.array(p["inertia"]) + p["mass"] * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, c, inert


def sub(parent, tag, **attrs):
    e = ET.SubElement(parent, tag)
    for k, v in attrs.items():
        e.set(k.rstrip("_"), str(v))
    return e


def indent(elem, level=0):
    pad = "\n" + level * "  "
    if len(elem):
        if not (elem.text or "").strip():
            elem.text = pad + "  "
        for child in elem:
            indent(child, level + 1)
        if not (child.tail or "").strip():
            child.tail = pad
    if level and not (elem.tail or "").strip():
        elem.tail = pad


def main():
    with open(os.path.join(HERE, "parts.json")) as f:
        parts = json.load(f)["parts"]
    limits = dict(CFG.joint_limits)
    by_body = {}
    for p in parts:
        by_body.setdefault(p["body"], []).append(p)

    root = ET.Element("mujoco", model="go2b")
    sub(root, "compiler", angle="radian", meshdir="assets/meshes", autolimits="true",
        inertiafromgeom="auto")
    sub(root, "option", timestep="0.001", integrator="implicitfast", gravity="0 0 -9.81",
        cone="elliptic", impratio="10")

    default = sub(root, "default")
    d = sub(default, "default", class_="biped")
    sub(d, "joint", frictionloss="0.05", armature="0.01", damping="0.6", limited="true")
    sub(d, "position", kp="50", dampratio="1")
    dv = sub(d, "default", class_="visual")
    sub(dv, "geom", type="mesh", contype="0", conaffinity="0", group="2")
    dc = sub(d, "default", class_="collision")
    sub(dc, "geom", group="3", type="mesh", contype="1", conaffinity="1", condim="3",
        friction="1.2 0.05 0.001", solref="0.005 1", rgba="0.9 0.3 0.2 0.35")

    asset = sub(root, "asset")
    sub(asset, "texture", type="skybox", builtin="gradient", rgb1="0.3 0.5 0.7", rgb2="0 0 0",
        width="512", height="3072")
    sub(asset, "texture", type="2d", name="groundplane", builtin="checker", mark="edge",
        rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3", markrgb="0.8 0.8 0.8", width="300", height="300")
    sub(asset, "material", name="groundplane", texture="groundplane", texuniform="true",
        texrepeat="5 5", reflectance="0.2")
    mats = {}
    glossy = ("frame", "horn", "visor", "accent")
    for p in parts:
        key = p.get("finish", p["material"])
        if key not in mats:
            mats[key] = f"mat_{key}"
            spec = "0.6" if key in glossy else "0.2"
            sub(asset, "material", name=mats[key], rgba=fmt(p["rgba"], 3), specular=spec,
                shininess="0.5" if key in glossy else "0.1")
    for p in parts:
        sub(asset, "mesh", name=p["name"], file=p["name"] + ".stl")

    wb = sub(root, "worldbody")
    sub(wb, "geom", name="floor", size="0 0 0.05", pos="0 0 0", type="plane",
        material="groundplane", friction="1.2 0.05 0.001", condim="3")
    sub(wb, "light", pos="0 0 3.5", dir="0 0 -1", directional="true")

    def add_geoms(body_el, name):
        m, c, inert = body_inertial(by_body[name])
        sub(body_el, "inertial", pos=fmt(c), mass=f"{m:.6g}",
            fullinertia=fmt([inert[0, 0], inert[1, 1], inert[2, 2],
                             inert[0, 1], inert[0, 2], inert[1, 2]], 6))
        for p in by_body[name]:
            sub(body_el, "geom", name=p["name"], class_="visual", mesh=p["name"],
                material=mats[p.get("finish", p["material"])])
            if "_sole_pad_" in p["name"]:
                sub(body_el, "geom", name=p["name"] + "_col", class_="collision",
                    mesh=p["name"])

    torso = sub(wb, "body", name=CFG.torso_body, pos=fmt(TORSO_POS_M), childclass="biped")
    sub(torso, "freejoint", name="torso_free")
    add_geoms(torso, "torso")

    frames = body_frames_m()
    for side in ("left", "right"):
        parent = torso
        for link, joint, (lp, lq) in zip(LINKS, JOINTS, local_chain(side)):
            bname = f"{side}_{link}"
            el = sub(parent, "body", name=bname, pos=fmt(lp), quat=fmt(lq))
            lo, hi = limits[joint]
            sub(el, "joint", name=f"{side}_{joint}", type="hinge", axis="0 0 1",
                range=f"{lo:g} {hi:g}")
            add_geoms(el, bname)
            parent = el
        # touch-sensor box around the sole, in the foot frame
        Rf, pf = frames[f"{side}_foot"]
        pads = [p for p in by_body[f"{side}_foot"] if "_sole_pad_" in p["name"]]
        import trimesh
        v = np.vstack([trimesh.load(os.path.join(ROOT, "assets", "meshes",
                                                 p["name"] + ".stl")).vertices for p in pads])
        w = v @ Rf.T + pf
        lo_w, hi_w = w.min(0), w.max(0)
        lo_w[2] -= 0.004
        hi_w[2] += 0.010
        ctr_w = (lo_w + hi_w) / 2
        half_w = (hi_w - lo_w) / 2
        ctr_l = Rf.T @ (ctr_w - pf)
        half_l = np.abs(Rf.T) @ half_w
        sub(parent, "site", name=f"{side}_foot_site", type="box", pos=fmt(ctr_l, 5),
            size=fmt(half_l, 5), rgba="1 0 0 0")

    sub(torso, "site", name="imu_site", pos="0 0 0", size="0.01", rgba="0 1 0 0.5")
    # box around the torso shell that only the push ball can hit
    tor = [p for p in by_body["torso"] if p["name"] == "torso_shell"][0]
    import trimesh
    v = trimesh.load(os.path.join(ROOT, "assets", "meshes", tor["name"] + ".stl")).vertices
    lo_b, hi_b = v.min(0), v.max(0)
    torso.append(ET.Comment(" Massless hit box around the torso: collides ONLY with the push "
                            "ball (contype/conaffinity bit 2), never with the feet or the floor. "))
    sub(torso, "geom", name="torso_hitbox", type="box", pos=fmt((lo_b + hi_b) / 2, 5),
        size=fmt((hi_b - lo_b) / 2, 5), contype="2", conaffinity="2", group="3",
        rgba="0.2 0.6 1 0.25")

    ball = sub(wb, "body", name=CFG.ball_body, pos="8 8 0.03")
    sub(ball, "freejoint", name=CFG.ball_joint)
    sub(ball, "geom", name="push_ball_geom", type="sphere", size="0.025", density="3000",
        rgba="0.95 0.25 0.15 1", condim="3", contype="3", conaffinity="3")

    vis = sub(root, "visual")
    sub(vis, "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3", specular="0 0 0")
    sub(vis, "rgba", haze="0.15 0.25 0.35 1")
    sub(vis, "global", azimuth="160", elevation="-20", offwidth="1920", offheight="1080")
    sub(vis, "quality", shadowsize="4096", offsamples="8")

    act = sub(root, "actuator")
    for side in ("left", "right"):
        for joint in JOINTS:
            kp, kv, fmax = CFG.actuator_gains[joint]
            lo, hi = limits[joint]
            sub(act, "position", name=f"{side}_{joint}", joint=f"{side}_{joint}",
                kp=f"{kp:g}", kv=f"{kv:g}", ctrllimited="true", ctrlrange=f"{lo:g} {hi:g}",
                forcelimited="true", forcerange=f"{-fmax:g} {fmax:g}")

    sen = sub(root, "sensor")
    sub(sen, "framepos", name="com_pos", objtype="site", objname="imu_site")
    sub(sen, "framequat", name="torso_quat", objtype="site", objname="imu_site")
    sub(sen, "framelinvel", name="com_vel", objtype="site", objname="imu_site")
    sub(sen, "touch", name="touch_left", site="left_foot_site")
    sub(sen, "touch", name="touch_right", site="right_foot_site")

    con = sub(root, "contact")
    sub(con, "exclude", body1="torso", body2="left_foot")
    sub(con, "exclude", body1="torso", body2="right_foot")

    indent(root)
    out = os.path.join(ROOT, "robot_walk.xml")
    header = ("<?xml version='1.0' encoding='utf-8'?>\n"
              "<!-- Generated by cad/build_mjcf.py from the CAD in cad/. Do not edit by hand:\n"
              "     change cad/params.py or cad/build_cad.py and rebuild. -->\n")
    with open(out, "w") as f:
        f.write(header + ET.tostring(root, encoding="unicode") + "\n")

    import mujoco
    m = mujoco.MjModel.from_xml_path(out)
    print(f"wrote {out}: {m.nbody} bodies, {m.ngeom} geoms, "
          f"mass {m.body_subtreemass[1]:.3f} kg")


if __name__ == "__main__":
    main()
