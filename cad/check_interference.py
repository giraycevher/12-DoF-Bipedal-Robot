#!/usr/bin/env python3
"""Check that no two CAD parts overlap, in the zero pose and across the joints'
ranges, using the exact meshes that the simulation uses.

    python cad/check_interference.py            # zero pose + one sweep per joint
    python cad/check_interference.py --poses walk_q.npy   # extra poses (N x 12)

Two parts "overlap" when the volume of their intersection is above --tol
(default 1 mm^3); parts that only touch along a bolted face give zero volume.
Each joint is swept over its range in config/parameters.py; the script fails
if a leg runs into itself or the torso inside that range.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import mujoco  # noqa: E402
import trimesh  # noqa: E402

from config.parameters import RobotConfig  # noqa: E402
from frames import JOINTS  # noqa: E402

CFG = RobotConfig()


class Checker:
    def __init__(self, xml):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        with open(os.path.join(HERE, "parts.json")) as f:
            self.parts = json.load(f)["parts"]
        self.mesh = {p["name"]: trimesh.load(os.path.join(ROOT, "assets", "meshes",
                                                          p["name"] + ".stl"))
                     for p in self.parts}
        self.bid = {p["name"]: self.m.body(p["body"]).id for p in self.parts}
        self.qadr = {f"{s}_{j}": self.m.jnt_qposadr[self.m.joint(f"{s}_{j}").id]
                     for s in ("left", "right") for j in JOINTS}

    def pose(self, q=None):
        self.d.qpos[:] = self.m.qpos0
        self.d.qpos[0:3] = [0, 0, 0.28]
        self.d.qpos[3:7] = [1, 0, 0, 0]
        for k, v in (q or {}).items():
            self.d.qpos[self.qadr[k]] = v
        mujoco.mj_kinematics(self.m, self.d)
        out = {}
        for name, mesh in self.mesh.items():
            b = self.bid[name]
            R = self.d.xmat[b].reshape(3, 3)
            out[name] = trimesh.Trimesh(mesh.vertices @ R.T + self.d.xpos[b], mesh.faces,
                                        process=False)
        return out

    def overlaps(self, q=None, only=None, tol=1e-9, same_leg=False):
        """[(volume_m3, a, b)] for overlapping pairs. `only`: names of parts of
        which at least one must be in the pair. `same_leg`: skip pairs with one
        part in each leg (the legs touching each other is a pose problem, not
        a joint stop)."""
        meshes = self.pose(q)
        names = list(meshes)
        boxes = {n: meshes[n].bounds for n in names}
        hits = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if only is not None and a not in only and b not in only:
                    continue
                if same_leg and {a.split("_")[0], b.split("_")[0]} == {"left", "right"}:
                    continue
                ba, bb = boxes[a], boxes[b]
                if np.any(ba[1] < bb[0] - 1e-6) or np.any(bb[1] < ba[0] - 1e-6):
                    continue
                inter = trimesh.boolean.intersection([meshes[a], meshes[b]], engine="manifold")
                v = 0.0 if inter is None or inter.is_empty else abs(inter.volume)
                if v > tol:
                    hits.append((v, a, b))
        return sorted(hits, reverse=True)

    def subtree_parts(self, joint):
        jb = self.m.jnt_bodyid[self.m.joint(joint).id]
        bodies = set()
        for b in range(self.m.nbody):
            k = b
            while k > 0:
                if k == jb:
                    bodies.add(b)
                    break
                k = self.m.body_parentid[k]
        return {n for n, b in self.bid.items() if b in bodies}


def _pose(joint, a):
    """The knee is swept in a crouch (hip and ankle pitch each take half of the
    knee angle), which is how the IK uses it; bending the knee alone would swing
    the foot into the hip long before the knee itself hits anything."""
    if joint.endswith("_knee"):
        side = joint.split("_")[0]
        return {joint: a, f"{side}_hip_pitch": a / 2, f"{side}_ankle_pitch": a / 2}
    return {joint: a}


def sweep(ck, joint, lo, hi, step_deg, tol):
    """Largest interval around 0 within [lo, hi] in which the joint's leg does
    not run into itself or the torso."""
    side = joint.split("_")[0]
    only = ck.subtree_parts(f"{side}_hip_pitch" if joint.endswith("_knee") else joint)
    step = math.radians(step_deg)
    free_hi = hi
    a = 0.0
    while a < hi:
        a = min(a + step, hi)
        h = ck.overlaps(_pose(joint, a), only, tol, same_leg=True)
        if h:
            free_hi = a - step
            print(f"  {joint} {math.degrees(a):+6.1f} deg: {h[0][1]} / {h[0][2]} "
                  f"({h[0][0] * 1e9:.0f} mm^3)")
            break
    free_lo = lo
    a = 0.0
    while a > lo:
        a = max(a - step, lo)
        h = ck.overlaps(_pose(joint, a), only, tol, same_leg=True)
        if h:
            free_lo = a + step
            print(f"  {joint} {math.degrees(a):+6.1f} deg: {h[0][1]} / {h[0][2]} "
                  f"({h[0][0] * 1e9:.0f} mm^3)")
            break
    return free_lo, free_hi


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xml", default=os.path.join(ROOT, "robot_walk.xml"))
    ap.add_argument("--tol", type=float, default=1.0, help="mm^3")
    ap.add_argument("--step", type=float, default=2.0, help="sweep step, degrees")
    ap.add_argument("--poses", help=".npy file, N x 12 joint angles in config order")
    args = ap.parse_args()
    tol = args.tol * 1e-9
    ck = Checker(args.xml)

    bad = ck.overlaps(None, None, tol)
    print(f"zero pose: {len(bad)} overlapping pairs")
    for v, a, b in bad:
        print(f"  {a} / {b}: {v * 1e9:.1f} mm^3")

    too_wide = []
    for j in JOINTS:
        lo, hi = CFG.joint_limits[j]
        fl, fh = sweep(ck, f"left_{j}", lo, hi, args.step, tol)
        fl2, fh2 = sweep(ck, f"right_{j}", lo, hi, args.step, tol)
        fl, fh = max(fl, fl2), min(fh, fh2)
        ok = fl <= lo and fh >= hi
        if not ok:
            too_wide.append(j)
        verdict = "free" if ok else (f"overlap outside [{math.degrees(fl):+.0f}, "
                                     f"{math.degrees(fh):+.0f}]")
        print(f"{j:12s} range [{math.degrees(lo):+5.0f}, {math.degrees(hi):+5.0f}] deg  {verdict}")

    if args.poses:
        Q = np.load(args.poses)
        names = [n for n in CFG.joint_order]
        worst = 0
        for i, q in enumerate(Q):
            h = ck.overlaps(dict(zip(names, q)), None, tol)
            if h:
                worst += 1
                print(f"  pose {i}: {h[0][1]} / {h[0][2]} ({h[0][0] * 1e9:.0f} mm^3)")
        print(f"poses: {len(Q)} checked, {worst} with an overlap")

    sys.exit(1 if bad or too_wide else 0)


if __name__ == "__main__":
    main()
