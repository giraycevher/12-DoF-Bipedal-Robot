#!/usr/bin/env python3
"""Render the MuJoCo model from a few angles into one picture.

    MUJOCO_GL=egl python tools/render_model.py              # assets/model_views.png
    MUJOCO_GL=egl python tools/render_model.py --crouch     # knees bent, as when walking
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xml", default=str(ROOT / "robot_walk.xml"))
    ap.add_argument("--out", default=str(ROOT / "assets" / "model_views.png"))
    ap.add_argument("--size", type=int, default=420, help="pixels per view")
    ap.add_argument("--crouch", action="store_true", help="bend hips, knees and ankles")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.size)
    m.vis.global_.offheight = max(m.vis.global_.offheight, args.size)
    mujoco.mj_forward(m, d)
    if args.crouch:
        ankle = m.joint("left_ankle_roll").id
        z0 = d.xanchor[ankle][2]
        for side in ("left", "right"):
            for j, v in (("hip_pitch", 0.6), ("knee", 1.2), ("ankle_pitch", 0.6)):
                d.qpos[m.jnt_qposadr[m.joint(f"{side}_{j}").id]] = v
        mujoco.mj_forward(m, d)
        d.qpos[2] -= d.xanchor[ankle][2] - z0       # keep the soles on the floor
        mujoco.mj_forward(m, d)

    r = mujoco.Renderer(m, args.size, args.size)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    torso = d.xpos[m.body("torso").id]
    views = []
    for az, el in ((-90, -8), (0, -8), (-135, -25), (-50, -60)):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = torso - [0.0, 0.0, 0.12]
        cam.distance, cam.azimuth, cam.elevation = 0.62, az, el
        r.update_scene(d, cam, opt)
        views.append(r.render())
    imageio.imwrite(args.out, np.concatenate(views, axis=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
