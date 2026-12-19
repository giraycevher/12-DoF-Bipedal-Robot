"""Frames of the MuJoCo bodies with all joints at zero.

They come from the kinematic chain in kinematics/leg_ik.py, so the CAD, the
MuJoCo model and the IK share one skeleton. Each body's joint axis is the
local z axis of its frame.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kinematics.leg_ik import LegKinematics, quat_to_mat  # noqa: E402

TORSO_POS_M = np.array([0.0, 0.0, 0.28])
LINKS = ("hip_yaw_link", "hip_roll_link", "thigh", "shank", "ankle_link", "foot")
JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")


def local_chain(side):
    """[(pos_m, quat_wxyz)] of each leg body relative to its parent."""
    out = []
    for i, (p, q) in enumerate(LegKinematics.CHAIN):
        p = list(p)
        if i == 0 and side == "right":
            p[0] = LegKinematics.HIP_X_RIGHT
        out.append((np.array(p), np.array(q)))
    return out


def body_frames_m():
    """body name -> (R, p) in the world frame, metres."""
    frames = {"torso": (np.eye(3), TORSO_POS_M.copy())}
    for side in ("left", "right"):
        R, p = np.eye(3), TORSO_POS_M.copy()
        for name, (lp, lq) in zip(LINKS, local_chain(side)):
            p = p + R @ lp
            R = R @ quat_to_mat(lq)
            frames[f"{side}_{name}"] = (R.copy(), p.copy())
    return frames


def body_frames_mm():
    return {k: (R, p * 1000.0) for k, (R, p) in body_frames_m().items()}
