#!/usr/bin/env python3
"""Build the GO2B CAD model and export it.

Every part is a CadQuery solid placed in the world frame with all joints at
zero. The script writes

* ``cad/step/go2b_assembly.step``  the whole robot as one STEP assembly,
* ``cad/step/parts/<part>.step``   each part on its own,
* ``assets/meshes/<part>.stl``     each part in the frame of the MuJoCo body
                                   that carries it (metres),
* ``cad/parts.json``               body, material, colour and mass properties.

``cad/build_mjcf.py`` then turns parts.json and the meshes into robot_walk.xml,
so the simulation uses the CAD geometry one to one.

Run from the repository root:  python cad/build_cad.py
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import cadquery as cq  # noqa: E402
import trimesh  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: E402
from OCP.gp import gp_Trsf  # noqa: E402

import params as P  # noqa: E402
from frames import body_frames_mm  # noqa: E402

# Surface finishes. A part's material sets its density; its finish sets the
# colour. White printed shells over graphite anodised frames, teal accents.
COLORS = {
    "shell": (0.93, 0.94, 0.95, 1.0),      # white PLA covers
    "frame": (0.25, 0.27, 0.30, 1.0),      # graphite anodised aluminium
    "dark": (0.16, 0.17, 0.19, 1.0),       # graphite PLA
    "accent": (0.04, 0.66, 0.64, 1.0),     # teal caps and light strip
    "visor": (0.05, 0.06, 0.08, 1.0),      # smoked face band
    "servo": (0.12, 0.12, 0.14, 1.0),
    "horn": (0.66, 0.68, 0.72, 1.0),
    "rubber": (0.09, 0.09, 0.10, 1.0),
    "battery": (0.20, 0.35, 0.70, 1.0),
    "pcb": (0.10, 0.45, 0.25, 1.0),
}
DEFAULT_FINISH = {"aluminium": "frame", "pla": "shell"}


# ---------------------------------------------------------------- helpers
def box(x0, x1, y0, y1, z0, z1):
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    z0, z1 = sorted((z0, z1))
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))


def cyl(center, axis, r, a0, a1):
    """Cylinder of radius r along a world axis, from coordinate a0 to a1."""
    a0, a1 = sorted((a0, a1))
    c = list(center)
    k = "xyz".index(axis)
    c[k] = a0
    d = [0.0, 0.0, 0.0]
    d[k] = 1.0
    return cq.Solid.makeCylinder(r, a1 - a0, cq.Vector(*c), cq.Vector(*d))


def fuse(*shapes):
    out = shapes[0]
    for s in shapes[1:]:
        out = out.fuse(s)
    return out.clean()


def cut(shape, *tools):
    for t in tools:
        shape = shape.cut(t)
    return shape.clean()


def place(shape, R, t):
    """Apply x' = R x + t (R: 3x3, columns are the new local axes)."""
    T = gp_Trsf()
    T.SetValues(R[0][0], R[0][1], R[0][2], t[0],
                R[1][0], R[1][1], R[1][2], t[1],
                R[2][0], R[2][1], R[2][2], t[2])
    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, T, True).Shape())


def frame(zdir, xdir):
    z = np.asarray(zdir, float)
    x = np.asarray(xdir, float)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def servo(origin, zdir, xdir):
    """Servo with its horn face centre at `origin`, horn facing `zdir`, case
    extending from the shaft towards `xdir`. Returns (case, horn) solids."""
    S = P.SERVO
    xa, xb = -S["shaft_from_end"], S["L"] - S["shaft_from_end"]
    hw = S["W"] / 2
    case = box(xa, xb, -hw, hw, -P.CASE_BACK, -P.CASE_FRONT)
    # rounded vertical edges and a label recess give it a servo look
    case = case.fillet(2.0, [e for e in case.Edges()
                             if abs(e.Center().z + (P.CASE_BACK + P.CASE_FRONT) / 2) < 1e-6])
    case = fuse(case,
                cyl((0, 0, 0), "z", S["boss_r"], -P.CASE_FRONT, -P.HORN_BACK),
                cyl((0, 0, 0), "z", S["idler_r"], -P.IDLER_BACK, -P.CASE_BACK),
                # mounting tabs along the case sides
                box(xa + 3, xb - 3, -hw - 0.0, hw + 0.0, -P.CASE_FRONT - 1.5, -P.CASE_FRONT))
    horn = cyl((0, 0, 0), "z", S["horn_r"], -P.HORN_BACK, 0.0)
    holes = [cyl((8 * math.cos(a), 8 * math.sin(a), 0), "z", 1.2, -P.HORN_BACK - 1, 1)
             for a in np.linspace(0, 2 * math.pi, 4, endpoint=False) + math.pi / 4]
    horn = cut(horn, cyl((0, 0, 0), "z", 1.6, -P.HORN_BACK - 1, 1), *holes)
    R = frame(zdir, xdir)
    return place(case, R, origin), place(horn, R, origin)


def horn_holes(center, axis, a0, a1):
    """Screw pattern of the horn (4 x M2 on r = 8) plus the centre screw."""
    k = "xyz".index(axis)
    others = [i for i in range(3) if i != k]
    out = []
    for ang in np.linspace(0, 2 * math.pi, 4, endpoint=False) + math.pi / 4:
        c = list(center)
        c[others[0]] += 8 * math.cos(ang)
        c[others[1]] += 8 * math.sin(ang)
        out.append(cyl(c, axis, 1.1, a0, a1))
    out.append(cyl(center, axis, 1.7, a0, a1))
    return out


def side_plate_yz(x0, x1, yc, z_top, z_bot, round_top=True, round_bot=False,
                  hw=P.ARM_HALF_W, window=None):
    """Leg side plate lying in a YZ plane between x0 and x1: rounded around
    the joint axis at (yc, z_top) and optionally at (yc, z_bot)."""
    parts = [box(x0, x1, yc - hw, yc + hw, z_bot, z_top)]
    if round_top:
        parts.append(cyl((x0, yc, z_top), "x", hw, x0, x1))
    if round_bot:
        parts.append(cyl((x0, yc, z_bot), "x", hw, x0, x1))
    plate = fuse(*parts)
    if window:
        za, zb, w = window
        lo, hi = min(x0, x1) - 1, max(x0, x1) + 1   # cut all the way through
        plate = cut(plate, fuse(box(lo, hi, yc - w, yc + w, za, zb),
                                cyl((lo, yc, za), "x", w, lo, hi),
                                cyl((lo, yc, zb), "x", w, lo, hi)))
    return plate


def yz_prism(pts, x0, x1):
    """Polygon in the YZ plane [(y, z), ...] extruded between x0 and x1."""
    lo, hi = sorted((x0, x1))
    return cq.Workplane("YZ", origin=(lo, 0, 0)).polyline(pts).close().extrude(hi - lo).val()


def teardrop_yz(x0, x1, yc, z_big, r_big, z_small, r_small):
    """Through cut shaped like a teardrop: two circles on one vertical line
    joined by their outer tangents."""
    lo, hi = min(x0, x1) - 1, max(x0, x1) + 1
    d = z_big - z_small
    sa = (r_big - r_small) / d
    ca = math.sqrt(1.0 - sa * sa)
    pts = [(yc + r_big * ca, z_big + r_big * sa), (yc + r_small * ca, z_small + r_small * sa),
           (yc - r_small * ca, z_small + r_small * sa), (yc - r_big * ca, z_big + r_big * sa)]
    return fuse(yz_prism(pts, lo, hi), cyl((lo, yc, z_big), "x", r_big, lo, hi),
                cyl((lo, yc, z_small), "x", r_small, lo, hi))


def bone_plate(x0, x1, yc, z_top, z_bot, r_top, r_bot, waist, flank_r, round_bot):
    """Leg side plate with a rounded lobe at the top joint, a narrow waist and
    either a second lobe (round_bot) or a straight foot at z_bot."""
    pts = [(yc - r_top, z_top), (yc + r_top, z_top), (yc + r_bot, z_bot), (yc - r_bot, z_bot)]
    parts = [yz_prism(pts, x0, x1), cyl((x0, yc, z_top), "x", r_top, x0, x1)]
    if round_bot:
        parts.append(cyl((x0, yc, z_bot), "x", r_bot, x0, x1))
    plate = fuse(*parts)
    lo, hi = min(x0, x1) - 1, max(x0, x1) + 1
    zm = 0.5 * (z_top + z_bot)
    for sg in (-1, 1):
        plate = cut(plate, cyl((lo, yc + sg * (waist + flank_r), zm), "x", flank_r, lo, hi))
    return plate


def joint_cap(x_face, s, yc, z, r=12.5, t=2.5):
    """Round accent cap on the outer face of a leg plate, over a joint axis."""
    c = cyl((x_face, yc, z), "x", r, x_face, x_face + s * t)
    outer = x_face + s * t
    return c.fillet(1.0, [e for e in c.Edges() if abs(e.Center().x - outer) < 1e-6])


def rbox(x0, x1, y0, y1, z0, z1, r_side, r_top=0.0, r_bot=0.0):
    """Box with rounded vertical edges and optionally rounded top/bottom edges."""
    b = box(x0, x1, y0, y1, z0, z1)
    b = b.fillet(r_side, [e for e in b.Edges() if abs(e.tangentAt(0.5).z) > 0.99])
    if r_top:
        b = b.fillet(r_top, [e for e in b.Edges() if abs(e.Center().z - max(z0, z1)) < 1e-6])
    if r_bot:
        b = b.fillet(r_bot, [e for e in b.Edges() if abs(e.Center().z - min(z0, z1)) < 1e-6])
    return b


def curved_cover(xc, xlo, xhi, y_front, z0, z1, t=3.0, R=60.0):
    """Front cover bent around a vertical axis: its outer face is a cylinder of
    radius R whose front-most line is at y_front (towards -Y)."""
    yc = y_front + R
    ring = cut(cyl((xc, yc, 0), "z", R, z0, z1), cyl((xc, yc, 0), "z", R - t, z0 - 1, z1 + 1))
    return ring.intersect(box(xlo, xhi, y_front - 1, y_front + 0.55 * R, z0, z1)).clean()


# ---------------------------------------------------------------- parts
PARTS = []


def add(name, body, material, shape, finish=None, mass=None):
    finish = finish or DEFAULT_FINISH.get(material, material)
    PARTS.append(dict(name=name, body=body, material=material, shape=shape,
                      finish=finish, color=COLORS[finish], mass=mass))


def build_leg(side):
    g = P.LEGS[side]
    s = g["s"]
    xc, yc, zc = g["hip_x"], g["hip_y"], g["hip_z"]
    zk = g["knee_z"]
    xa, ya, za = g["ankle_x"], g["ankle_y"], g["ankle_z"]
    yx, yy = g["yaw_x"], g["yaw_y"]
    S = P.SERVO
    hw = S["W"] / 2
    tail = S["L"] - S["shaft_from_end"]          # 33.9, shaft to far end
    head = S["shaft_from_end"]                   # 11.3, shaft to near end
    t = P.T_AL
    g_ = P.SIDE_GAP
    b = lambda n: f"{side}_{n}"  # noqa: E731

    # ---- hip yaw: servo in the torso, horn turns the yaw link
    case, horn = servo((yx, yy, P.YAW_HORN_FACE_Z), (0, 0, -1), (-s, 0, 0))
    add(b("hip_yaw_servo"), "torso", "servo", case, mass=S["mass_case"])
    add(b("hip_yaw_horn"), b("hip_yaw_link"), "horn", horn, mass=S["mass_horn"])

    zt = P.YAW_HORN_FACE_Z
    roll_back = yc + P.ROLL_FACE + P.CASE_BACK           # back of the roll servo case
    top = box(xc - hw - g_ - t, xc + hw + g_ + t, yy - 15, roll_back + 1.0, zt - t, zt)
    top = cut(top, *horn_holes((yx, yy, zt), "z", zt - t - 1, zt + 1),
              box(xc - 7, xc + 7, yc + 24, roll_back - 4, zt - t - 1, zt + 1))
    cheeks = []
    for sg in (-1, 1):
        x0 = xc + sg * (hw + g_)
        x1 = xc + sg * (hw + g_ + t)
        ch = box(x0, x1, yc + P.ROLL_FACE + P.CASE_FRONT, roll_back + 1.0, zc - head - 1.0, zt - t)
        ch = cut(ch, box(min(x0, x1) - 1, max(x0, x1) + 1, yc + 27, roll_back - 5,
                         zc - head + 5, zc + tail - 6))
        cheeks.append(ch)
    add(b("hip_yaw_bracket"), b("hip_yaw_link"), "aluminium", fuse(top, *cheeks))

    # ---- hip roll: servo on the yaw link, horn turns the roll link
    case, horn = servo((xc, yc + P.ROLL_FACE, zc), (0, -1, 0), (0, 0, 1))
    add(b("hip_roll_servo"), b("hip_yaw_link"), "servo", case, mass=S["mass_case"])
    add(b("hip_roll_horn"), b("hip_roll_link"), "horn", horn, mass=S["mass_horn"])
    y0 = yc + hw + g_
    plate = box(xc - 16.5, xc + 16.5, y0, y0 + t, zc - tail - 1.6, zc + 13.0)
    plate = cut(plate, *horn_holes((xc, y0, zc), "y", y0 - 1, y0 + t + 1),
                box(xc - 8, xc + 8, y0 - 1, y0 + t + 1, zc - tail + 4, zc - 16))
    add(b("hip_roll_bracket"), b("hip_roll_link"), "aluminium", plate)

    # ---- hip pitch: servo on the roll link, horn turns the thigh
    face = (P.CASE_FRONT + P.CASE_BACK) / 2.0   # case centred on xc
    xo = xc + s * face                 # horn face (outer)
    xi = xc - s * (P.IDLER_BACK - face)  # idler end (inner)
    case, horn = servo((xo, yc, zc), (s, 0, 0), (0, 0, -1))
    add(b("hip_pitch_servo"), b("hip_roll_link"), "servo", case, mass=S["mass_case"])
    add(b("hip_pitch_horn"), b("thigh"), "horn", horn, mass=S["mass_horn"])

    z_base = zk + tail                 # top end of the knee servo case
    arm_x = ((xo, xo + s * t), (xi, xi - s * t))     # (inner face, outer face) of each arm
    arms = []
    for x0, x1 in arm_x:
        arm = bone_plate(x0, x1, yc, zc, z_base, 15.0, P.ARM_HALF_W, 11.0, 60.0, False)
        arm = cut(arm, teardrop_yz(x0, x1, yc, zc - 22, 6.0, z_base + 9, 3.0),
                  *horn_holes((x0, yc, zc), "x", min(x0, x1) - 1, max(x0, x1) + 1))
        arms.append(arm)
    xlo, xhi = sorted((xo + s * t, xi - s * t))
    base = box(xlo, xhi, yc - P.ARM_HALF_W, yc + P.ARM_HALF_W, z_base, z_base + 3.0)
    base = cut(base, box(xc - 9, xc + 9, yc - 6, yc + 6, z_base - 1, z_base + 4))
    thigh = fuse(*arms, base)
    add(b("thigh_bracket"), b("thigh"), "aluminium", thigh)

    # white thigh cover in front of the knee servo; it stays clear of the
    # circles that the hip pitch servo and the roll bracket sweep (r < 39 mm)
    zc0, zc1 = zk + 6.0, zc - 34.0
    cover = curved_cover(xc, xlo, xhi, yc - 26.0, zc0, zc1)
    # tabs reach the front edge of each arm and stop 0.3 mm short of it
    tabs = [cut(box(x0, x1, yc - 22.0, yc - 9.0, z_base + 3.3, zc1),
                bone_plate(x0, x1, yc, zc, z_base, 15.3, P.ARM_HALF_W + 0.3, 11.3, 59.7, False))
            for x0, x1 in arm_x]
    add(b("thigh_cover"), b("thigh"), "pla", fuse(cover, *tabs))
    add(b("hip_cap"), b("thigh"), "pla", joint_cap(xo + s * t, s, yc, zc), finish="accent")

    # ---- knee: servo on the thigh, horn turns the shank
    case, horn = servo((xo, yc, zk), (s, 0, 0), (0, 0, 1))
    add(b("knee_servo"), b("thigh"), "servo", case, mass=S["mass_case"])
    add(b("knee_horn"), b("shank"), "horn", horn, mass=S["mass_horn"])

    # ---- ankle pitch: horn on the shank, servo case on the ankle link
    case, horn = servo((xo, yc, za), (s, 0, 0), (0, 0, 1))
    add(b("ankle_pitch_servo"), b("ankle_link"), "servo", case, mass=S["mass_case"])
    add(b("ankle_pitch_horn"), b("shank"), "horn", horn, mass=S["mass_horn"])

    arms = []
    for x0, x1 in arm_x:
        arm = bone_plate(x0, x1, yc, zk, za, 15.0, 15.0, 10.0, 170.0, True)
        arm = cut(arm, teardrop_yz(x0, x1, yc, zk - 22, 6.0, za + 22, 3.5),
                  *horn_holes((x0, yc, zk), "x", min(x0, x1) - 1, max(x0, x1) + 1),
                  *horn_holes((x0, yc, za), "x", min(x0, x1) - 1, max(x0, x1) + 1))
        arms.append(arm)
    zb = 0.5 * ((za + math.hypot(tail, hw)) + (zk - math.hypot(tail, hw)))
    bar = box(xo, xi, yc - 9.0, yc + 9.0, zb - 2.0, zb + 2.0)
    shank = fuse(*arms, bar)
    add(b("shank_bracket"), b("shank"), "aluminium", shank)

    # shin guard, kept outside the circles swept by the knee and ankle servos
    zs0, zs1 = za + 31.0, zk - 35.0
    guard = curved_cover(xc, xlo, xhi, yc - 30.0, zs0, zs1)
    tabs = [cut(box(x0, x1, yc - 26.0, yc - 7.0, zs0, zs1),
                bone_plate(x0, x1, yc, zk, za, 15.3, 15.3, 10.3, 169.7, True))
            for x0, x1 in arm_x]
    add(b("shin_guard"), b("shank"), "pla", fuse(guard, *tabs))
    add(b("knee_cap"), b("shank"), "pla", joint_cap(xo + s * t, s, yc, zk), finish="accent")
    add(b("ankle_cap"), b("shank"), "pla", joint_cap(xo + s * t, s, yc, za), finish="accent")

    # ---- ankle link: plate between the ankle pitch servo and the roll horn
    y0 = ya + hw + g_
    plate = box(xa - 16.5, xa + 16.5, y0, y0 + t, za - 13.0, za + tail + 1.6)
    plate = cut(plate, *horn_holes((xa, y0, za), "y", y0 - 1, y0 + t + 1),
                box(xa - 8, xa + 8, y0 - 1, y0 + t + 1, za + 16, za + tail - 4))
    add(b("ankle_bracket"), b("ankle_link"), "aluminium", plate)

    # ---- ankle roll: horn on the ankle link, servo case on the foot
    case, horn = servo((xa, ya + P.ROLL_FACE, za), (0, -1, 0), (0, 0, -1))
    add(b("ankle_roll_servo"), b("foot"), "servo", case, mass=S["mass_case"])
    add(b("ankle_roll_horn"), b("ankle_link"), "horn", horn, mass=S["mass_horn"])

    # ---- foot
    z_top = P.SOLE_Z0 + P.SOLE_T
    x0, x1 = xa - P.SOLE_HALF_W, xa + P.SOLE_HALF_W
    y0, y1 = ya - P.SOLE_FRONT, ya + P.SOLE_BACK
    rubber_t = 1.0
    r_toe, r_heel = P.TOE_R, P.HEEL_R

    def outline(z0, z1):
        """Sole plan shape: round toe, tighter heel, arch on the inner edge."""
        o = box(x0, x1, y0, y1, z0, z1)
        o = o.fillet(r_toe, [e for e in o.Edges() if abs(e.tangentAt(0.5).z) > 0.99
                             and abs(e.Center().y - y0) < 1e-6])
        o = o.fillet(r_heel, [e for e in o.Edges() if abs(e.tangentAt(0.5).z) > 0.99
                              and abs(e.Center().y - y1) < 1e-6])
        x_arch = xa - s * (P.SOLE_HALF_W + P.ARCH_R - P.ARCH_DEPTH)
        return cut(o, cyl((x_arch, ya + 2.0, 0), "z", P.ARCH_R, z0 - 1, z1 + 1))

    windows = [rbox(cx - 9, cx + 9, cy - 12, cy + 12, P.SOLE_Z0, z_top + 4, 5.0)
               for cx in (xa - 28, xa + 28) for cy in (ya - 32, ya + 2)]
    sole = cut(outline(P.SOLE_Z0 + rubber_t, z_top), *windows)
    add(b("sole"), b("foot"), "pla", sole, finish="dark")
    toe = outline(z_top, z_top + 2.0).intersect(box(x0 - 1, x1 + 1, y0 - 1, y0 + 8.0,
                                                    z_top - 1, z_top + 3)).clean()
    add(b("toe_cap"), b("foot"), "pla", toe, finish="accent")
    # four rubber pads under the sole corners; each is its own collision
    # geom, so the foot rests on four small patches instead of one big plate.
    # Each pad follows the sole's corner radius at its own corner.
    pw, pl = P.PAD_W, P.PAD_L
    for fb, (ya0, ya1), yr, r_c in (("front", (y0, y0 + pl), y0, r_toe),
                                    ("back", (y1 - pl, y1), y1, r_heel)):
        x_out, x_in = (x1, x0) if s > 0 else (x0, x1)
        for io, xr in (("out", x_out), ("in", x_in)):
            xa0, xa1 = (xr - pw, xr) if xr == x1 else (xr, xr + pw)
            pad = box(xa0, xa1, ya0, ya1, P.SOLE_Z0, P.SOLE_Z0 + rubber_t).intersect(
                outline(P.SOLE_Z0 - 1, P.SOLE_Z0 + rubber_t + 1)).clean()
            far = [e for e in pad.Edges() if abs(e.tangentAt(0.5).z) > 0.99
                   and math.hypot(e.Center().x - xr, e.Center().y - yr) > r_c + 0.5]
            pad = pad.fillet(1.5, far)
            add(b(f"sole_pad_{fb}_{io}"), b("foot"), "rubber", pad)

    y_case0 = ya + P.ROLL_FACE + P.CASE_FRONT
    y_case1 = ya + P.ROLL_FACE + P.CASE_BACK
    z_case_bot = za - tail
    seat = box(xa - hw - g_ - t, xa + hw + g_ + t, y_case0 - 0.5, y_case1 + 3.0, z_top, z_case_bot)
    cheeks = []
    for sg in (-1, 1):
        cx0 = xa + sg * (hw + g_)
        cx1 = xa + sg * (hw + g_ + t)
        ch = box(cx0, cx1, y_case0, y_case1, z_case_bot, za - 4.0)
        ch = cut(ch, box(min(cx0, cx1) - 1, max(cx0, cx1) + 1, y_case0 + 6, y_case1 - 6,
                         z_case_bot + 6, za - 10))
        cheeks.append(ch)
    seat = cut(seat, box(xa - 8, xa + 8, y_case0 + 4, y_case1 - 4, z_top - 1, z_case_bot - 3))
    add(b("ankle_seat"), b("foot"), "pla", fuse(seat, *cheeks), finish="dark")


def build_torso():
    """Rounded pod on a graphite base: smoked face band with a light strip in
    front, an arched carry handle on top and accent discs on the flanks."""
    xm = P.MID_X
    W = P.TORSO_HALF_W
    y0, y1 = P.TORSO_Y
    ym = 0.5 * (y0 + y1)
    w = P.POD_WALL
    rs, rt = P.POD_R_SIDE, P.POD_R_TOP
    z_pelvis = P.PELVIS_Z
    z_case = P.YAW_HORN_FACE_Z + P.CASE_FRONT        # yaw servo case bottom
    z_mid = P.YAW_HORN_FACE_Z + P.CASE_BACK          # yaw servo case top
    z_top = P.POD_TOP

    def pod(grow, z0, z1, top=True):
        return rbox(xm - W - grow, xm + W + grow, y0 - grow, y1 + grow, z0, z1,
                    rs + grow, (rt + grow) if top else 0.0)

    yaw_axes = [(g["yaw_x"], g["yaw_y"]) for g in P.LEGS.values()]
    pelvis = pod(0.0, z_pelvis, z_case, top=False)
    pelvis = cut(pelvis, *[cyl((x, y, 0), "z", 6.0, z_pelvis - 1, z_case + 1) for x, y in yaw_axes],
                 *[rbox(xm + sg * 30, xm + sg * 6, y0 + 12, y1 - 12, z_pelvis - 1, z_case + 1, 4.0)
                   for sg in (-1, 1)])
    add("pelvis_plate", "torso", "pla", pelvis, finish="dark")

    inner = rbox(xm - W + w, xm + W - w, y0 + w, y1 - w, z_case - 1, z_top - w, rs - w, rt - w)
    shell = cut(pod(0.0, z_case, z_top), inner)
    # cooling slots low on the back, out of sight from the front
    for k in range(-3, 4):
        xk = xm + 20 * k
        shell = cut(shell, box(xk - 5, xk + 5, y1 - w - 1, y1 + 1, z_case + 13, z_case + 21),
                    *[cyl((xk, y1 - w - 1, zz), "y", 5.0, y1 - w - 1, y1 + 1)
                      for zz in (z_case + 13, z_case + 21)])
    add("torso_shell", "torso", "pla", shell)

    band = pod(1.0, P.VISOR_Z[0], P.VISOR_Z[1], top=False).intersect(
        box(xm - W - 2, xm + W + 2, y0 - 2, y0 + rs + 6, P.VISOR_Z[0], P.VISOR_Z[1]))
    add("visor", "torso", "pla", cut(band, pod(0.0, z_case, z_top)).clean(), finish="visor")
    zl = 0.5 * (P.VISOR_Z[0] + P.VISOR_Z[1])
    led = pod(1.6, zl - 2.0, zl + 2.0, top=False).intersect(
        box(xm - 60, xm + 60, y0 - 3, y0 + 4, zl - 2.0, zl + 2.0))
    add("light_strip", "torso", "pla", cut(led, pod(1.0, zl - 3, zl + 3, top=False)).clean(),
        finish="accent")

    # arched handle across the top (a ring segment around the Y axis)
    r_o, r_i = P.HANDLE_R, P.HANDLE_R - 7.0
    zr = z_top - 12.0
    ring = cut(cyl((xm, ym - 7.0, zr), "y", r_o, ym - 7.0, ym + 7.0),
               cyl((xm, ym - 8.0, zr), "y", r_i, ym - 8.0, ym + 8.0))
    ring = ring.intersect(box(xm - r_o - 1, xm + r_o + 1, ym - 8, ym + 8,
                              z_top - 6.0, zr + r_o + 1))
    add("handle", "torso", "pla", cut(ring.clean(), pod(0.0, z_case, z_top)), finish="dark")

    for sg, name in ((-1, "left"), (1, "right")):
        xs = xm + sg * W
        disc = cyl((xs, ym, P.VISOR_Z[0] - 18.0), "x", 15.0, xs - sg * 8.0, xs + sg * 2.0)
        add(f"flank_disc_{name}", "torso", "pla", cut(disc, pod(0.0, z_case, z_top)),
            finish="accent")

    mid = rbox(xm - W + w + 0.5, xm + W - w - 0.5, y0 + w + 0.5, y1 - w - 0.5,
               z_mid, z_mid + 2.5, rs - w - 0.5)
    mid = cut(mid, *[cyl((x, y, 0), "z", 5.0, z_mid - 1, z_mid + 4) for x, y in yaw_axes])
    add("mid_plate", "torso", "pla", mid, finish="dark")

    bx, by, bz = P.BATTERY["size"]
    yb = P.BATTERY_Y
    zb = z_mid + 2.5 + bz
    add("battery", "torso", "battery",
        box(xm - bx / 2, xm + bx / 2, yb - by / 2, yb + by / 2, z_mid + 2.5, zb),
        mass=P.BATTERY["mass"])

    # electronics deck on four posts above the battery
    ze = zb + 2.0
    posts = [cyl((xm + sx * 70, ym + sy * 18, 0), "z", 3.0, z_mid + 2.5, ze)
             for sx in (-1, 1) for sy in (-1, 1)]
    deck = rbox(xm - 78, xm + 78, ym - 24, ym + 24, ze, ze + 2.5, 8.0)
    add("deck_plate", "torso", "pla", fuse(deck, *posts), finish="dark")
    ze += 2.5
    pcb = box(xm - 45, xm + 45, P.PCB_Y - 22, P.PCB_Y + 22, ze + 4, ze + 5.6)
    standoffs = [cyl((xm + sx * 40, P.PCB_Y + sy * 17, 0), "z", 2.0, ze, ze + 4)
                 for sx in (-1, 1) for sy in (-1, 1)]
    teensy = box(xm - 30.5, xm + 30.5, P.PCB_Y - 9, P.PCB_Y + 9, ze + 5.6, ze + 9.6)
    imu = box(xm + 33, xm + 43, P.PCB_Y - 8, P.PCB_Y + 8, ze + 5.6, ze + 7.6)
    add("control_board", "torso", "pcb", fuse(pcb, *standoffs, teensy, imu),
        mass=P.ELECTRONICS_MASS)


# ---------------------------------------------------------------- export
def tess(shape, tol=0.05, ang=0.25):
    verts, tris = shape.tessellate(tol, ang)
    v = np.array([[p.x, p.y, p.z] for p in verts])
    f = np.array(tris, dtype=np.int64)
    m = trimesh.Trimesh(v, f, process=True)
    m.merge_vertices()
    trimesh.repair.fix_normals(m)
    return m


def mirror_check(tol=1e-3):
    """Every right-leg part must be the mirror image of its left twin. The
    mirror plane is midway between the two legs' hip axes; the ankle axes of
    the kinematic data are 0.65 mm off that plane, so parts placed on the
    ankle are mirrored about the ankles' own midplane instead. Volumes in mm^3."""
    g = P.LEGS
    planes = (0.5 * (g["left"]["hip_x"] + g["right"]["hip_x"]),
              0.5 * (g["left"]["ankle_x"] + g["right"]["ankle_x"]))
    shapes = {p["name"]: p["shape"] for p in PARTS}
    worst = 0.0
    for name, left in shapes.items():
        if not name.startswith("left_"):
            continue
        right = shapes["right_" + name[5:]]
        diff = min(left.mirror("YZ", (x, 0, 0)).cut(right).Volume() for x in planes)
        worst = max(worst, diff)
        if diff > tol:
            raise SystemExit(f"{name}: right twin is not its mirror image ({diff:.1f} mm^3)")
    print(f"mirror check: all {sum(n.startswith('left_') for n in shapes)} leg parts "
          f"mirrored (largest difference {worst:.2g} mm^3)")


def main():
    for side in ("left", "right"):
        build_leg(side)
    build_torso()
    mirror_check()

    frames = body_frames_mm()               # body -> (R, p) in mm, world frame
    mesh_dir = os.path.join(ROOT, "assets", "meshes")
    step_dir = os.path.join(HERE, "step", "parts")
    os.makedirs(mesh_dir, exist_ok=True)
    os.makedirs(step_dir, exist_ok=True)
    for d in (mesh_dir, step_dir):
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))

    asm = cq.Assembly(name="GO2B")
    out = []
    for part in PARTS:
        shape = part["shape"]
        name = part["name"]
        if not shape.isValid():
            raise SystemExit(f"invalid solid: {name}")
        cq.exporters.export(cq.Workplane().add(shape), os.path.join(step_dir, name + ".step"))
        asm.add(shape, name=name, color=cq.Color(*part["color"]))

        m = tess(shape)
        if not m.is_watertight:
            raise SystemExit(f"mesh not watertight: {name}")
        R, p = frames[part["body"]]
        local = (m.vertices - p) @ R           # world mm -> body mm
        lm = trimesh.Trimesh(local * 1e-3, m.faces, process=False)
        lm.export(os.path.join(mesh_dir, name + ".stl"))

        vol = abs(lm.volume)                  # m^3
        if part["mass"] is not None:
            mass = part["mass"]
        else:
            mass = vol * 1e9 * P.DENSITY[part["material"]]
        lm.density = mass / vol
        out.append(dict(
            name=name, body=part["body"], material=part["material"], finish=part["finish"],
            rgba=part["color"],
            mass=mass, com=lm.center_mass.tolist(),
            inertia=lm.moment_inertia.tolist(),        # about the CoM, body axes
            volume_cm3=vol * 1e6,
        ))
    asm.save(os.path.join(HERE, "step", "go2b_assembly.step"))

    with open(os.path.join(HERE, "parts.json"), "w") as f:
        json.dump(dict(parts=out), f, indent=1)

    total = sum(p["mass"] for p in out)
    print(f"{len(out)} parts, total mass {total:.3f} kg")


if __name__ == "__main__":
    main()
