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

COLORS = {
    "aluminium": (0.78, 0.80, 0.83, 1.0),
    "servo": (0.13, 0.13, 0.15, 1.0),
    "horn": (0.62, 0.64, 0.68, 1.0),
    "pla": (0.93, 0.46, 0.13, 1.0),
    "rubber": (0.10, 0.10, 0.10, 1.0),
    "battery": (0.20, 0.35, 0.70, 1.0),
    "pcb": (0.10, 0.45, 0.25, 1.0),
}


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


# ---------------------------------------------------------------- parts
PARTS = []


def add(name, body, material, shape, color=None, mass=None):
    PARTS.append(dict(name=name, body=body, material=material, shape=shape,
                      color=color or COLORS.get(material, COLORS["pla"]), mass=mass))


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
    arms = []
    for x0, x1 in ((xo, xo + s * t), (xi, xi - s * t)):
        arm = side_plate_yz(x0, x1, yc, zc, z_base, window=(z_base + 12, zc - 18, 5.0))
        arm = cut(arm, *horn_holes((x0, yc, zc), "x", min(x0, x1) - 1, max(x0, x1) + 1))
        arms.append(arm)
    xlo, xhi = sorted((xo + s * t, xi - s * t))
    base = box(xlo, xhi, yc - P.ARM_HALF_W, yc + P.ARM_HALF_W, z_base, z_base + 3.0)
    base = cut(base, box(xc - 9, xc + 9, yc - 6, yc + 6, z_base - 1, z_base + 4))
    add(b("thigh_bracket"), b("thigh"), "aluminium", fuse(*arms, base))

    # ---- knee: servo on the thigh, horn turns the shank
    case, horn = servo((xo, yc, zk), (s, 0, 0), (0, 0, 1))
    add(b("knee_servo"), b("thigh"), "servo", case, mass=S["mass_case"])
    add(b("knee_horn"), b("shank"), "horn", horn, mass=S["mass_horn"])

    # ---- ankle pitch: horn on the shank, servo case on the ankle link
    case, horn = servo((xo, yc, za), (s, 0, 0), (0, 0, 1))
    add(b("ankle_pitch_servo"), b("ankle_link"), "servo", case, mass=S["mass_case"])
    add(b("ankle_pitch_horn"), b("shank"), "horn", horn, mass=S["mass_horn"])

    arms = []
    for x0, x1 in ((xo, xo + s * t), (xi, xi - s * t)):
        arm = side_plate_yz(x0, x1, yc, zk, za, round_bot=True,
                            window=(za + 16, zk - 16, 5.0))
        arm = cut(arm,
                  *horn_holes((x0, yc, zk), "x", min(x0, x1) - 1, max(x0, x1) + 1),
                  *horn_holes((x0, yc, za), "x", min(x0, x1) - 1, max(x0, x1) + 1))
        arms.append(arm)
    zb = 0.5 * ((za + math.hypot(tail, hw)) + (zk - math.hypot(tail, hw)))
    bar = box(xlo, xhi, yc - 12.0, yc + 12.0, zb - 2.0, zb + 2.0)
    add(b("shank_bracket"), b("shank"), "aluminium", fuse(*arms, bar))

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
    sole = box(x0, x1, y0, y1, P.SOLE_Z0 + rubber_t, z_top)
    sole = sole.fillet(6.0, [e for e in sole.Edges()
                             if abs(e.Center().z - (P.SOLE_Z0 + rubber_t + z_top) / 2) < 1e-6])
    for cx in (xa - 28, xa + 28):
        for cy in (ya - 32, ya + 2):
            sole = cut(sole, box(cx - 9, cx + 9, cy - 12, cy + 12, P.SOLE_Z0, z_top + 1))
    add(b("sole"), b("foot"), "pla", sole)
    # four rubber pads under the sole corners; each is its own collision
    # geom, so the foot rests on four small patches instead of one big plate
    pw, pl = P.PAD_W, P.PAD_L
    for fb, (ya0, ya1) in (("front", (y0, y0 + pl)), ("back", (y1 - pl, y1))):
        for io, (xa0, xa1) in (("out", (x1 - pw, x1) if s > 0 else (x0, x0 + pw)),
                               ("in", (x0, x0 + pw) if s > 0 else (x1 - pw, x1))):
            pad = box(xa0, xa1, ya0, ya1, P.SOLE_Z0, P.SOLE_Z0 + rubber_t)
            pad = pad.fillet(6.0, [e for e in pad.Edges()
                                   if abs(e.Center().z - (P.SOLE_Z0 + rubber_t / 2)) < 1e-6])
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
    add(b("ankle_seat"), b("foot"), "pla", fuse(seat, *cheeks))


def build_torso():
    xm = P.MID_X
    W = P.TORSO_HALF_W
    y0, y1 = P.TORSO_Y
    t = P.T_PLA
    z_pelvis = P.PELVIS_Z
    z_case = P.YAW_HORN_FACE_Z + P.CASE_FRONT        # yaw servo case bottom
    z_mid = P.YAW_HORN_FACE_Z + P.CASE_BACK          # yaw servo case top
    z_top = z_mid + 2.5 + P.BATTERY["size"][2] + 2.5

    yaw_axes = [(g["yaw_x"], g["yaw_y"]) for g in P.LEGS.values()]
    pelvis = box(xm - W, xm + W, y0, y1, z_pelvis, z_case)
    pelvis = cut(pelvis, *[cyl((x, y, 0), "z", 6.0, z_pelvis - 1, z_case + 1) for x, y in yaw_axes],
                 *[box(xm + sg * 30, xm + sg * 6, y0 + 10, y1 - 10, z_pelvis - 1, z_case + 1)
                   for sg in (-1, 1)])
    add("pelvis_plate", "torso", "pla", pelvis)

    mid = box(xm - W + t, xm + W - t, y0 + t, y1 - t, z_mid, z_mid + 2.5)
    mid = cut(mid, *[cyl((x, y, 0), "z", 5.0, z_mid - 1, z_mid + 4) for x, y in yaw_axes])
    add("mid_plate", "torso", "pla", mid)

    walls = [box(xm - W, xm - W + t, y0, y1, z_case, z_top),
             box(xm + W - t, xm + W, y0, y1, z_case, z_top),
             box(xm - W, xm + W, y0, y0 + t, z_case, z_top),
             box(xm - W, xm + W, y1 - t, y1, z_case, z_top)]
    shell = fuse(*walls)
    # vents on the front and back walls
    for yy in ((y0 - 1, y0 + t + 1), (y1 - t - 1, y1 + 1)):
        for k in range(-3, 4):
            shell = cut(shell, box(xm + 22 * k - 6, xm + 22 * k + 6, yy[0], yy[1],
                                   z_mid + 6, z_top - 6))
    add("torso_shell", "torso", "pla", shell)
    add("top_plate", "torso", "pla", box(xm - W, xm + W, y0, y1, z_top, z_top + t))

    bx, by, bz = P.BATTERY["size"]
    yb = P.BATTERY_Y
    add("battery", "torso", "battery",
        box(xm - bx / 2, xm + bx / 2, yb - by / 2, yb + by / 2, z_mid + 2.5, z_mid + 2.5 + bz),
        mass=P.BATTERY["mass"])

    ze = z_top + t
    pcb = box(xm - 45, xm + 45, P.PCB_Y - 25, P.PCB_Y + 25, ze + 5, ze + 6.6)
    posts = [cyl((xm + sx * 40, P.PCB_Y + sy * 20, 0), "z", 2.0, ze, ze + 5)
             for sx in (-1, 1) for sy in (-1, 1)]
    teensy = box(xm - 30.5, xm + 30.5, P.PCB_Y - 9, P.PCB_Y + 9, ze + 6.6, ze + 10.6)
    imu = box(xm + 33, xm + 43, P.PCB_Y - 8, P.PCB_Y + 8, ze + 6.6, ze + 8.6)
    add("control_board", "torso", "pcb", fuse(pcb, *posts, teensy, imu),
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
            name=name, body=part["body"], material=part["material"], rgba=part["color"],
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
