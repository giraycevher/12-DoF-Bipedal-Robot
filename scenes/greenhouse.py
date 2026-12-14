"""
scenes/greenhouse.py
====================
Procedural tomato greenhouse for the biped: Venlo-style glasshouse, raised
beds under white mulch film, high-wire tomato plants with fruit trusses,
pipe-rail heating pipes along the aisles, a concrete main path, harvest
crates and a pipe-rail trolley.

Everything is generated from a seed (meshes as OBJ, textures as PNG) into
assets/greenhouse/, and `build_scene()` writes robot_greenhouse.xml next to
robot_walk.xml: the robot model is copied unchanged and the greenhouse is
added as static, visual-only geoms. The robot touches only the floor plane,
so the dynamics are exactly those of robot_walk.xml.

Scale: the robot is ~0.3 m tall. The greenhouse is built at real size
(plants ~1.9 m, gutter 3 m), so the robot walks through it like a small
inspection robot would.

Layout (world frame of robot_walk.xml: x lateral, the robot starts at the
origin facing -y):

    aisles  x = -1.2, 0.0, 1.2, 2.4      (robot uses x = 0 and x = 1.2)
    beds    x = -1.8, -0.6, 0.6, 1.8, 3.0
    north block of rows   y = +1.55 ... -1.50
    concrete main path    y = -1.55 ... -2.35   (centre -1.95)
    south block of rows   y = -2.40 ... -5.00

    python -m scenes.greenhouse          # build and print a summary
"""

import math
import os
import time
import xml.etree.ElementTree as ET

import numpy as np

from config.parameters import PROJECT_ROOT
from scenes import meshgen as mg
from scenes import textures as tx

# ----------------------------------------------------------------------
#  layout
# ----------------------------------------------------------------------
AISLES_X = (-1.2, 0.0, 1.2, 2.4)
BEDS_X = (-1.8, -0.6, 0.6, 1.8, 3.0)
NORTH_Y = (1.55, -1.50)
SOUTH_Y = (-2.40, -5.00)
PATH_Y = (-1.55, -2.35)
PATH_CENTRE_Y = -1.95
WALL_X = (-2.4, 3.6)
WALL_Y = (1.95, -5.40)
GUTTER_Z = 3.0
RIDGE_Z = 3.75
BED_HALF_W = 0.24
BED_H = 0.16
ROW_OFFSET = 0.11            # plant rows at bed centre +- this
PLANT_SPACING = 0.42
WIRE_Z = 2.35
PIPE_GAUGE = 0.55            # pipe-rail track width
PIPE_Z = 0.10
PIPE_R = 0.026

OUT_DIR = PROJECT_ROOT / "assets" / "greenhouse"
XML_OUT = PROJECT_ROOT / "robot_greenhouse.xml"
XML_SRC = PROJECT_ROOT / "robot_walk.xml"
VERSION = "1"                # bump to force a rebuild of cached assets


def bed_profile(n=15):
    """Cross section of a raised bed under film: flat-topped ridge (x, z)."""
    x = np.linspace(-1.0, 1.0, n)
    z = BED_H * np.clip(1.0 - np.abs(x) ** 4, 0, 1) ** 0.5
    prof = np.stack([x * BED_HALF_W, z], -1)
    skirt_l = [[-BED_HALF_W - 0.03, -0.004]]
    skirt_r = [[BED_HALF_W + 0.03, -0.004]]
    return np.vstack([skirt_l, prof, skirt_r])


def bed_height(dx):
    """Film surface height at lateral offset dx from the bed centre."""
    u = np.clip(np.abs(dx) / BED_HALF_W, 0, 1)
    return BED_H * np.clip(1.0 - u ** 4, 0, 1) ** 0.5


# ----------------------------------------------------------------------
#  tomato plant
# ----------------------------------------------------------------------
def tomato_plant(rng, height=1.85):
    """One high-wire tomato plant, base at the origin, stem lowered toward -y.

    Returns a dict of Mesh by material name."""
    m = {k: mg.Mesh() for k in ("stem", "leaf", "string", "red", "orange", "green",
                                "flower")}
    # stem: leaning part (lowered stem) then vertical
    lean = rng.uniform(0.30, 0.42)
    k_nodes = int(height / 0.078)
    zs = np.linspace(0.0, height, k_nodes * 3 + 1)
    pts = []
    side = np.array([1.0, 0.0, 0.0])
    for i, z in enumerate(zs):
        f = np.clip(z / 0.45, 0, 1)
        y = -lean * (1 - (1 - f) ** 2) if z < 0.45 else -lean
        zig = 0.006 * math.sin(math.pi * i / 3.0) * (z > 0.3)
        pts.append([zig * side[0] + rng.normal(0, 0.0007), y, z * (0.55 + 0.45 * f)])
    P = np.array(pts)
    # re-space the vertical coordinate so the lean part is shorter in z
    radius = np.linspace(0.011, 0.0055, len(P))
    mg.tube(m["stem"], P, radius, sides=7, uv_scale=(4.0, 1.0))
    top = P[-1]

    # support string: wraps around the stem, continues to the wire
    zz = np.linspace(P[0, 2] + 0.02, WIRE_Z - BED_H, 60)
    sp = []
    for z in zz:
        j = int(np.clip(np.searchsorted(P[:, 2], z), 0, len(P) - 1))
        c = P[j] if z <= top[2] else top + np.array([0, 0, z - top[2]])
        a = z / 0.22 * 2 * math.pi
        sp.append(c + 0.012 * np.array([math.cos(a), math.sin(a), 0.0]))
    mg.tube(m["string"], np.array(sp), 0.0014, sides=4)

    # nodes: leaves above the deleafed zone, fruit trusses every third node
    node_idx = np.arange(3, len(P), 3)
    phyllo = rng.uniform(0, 2 * math.pi)
    deleaf = rng.uniform(0.62, 0.75) * height / 1.85
    z_top = P[-1, 2]
    for n, j in enumerate(node_idx):
        node = P[j]
        z = node[2]
        psi = phyllo + 2.399 * n                 # 137.5 deg phyllotaxis
        if z > deleaf:
            age = np.clip((z_top - z) / 0.55, 0.35, 1.0)    # young leaves near the top
            _compound_leaf(m["leaf"], m["stem"], node, psi, rng, scale=age)
        if n % 3 == 1 and 0.30 < z < z_top - 0.12:
            if z < 0.42 * height / 1.85:
                continue                          # already harvested
            ripe = np.clip(1.35 - z / (0.75 * height), 0, 1) + rng.normal(0, 0.08)
            _truss(m, node, psi + math.pi + rng.normal(0, 0.4), rng, ripe,
                   flowers=z > z_top - 0.35)
    return m


def _compound_leaf(leaf, stem, node, psi, rng, scale=1.0):
    L = rng.uniform(0.34, 0.44) * scale
    h = np.array([math.cos(psi), math.sin(psi), 0.0])
    s = np.linspace(0.0, 1.0, 12)
    droop = rng.uniform(0.55, 0.8)
    R = (node[None, :] + (L * 0.92 * s)[:, None] * h[None, :]
         + (L * (0.42 * s - droop * s ** 2))[:, None] * np.array([0, 0, 1.0])[None, :])
    mg.tube(stem, R, np.linspace(0.0032, 0.0012, len(R)) * (0.6 + 0.4 * scale), sides=5)
    T = mg.tangents(R)
    side = np.cross(np.array([0, 0, 1.0]), h)
    lf = rng.uniform(0.075, 0.095) * (0.55 + 0.45 * scale)
    for sp in (0.28, 0.48, 0.68, 0.86):
        i = int(sp * (len(R) - 1))
        o = R[i]
        tv = T[i]
        size = lf * (0.75 + 0.3 * math.sin(math.pi * sp))
        for sgn in (-1, 1):
            d = 0.55 * tv + sgn * 0.85 * side + np.array([0, 0, -0.15])
            mg.leaflet(leaf, o, d, tv, size, size * 0.5, rng, lobes=0.12,
                       curl=rng.uniform(0.15, 0.35))
            d2 = 0.3 * tv + sgn * 0.9 * side
            j = min(len(R) - 1, i + 1)
            mg.leaflet(leaf, R[j], d2, tv, size * 0.32, size * 0.16, rng, nu=4, nv=3)
    mg.leaflet(leaf, R[-1], T[-1] + np.array([0, 0, -0.1]), side, lf * 1.05, lf * 0.55,
               rng, lobes=0.15)


def _truss(m, node, psi, rng, ripe, flowers=False):
    h = np.array([math.cos(psi), math.sin(psi), 0.0])
    # peduncle: out, then hanging down under the fruit weight
    s = np.linspace(0, 1, 10)
    ped = (node[None, :] + (0.05 * np.sin(s * math.pi / 2))[:, None] * h
           + (0.012 * s - 0.07 * s ** 2.5)[:, None] * np.array([0, 0, 1.0]))
    mg.tube(m["stem"], ped, 0.0028, sides=5)
    p = ped[-1]
    side = np.cross(np.array([0, 0, 1.0]), h)
    n_f = rng.integers(4, 7)
    for k in range(n_f):
        p = p + 0.026 * h + 0.012 * side * (1 if k % 2 else -1) + np.array([0, 0, -0.006])
        r = rng.uniform(0.022, 0.030) * (1.0 - 0.05 * k)
        if flowers and k >= 2:
            mg.calyx(m["flower"], p + np.array([0, 0, -0.008]), 0.011, rng, sepals=5)
            continue
        rk = float(np.clip(ripe - 0.08 * k, 0, 1))
        mat = "red" if rk > 0.7 else ("orange" if rk > 0.35 else "green")
        if flowers:
            mat, r = "green", r * 0.55
        c = p + np.array([0, 0, -r * 0.95 - 0.006])
        mg.tube(m["stem"], np.array([p, c + np.array([0, 0, r * 0.8])]), 0.0015, sides=4)
        top = mg.fruit(m[mat], c, r, rng)
        mg.calyx(m["leaf"], top + np.array([0, 0, 0.001]), r * 0.55, rng)


# ----------------------------------------------------------------------
#  structures
# ----------------------------------------------------------------------
def build_meshes(rng, plant_variants=4):
    meshes = {}

    # beds (film) with planting holes and drip lines
    film, holes, drip = mg.Mesh(), mg.Mesh(), mg.Mesh()
    plants = []                                 # (x, y, variant, yaw)
    prof = bed_profile()
    for block in (NORTH_Y, SOUTH_Y):
        y0, y1 = block
        ys = np.arange(y1, y0 + 1e-6, 0.04)
        for bx in BEDS_X:
            noise = 0.0035 * np.sin(ys[:, None] * rng.uniform(18, 26)
                                    + rng.uniform(0, 6.3, len(prof))[None, :]) \
                * np.sin(np.linspace(0, math.pi, len(prof)))[None, :]
            pr = prof + np.array([bx, 0.0])
            mg.loft(film, pr, ys, z_noise=noise, uv_scale=1.0)
            for ye, sgn in ((y0, 1), (y1, -1)):     # end caps
                ring = np.stack([pr[:, 0], np.full(len(pr), ye), pr[:, 1]], -1)
                c = np.array([bx, ye, 0.0])
                verts = np.vstack([c[None], ring])
                fs = [(0, k + 1, k + 2) if sgn > 0 else (0, k + 2, k + 1)
                      for k in range(len(pr) - 1)]
                film.add(verts, verts[:, [0, 2]], fs)
            for r_i, dx in enumerate((-ROW_OFFSET, ROW_OFFSET)):
                stagger = 0.5 * PLANT_SPACING * r_i
                yp = np.arange(y0 - 0.20 - stagger, y1 + 0.15, -PLANT_SPACING)
                zb = float(bed_height(dx))
                for y in yp:
                    p = np.array([bx + dx, y, zb])
                    mg.polygon_patch(holes, p, 0.045, rng, z=0.003)
                    plants.append((bx + dx, y, zb, int(rng.integers(plant_variants)),
                                   float(rng.normal(0, 0.25))))
                # drip line on the film next to the row, with stakes to each plant
                xd = bx + dx * 0.55
                line = np.stack([np.full(len(ys), xd) + 0.004 * np.sin(ys * 9),
                                 ys, bed_height(xd - bx) + 0.008 + 0 * ys], -1)
                mg.tube(drip, line, 0.008, sides=6)
                for y in yp:
                    a = np.array([xd, y + 0.05, float(bed_height(xd - bx)) + 0.01])
                    b = np.array([bx + dx, y + 0.01, zb + 0.03])
                    mg.tube(drip, mg.arc_points(a, b, -0.03, n=8), 0.0022, sides=4)
    meshes["film"], meshes["holes"], meshes["drip"] = film, holes, drip

    # pipe-rail heating pipes in every aisle, with supports
    pipes, blocks = mg.Mesh(), mg.Mesh()
    for ax in AISLES_X:
        for block in (NORTH_Y, SOUTH_Y):
            y_far, y_near = (block[0] - 0.05, block[1] + 0.05) if block is NORTH_Y else \
                (block[1] + 0.05, block[0] - 0.05)
            toward_path = -1 if block is NORTH_Y else 1      # direction to the main path
            for sx in (-1, 1):
                x = ax + sx * PIPE_GAUGE / 2
                ys = np.linspace(y_far, y_near, 40)
                straight = np.stack([np.full(40, x), ys, np.full(40, PIPE_Z)], -1)
                # 90 deg bend down into the floor at the main path end
                a = np.linspace(0, math.pi / 2, 8)[1:]
                rb = 0.07
                bend = np.stack([np.full(len(a), x),
                                 y_near + toward_path * rb * np.sin(a),
                                 PIPE_Z - rb + rb * np.cos(a)], -1)
                down = np.array([[x, y_near + toward_path * rb, -0.02]])
                mg.tube(pipes, np.vstack([straight, bend, down]), PIPE_R, sides=12,
                        uv_scale=(2.0, 1.0))
                for y in np.arange(y_far, y_near, 0.9 * toward_path)[1:]:
                    mg.box(blocks, (x, y, 0.035), (0.045, 0.04, 0.035))
                    mg.box(pipes, (x, y, PIPE_Z - PIPE_R - 0.012), (0.035, 0.012, 0.012))
            # U-bend at the far end
            a = np.linspace(0, math.pi, 16)
            yb = y_far + (-toward_path) * 0.0
            u = np.stack([ax - PIPE_GAUGE / 2 * np.cos(a),
                          yb + (-toward_path) * PIPE_GAUGE / 2 * np.sin(a),
                          np.full(len(a), PIPE_Z)], -1)
            mg.tube(pipes, u, PIPE_R, sides=12)
    meshes["pipes"], meshes["blocks"] = pipes, blocks

    # steel frame: posts, gutters, lattice trusses, roof bars, wall bars
    steel, alu = mg.Mesh(), mg.Mesh()
    gutters_x = (WALL_X[0], 0.6, WALL_X[1])
    post_y = (WALL_Y[0], -1.50, -2.40, WALL_Y[1])
    for gx in gutters_x:
        for py in post_y:
            mg.box(steel, (gx, py, GUTTER_Z / 2), (0.04, 0.04, GUTTER_Z / 2))
        # gutter: U profile along y
        prof = np.array([[-0.10, 0.06], [-0.09, -0.02], [-0.05, -0.06], [0.05, -0.06],
                         [0.09, -0.02], [0.10, 0.06]]) + np.array([gx, GUTTER_Z])
        ys = np.linspace(WALL_Y[1] - 0.1, WALL_Y[0] + 0.1, 2)
        mg.loft(alu, prof, ys)
        mg.loft(alu, prof[::-1] + np.array([0, -0.004]), ys)
    for py in post_y:
        for g0, g1 in zip(gutters_x[:-1], gutters_x[1:]):
            # lattice truss under the roof
            xs = np.linspace(g0, g1, 9)
            mg.tube(steel, np.stack([xs, np.full(9, py), np.full(9, GUTTER_Z - 0.06)], -1),
                    0.02, sides=6)
            mid = 0.5 * (g0 + g1)
            topz = GUTTER_Z - 0.06 + 0.45 * (1 - np.abs(xs - mid) / (0.5 * (g1 - g0)))
            mg.tube(steel, np.stack([xs, np.full(9, py), topz], -1), 0.016, sides=6)
            for k in range(8):
                a = np.array([xs[k], py, GUTTER_Z - 0.06])
                b = np.array([xs[k + 1], py, topz[k + 1]]) if k % 2 == 0 else \
                    np.array([xs[k], py, topz[k]])
                mg.tube(steel, np.array([a, b]), 0.008, sides=5)
    # Venlo roof: two ridges per span
    roof_pts = []
    xs_gut = np.linspace(gutters_x[0], gutters_x[-1], 9)    # gutter / ridge alternate
    for i in range(len(xs_gut) - 1):
        z0 = GUTTER_Z if i % 2 == 0 else RIDGE_Z
        z1 = RIDGE_Z if i % 2 == 0 else GUTTER_Z
        roof_pts.append(((xs_gut[i], z0), (xs_gut[i + 1], z1)))
    for (x0, z0), (x1, z1) in roof_pts:
        for y in np.arange(WALL_Y[1], WALL_Y[0] + 1e-6, 0.75):
            mg.tube(alu, np.array([[x0, y, z0], [x1, y, z1]]), 0.012, sides=4)
        if z1 == RIDGE_Z:
            mg.tube(alu, np.array([[x1, WALL_Y[1], z1], [x1, WALL_Y[0], z1]]), 0.025, sides=6)
    # walls
    for wx in WALL_X:
        for y in np.arange(WALL_Y[1], WALL_Y[0], 1.0):
            mg.tube(alu, np.array([[wx, y, 0], [wx, y, GUTTER_Z]]), 0.015, sides=4)
        mg.tube(alu, np.array([[wx, WALL_Y[1], 0.6], [wx, WALL_Y[0], 0.6]]), 0.02, sides=4)
    for wy in WALL_Y:
        for (x0, z0), (x1, z1) in roof_pts:          # gable bar
            mg.tube(alu, np.array([[x0, wy, z0], [x1, wy, z1]]), 0.015, sides=4)
        for x in np.arange(WALL_X[0], WALL_X[1] + 1e-6, 0.75):
            mg.tube(alu, np.array([[x, wy, 0], [x, wy, GUTTER_Z]]), 0.015, sides=4)
    # crop wires above every plant row
    wires = mg.Mesh()
    for bx in BEDS_X:
        for dx in (-ROW_OFFSET, ROW_OFFSET):
            for block in (NORTH_Y, SOUTH_Y):
                mg.tube(wires, np.array([[bx + dx, block[0] + 0.1, WIRE_Z],
                                         [bx + dx, block[1] - 0.1, WIRE_Z]]), 0.003, sides=4)
    meshes["steel"], meshes["alu"], meshes["wires"] = steel, alu, wires

    # floors (visual): ground cloth under the crop, concrete main path
    cloth, conc = mg.Mesh(), mg.Mesh()
    for y0, y1 in (NORTH_Y, SOUTH_Y):
        q = np.array([[WALL_X[0], y1 - 0.06, 0.0004], [WALL_X[1], y1 - 0.06, 0.0004],
                      [WALL_X[1], y0 + 0.40, 0.0004], [WALL_X[0], y0 + 0.40, 0.0004]])
        cloth.add(q, q[:, :2] / 2.0, [(0, 1, 2), (0, 2, 3)])
    q = np.array([[WALL_X[0], PATH_Y[1], 0.0006], [WALL_X[1], PATH_Y[1], 0.0006],
                  [WALL_X[1], PATH_Y[0], 0.0006], [WALL_X[0], PATH_Y[0], 0.0006]])
    conc.add(q, (q[:, :2] - [0, PATH_Y[1]]) / 0.8, [(0, 1, 2), (0, 2, 3)])
    # kerbs between the path and the crop area
    for yk in PATH_Y:
        mg.box(conc, (0.6, yk, 0.004), (3.0, 0.03, 0.004), uv_scale=1.0)
    meshes["cloth"], meshes["concrete"] = cloth, conc

    # props: harvest crates and a pipe-rail trolley
    crates_g, crates_b = mg.Mesh(), mg.Mesh()
    for i, (x, y, z, yaw) in enumerate([(2.05, -1.80, 0.0, 0.05), (2.05, -1.80, 0.30, -0.03),
                                         (2.05, -2.22, 0.0, 0.0), (1.95, -2.15, 0.30, 0.4),
                                         (-0.75, -1.85, 0.0, 1.5)]):
        _crate(crates_g if i % 2 == 0 else crates_b, np.array([x, y, z]), yaw)
    trolley = mg.Mesh()
    _trolley(trolley, crates_b, AISLES_X[0], -0.55)
    meshes["crates_green"], meshes["crates_blue"], meshes["trolley"] = crates_g, crates_b, trolley

    # yellow sticky traps hanging over the aisles
    traps, trap_wire = mg.Mesh(), mg.Mesh()
    for ax in AISLES_X:
        for y in (0.9, -0.6, -3.2, -4.4):
            c = np.array([ax + 0.25, y, 1.25])
            mg.box(traps, c, (0.002, 0.10, 0.125))
            mg.tube(trap_wire, np.array([c + [0, 0, 0.125], [ax + 0.25, y, WIRE_Z]]), 0.0012,
                    sides=3)
    meshes["traps"] = traps
    meshes["wires"].add(*trap_wire.arrays())

    # plant variants
    variants = [tomato_plant(np.random.default_rng(rng.integers(1 << 30)),
                             height=rng.uniform(1.75, 1.95))
                for _ in range(plant_variants)]
    return meshes, variants, plants


def _crate(mesh, base, yaw, size=(0.60, 0.40, 0.30)):
    """Vented harvest crate: floor, corner posts, top rim and side slats."""
    L, W, H = size
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0],
                  [0, 0, 1]])
    t = 0.008

    def b(c, h):
        mg.box(mesh, base + R @ np.asarray(c), h, R=R, uv_scale=2.0)
    b((0, 0, 0.008), (L / 2, W / 2, 0.008))
    for sx in (-1, 1):
        for sy in (-1, 1):
            b((sx * (L / 2 - 0.02), sy * (W / 2 - 0.02), H / 2), (0.02, 0.02, H / 2))
    for z in (0.06, 0.135, 0.21, H - 0.015):
        hh = 0.015 if z < H - 0.02 else 0.016
        b((0, W / 2 - t, z), (L / 2, t, hh))
        b((0, -W / 2 + t, z), (L / 2, t, hh))
        b((L / 2 - t, 0, z), (t, W / 2, hh))
        b((-L / 2 + t, 0, z), (t, W / 2, hh))


def _trolley(mesh, crate_mesh, ax, y):
    """Pipe-rail trolley parked on the heating pipes of aisle `ax`."""
    zt = PIPE_Z + PIPE_R + 0.035
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = np.array([ax + sx * PIPE_GAUGE / 2, y + sy * 0.38, PIPE_Z + PIPE_R + 0.02])
            P = np.array([c - [0.025, 0, 0], c + [0.025, 0, 0]])
            mg.tube(mesh, P, 0.035, sides=14, cap=True)
    for sx in (-1, 1):
        x = ax + sx * PIPE_GAUGE / 2
        mg.tube(mesh, np.array([[x, y - 0.45, zt], [x, y + 0.45, zt]]), 0.02, sides=6)
    for sy in (-0.45, 0.0, 0.45):
        mg.tube(mesh, np.array([[ax - PIPE_GAUGE / 2, y + sy, zt],
                                [ax + PIPE_GAUGE / 2, y + sy, zt]]), 0.016, sides=6)
    mg.box(mesh, (ax, y, zt + 0.025), (PIPE_GAUGE / 2 + 0.02, 0.45, 0.006))
    # push handle
    for sx in (-1, 1):
        x = ax + sx * 0.22
        mg.tube(mesh, np.array([[x, y + 0.45, zt], [x, y + 0.50, 0.95]]), 0.014, sides=6)
    mg.tube(mesh, np.array([[ax - 0.22, y + 0.50, 0.95], [ax + 0.22, y + 0.50, 0.95]]),
            0.016, sides=6)
    _crate(crate_mesh, np.array([ax, y - 0.12, zt + 0.031]), math.pi / 2)


# ----------------------------------------------------------------------
#  textures, materials, XML
# ----------------------------------------------------------------------
MATERIALS = {
    # name: (texture or None, rgba, specular, shininess, texrepeat, texuniform)
    "gh_grass": ("grass", "1 1 1 1", 0.05, 0.1, "0.3 0.3", "true"),
    "gh_concrete": ("concrete", "1 1 1 1", 0.08, 0.15, "1 1", "false"),
    "gh_cloth": ("cloth", "1 1 1 1", 0.15, 0.2, "1 1", "false"),
    "gh_film": ("film", "1 1 1 1", 0.45, 0.55, "1 1", "false"),
    "gh_soil": ("soil", "1 1 1 1", 0.02, 0.05, "1 1", "false"),
    "gh_leaf": ("leaf", "1 1 1 1", 0.25, 0.35, "1 1", "false"),
    "gh_stem": ("stem", "1 1 1 1", 0.15, 0.25, "1 1", "false"),
    "gh_red": ("tomato_red", "1 1 1 1", 0.7, 0.85, "1 1", "false"),
    "gh_orange": ("tomato_orange", "1 1 1 1", 0.7, 0.85, "1 1", "false"),
    "gh_green": ("tomato_green", "1 1 1 1", 0.6, 0.8, "1 1", "false"),
    "gh_flower": (None, "0.98 0.85 0.15 1", 0.1, 0.2, "1 1", "false"),
    "gh_string": (None, "0.92 0.90 0.82 1", 0.05, 0.1, "1 1", "false"),
    "gh_drip": (None, "0.06 0.06 0.06 1", 0.5, 0.6, "1 1", "false"),
    "gh_pipe": ("galvanized", "0.95 0.95 0.95 1", 0.65, 0.7, "1 1", "false"),
    "gh_steel": ("galvanized", "0.9 0.9 0.92 1", 0.55, 0.6, "1 1", "false"),
    "gh_alu": (None, "0.78 0.79 0.80 1", 0.6, 0.7, "1 1", "false"),
    "gh_block": ("concrete_plain", "1 1 1 1", 0.05, 0.1, "1 1", "false"),
    "gh_crate_green": ("crate_green", "1 1 1 1", 0.35, 0.4, "1 1", "false"),
    "gh_crate_blue": ("crate_blue", "1 1 1 1", 0.35, 0.4, "1 1", "false"),
    "gh_trolley": ("galvanized", "0.85 0.86 0.9 1", 0.6, 0.6, "1 1", "false"),
    "gh_trap": ("trap", "1 1 1 1", 0.3, 0.4, "1 1", "false"),
    "gh_wire": (None, "0.55 0.56 0.58 1", 0.6, 0.6, "1 1", "false"),
}

STATIC_MESHES = {   # mesh name -> material
    "film": "gh_film", "holes": "gh_soil", "drip": "gh_drip", "pipes": "gh_pipe",
    "blocks": "gh_block", "steel": "gh_steel", "alu": "gh_alu",
    "wires": "gh_wire", "cloth": "gh_cloth", "concrete": "gh_concrete",
    "crates_green": "gh_crate_green", "crates_blue": "gh_crate_blue",
    "trolley": "gh_trolley", "traps": "gh_trap",
}
PLANT_PARTS = {"stem": "gh_stem", "leaf": "gh_leaf", "string": "gh_string",
               "red": "gh_red", "orange": "gh_orange", "green": "gh_green",
               "flower": "gh_flower"}


def build_textures(rng, out):
    t = {}
    t["grass"] = tx.grass(os.path.join(out, "grass.png"), rng)
    t["concrete"] = tx.concrete(os.path.join(out, "concrete.png"), rng)
    t["concrete_plain"] = tx.concrete(os.path.join(out, "concrete_plain.png"), rng, n=256,
                                      joint=False)
    t["cloth"] = tx.ground_cloth(os.path.join(out, "cloth.png"), rng)
    t["film"] = tx.mulch_film(os.path.join(out, "film.png"), rng)
    t["soil"] = tx.soil(os.path.join(out, "soil.png"), rng)
    t["leaf"] = tx.leaf(os.path.join(out, "leaf.png"), rng)
    t["stem"] = tx.stem(os.path.join(out, "stem.png"), rng)
    t["tomato_red"] = tx.tomato(os.path.join(out, "tomato_red.png"), rng, 1.0)
    t["tomato_orange"] = tx.tomato(os.path.join(out, "tomato_orange.png"), rng, 0.5)
    t["tomato_green"] = tx.tomato(os.path.join(out, "tomato_green.png"), rng, 0.05)
    t["galvanized"] = tx.galvanized(os.path.join(out, "galvanized.png"), rng)
    t["trap"] = tx.sticky_trap(os.path.join(out, "trap.png"), rng)
    t["crate_green"] = tx.crate(os.path.join(out, "crate_green.png"), rng, (0.10, 0.45, 0.20))
    t["crate_blue"] = tx.crate(os.path.join(out, "crate_blue.png"), rng, (0.10, 0.30, 0.60))
    t["sky"] = tx.sky_cube(out, rng)
    return t


def _rel(path):
    """Path relative to the assets/ folder (meshdir = texturedir = assets)."""
    return os.path.relpath(path, PROJECT_ROOT / "assets").replace(os.sep, "/")


def write_xml(src_xml, dst_xml, textures, mesh_files, variant_files, plants):
    tree = ET.parse(src_xml)
    root = tree.getroot()
    comp = root.find("compiler")
    comp.set("texturedir", "assets")

    # drop the checker floor texture and the gradient skybox
    for asset in root.findall("asset"):
        for tex in list(asset.findall("texture")):
            if tex.get("type") == "skybox" or tex.get("name") == "groundplane":
                asset.remove(tex)
        for mat in list(asset.findall("material")):
            if mat.get("name") == "groundplane":
                asset.remove(mat)

    asset = ET.SubElement(root, "asset")
    sky = textures["sky"]
    ET.SubElement(asset, "texture", {
        "type": "skybox", "name": "gh_sky",
        "fileright": _rel(sky["right"]), "fileleft": _rel(sky["left"]),
        "fileup": _rel(sky["up"]), "filedown": _rel(sky["down"]),
        "filefront": _rel(sky["front"]), "fileback": _rel(sky["back"])})
    used = {v[0] for v in MATERIALS.values() if v[0]}
    for name in sorted(used):
        ET.SubElement(asset, "texture", {"type": "2d", "name": f"tex_{name}",
                                         "file": _rel(textures[name])})
    for mname, (tex, rgba, spec, shin, rep, uni) in MATERIALS.items():
        a = {"name": mname, "rgba": rgba, "specular": str(spec), "shininess": str(shin)}
        if tex:
            a.update(texture=f"tex_{tex}", texrepeat=rep, texuniform=uni)
        ET.SubElement(asset, "material", a)
    for name, f in mesh_files.items():
        ET.SubElement(asset, "mesh", {"name": f"gh_{name}", "file": _rel(f), "inertia": "shell"})
    for vi, parts in enumerate(variant_files):
        for part, f in parts.items():
            ET.SubElement(asset, "mesh", {"name": f"gh_plant{vi}_{part}", "file": _rel(f),
                                          "inertia": "shell"})

    world = root.find("worldbody")
    floor = world.find("geom[@name='floor']")
    floor.set("material", "gh_grass")
    floor.set("size", "40 40 0.05")
    for light in list(world.findall("light")):
        world.remove(light)
    # The sun travels with the robot (mode="trackcom", fixed direction), so the
    # shadow map covers the few metres around it at full resolution.
    torso = world.find("body[@name='torso']")
    torso.insert(0, ET.Element("light", {
        "name": "sun", "directional": "true", "castshadow": "true", "mode": "trackcom",
        "pos": "2.4 2.1 5", "dir": "-0.40 -0.35 -0.85",
        "diffuse": "0.50 0.48 0.43", "specular": "0.30 0.30 0.30"}))
    world.insert(0, ET.Element("light", {
        "name": "fill", "directional": "true", "castshadow": "false",
        "pos": "-3 -4 6", "dir": "0.35 0.45 -0.8",
        "diffuse": "0.16 0.17 0.19", "specular": "0 0 0"}))

    common = {"type": "mesh", "contype": "0", "conaffinity": "0", "group": "0"}
    for name in mesh_files:
        ET.SubElement(world, "geom", dict(common, name=f"gh_{name}", mesh=f"gh_{name}",
                                          material=STATIC_MESHES[name]))
    for k, (x, y, z, vi, yaw) in enumerate(plants):
        body = ET.SubElement(world, "body", {"name": f"plant{k}", "pos": f"{x:.3f} {y:.3f} {z:.3f}",
                                             "euler": f"0 0 {yaw:.3f}"})
        for part in variant_files[vi]:
            ET.SubElement(body, "geom", dict(common, mesh=f"gh_plant{vi}_{part}",
                                             material=PLANT_PARTS[part]))

    vis = root.find("visual")
    vis.find("headlight").attrib.update(
        {"diffuse": "0.14 0.14 0.14", "ambient": "0.33 0.33 0.35", "specular": "0.05 0.05 0.05"})
    vis.find("quality").attrib.update({"shadowsize": "8192", "offsamples": "4"})
    g = vis.find("global")
    g.attrib.update({"fovy": "50"})
    rgba = vis.find("rgba")
    rgba.attrib.update({"haze": "0.80 0.86 0.92 1", "fog": "0.82 0.87 0.92 1"})
    mp = vis.find("map")
    if mp is None:
        mp = ET.SubElement(vis, "map")
    mp.attrib.update({"znear": "0.005", "zfar": "60", "fogstart": "6", "fogend": "40",
                      "shadowclip": "0.30", "shadowscale": "0.6", "haze": "0.4"})
    ET.indent(tree, space="  ")
    tree.write(dst_xml, encoding="utf-8", xml_declaration=True)
    return dst_xml


def build_scene(seed=7, force=False, plant_variants=4, quiet=False):
    """Generate textures, meshes and robot_greenhouse.xml (cached by seed)."""
    stamp = OUT_DIR / f".built_{VERSION}_{seed}_{plant_variants}"
    if stamp.exists() and XML_OUT.exists() and not force:
        return str(XML_OUT)
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob(".built_*"):
        old.unlink()
    rng = np.random.default_rng(seed)
    textures = build_textures(rng, str(OUT_DIR))
    meshes, variants, plants = build_meshes(rng, plant_variants)
    mesh_files = {}
    for name, m in meshes.items():
        if m.n_faces:
            mesh_files[name] = m.write_obj(str(OUT_DIR / f"{name}.obj"))
    variant_files = []
    n_tri = sum(m.n_faces for m in meshes.values())
    for vi, parts in enumerate(variants):
        files = {}
        for part, m in parts.items():
            if m.n_faces:
                files[part] = m.write_obj(str(OUT_DIR / f"plant{vi}_{part}.obj"))
        variant_files.append(files)
    plant_tri = [sum(m.n_faces for m in parts.values()) for parts in variants]
    n_tri += sum(plant_tri[vi] for _, _, _, vi, _ in plants)
    write_xml(str(XML_SRC), str(XML_OUT), textures, mesh_files, variant_files, plants)
    stamp.write_text("ok\n")
    if not quiet:
        print(f"greenhouse   : {len(plants)} tomato plants ({plant_variants} variants), "
              f"{n_tri / 1e6:.2f} M triangles, built in {time.perf_counter() - t0:.1f} s")
    return str(XML_OUT)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--variants", type=int, default=4)
    args = ap.parse_args()
    path = build_scene(args.seed, force=True, plant_variants=args.variants)
    import mujoco
    model = mujoco.MjModel.from_xml_path(path)
    print(f"loaded       : {path}  ({model.ngeom} geoms, {model.nmesh} meshes)")
