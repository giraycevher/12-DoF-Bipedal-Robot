"""The MuJoCo model must be exactly the CAD export: same parts, same masses,
mirrored legs, and no parts inside each other in the zero pose."""
import json

import numpy as np
import pytest

from config.parameters import PROJECT_ROOT

mujoco = pytest.importorskip("mujoco")

PARTS = json.loads((PROJECT_ROOT / "cad" / "parts.json").read_text())["parts"]


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "robot_walk.xml"))


def test_every_part_is_a_mesh_geom(model):
    for p in PARTS:
        assert (PROJECT_ROOT / "assets" / "meshes" / f"{p['name']}.stl").is_file()
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p["name"])
        assert gid >= 0, p["name"]
        assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
        assert model.body(model.geom_bodyid[gid]).name == p["body"]


def test_mass_matches_cad(model):
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    assert abs(model.body_subtreemass[tid] - sum(p["mass"] for p in PARTS)) < 1e-6


def test_legs_have_the_same_parts_and_masses():
    left = {p["name"][5:]: p["mass"] for p in PARTS if p["name"].startswith("left_")}
    right = {p["name"][6:]: p["mass"] for p in PARTS if p["name"].startswith("right_")}
    assert left.keys() == right.keys()
    for k in left:
        assert abs(left[k] - right[k]) < 1e-9, k


def test_feet_collide_only_through_the_rubber_pads(model):
    for side in ("left", "right"):
        foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot")
        colliding = sorted(model.geom(g).name for g in range(model.ngeom)
                           if model.geom_bodyid[g] == foot and model.geom_contype[g])
        assert colliding == sorted(f"{side}_sole_pad_{fb}_{io}_col"
                                   for fb in ("front", "back") for io in ("in", "out"))


def test_no_parts_overlap_in_the_zero_pose():
    pytest.importorskip("trimesh")
    pytest.importorskip("manifold3d")
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "cad"))
    from check_interference import Checker
    ck = Checker(str(PROJECT_ROOT / "robot_walk.xml"))
    assert ck.overlaps(None, None, tol=1e-9) == []
    assert np.isfinite(ck.m.body_mass).all()
