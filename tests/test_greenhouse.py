"""Procedural greenhouse scene and the patrol route that walks through it."""
import math

import numpy as np
import pytest

from config.parameters import SimConfig
from scenes import greenhouse as gh
from scenes import textures
from scenes.meshgen import Mesh, leaflet
from scenes.scenario import GreenhousePatrol, _end_of


@pytest.fixture(scope="module")
def patrol():
    return GreenhousePatrol(SimConfig().robot)


def test_spectral_noise_tiles_seamlessly():
    rng = np.random.default_rng(0)
    n = textures.spectral_noise(64, 2.0, rng)
    # periodic FFT noise: the jump across the border is no bigger than inside
    inner = np.abs(np.diff(n, axis=0)).mean()
    border = np.abs(n[0] - n[-1]).mean()
    assert border < 3 * inner
    assert n.mean() == pytest.approx(0.0, abs=1e-9)
    assert n.std() == pytest.approx(1.0, rel=1e-6)


def test_leaflet_mesh_is_double_sided_and_consistent():
    m = Mesh()
    rng = np.random.default_rng(1)
    leaflet(m, np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), 0.08, 0.04, rng)
    v, uv, f = m.arrays()
    assert len(v) == len(uv)
    assert f.max() < len(v)
    assert m.n_faces > 0 and m.n_faces % 2 == 0      # every face has a back face


def test_route_ends_on_the_aisle_centre_lines(patrol):
    names = [p.name for p in patrol.phases]
    assert names == ["aisle 1", "turn 1", "main path", "turn 2", "aisle 2", "inspect"]
    ph = {p.name: p for p in patrol.phases}
    # after turn 1 the body line is on the main path
    B, psi = _end_of(patrol.commands[:ph["main path"].first_step])
    assert patrol.world(*B)[1] == pytest.approx(gh.PATH_CENTRE_Y, abs=0.03)
    assert math.degrees(psi) == pytest.approx(90.0)
    # after turn 2 it is on the centre line of aisle 2
    B, psi = _end_of(patrol.commands[:ph["aisle 2"].first_step])
    assert patrol.world(*B)[0] == pytest.approx(gh.AISLES_X[2], abs=0.03)
    assert math.degrees(psi) == pytest.approx(180.0)
    # the whole patrol turns +270 deg and stops in aisle 2
    B, psi = _end_of(patrol.commands)
    assert math.degrees(psi) == pytest.approx(270.0)
    assert patrol.world(*B)[0] == pytest.approx(gh.AISLES_X[2], abs=0.03)


def test_gust_happens_in_aisle_2(patrol):
    a2 = {p.name: p for p in patrol.phases}["aisle 2"]
    assert a2.first_step <= patrol.gust.step < a2.first_step + a2.n_steps
    assert np.linalg.norm(patrol.gust.force) == pytest.approx(5.0)


def test_scene_builds_and_loads():
    mujoco = pytest.importorskip("mujoco")
    xml = gh.build_scene(quiet=True)
    model = mujoco.MjModel.from_xml_path(xml)
    plants = [model.body(i).name for i in range(model.nbody)
              if model.body(i).name.startswith("plant")]
    assert len(plants) >= 100
    assert model.nmesh > 50
    # the environment never collides with the robot: only the floor has contacts
    robot_free = [i for i in range(model.ngeom)
                  if model.geom(i).name.startswith("gh_") and model.geom_contype[i]]
    assert robot_free == []
