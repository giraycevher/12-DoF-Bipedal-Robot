"""Whole-body controller: geometry helpers and short headless runs."""
import subprocess
import sys

import numpy as np
import pytest

from config.parameters import PROJECT_ROOT
from controllers.wbc import clamp_to_polygon, convex_hull_2d, rotation_error


def test_convex_hull_of_a_square_with_an_inner_point():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], float)
    hull = convex_hull_2d(pts)
    assert len(hull) == 4
    assert not any(np.allclose(h, [0.5, 0.5]) for h in hull)


def test_clamp_keeps_inside_points_and_moves_outside_points():
    hull = convex_hull_2d(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))
    inside = np.array([0.5, 0.5])
    assert np.allclose(clamp_to_polygon(inside, hull, 0.0), inside)
    out = clamp_to_polygon(np.array([2.0, 0.5]), hull, 0.1)
    assert out[0] == pytest.approx(0.9, abs=1e-9)   # 0.1 m inside the right edge
    assert out[1] == pytest.approx(0.5, abs=1e-9)


def test_rotation_error_of_a_small_yaw():
    a = 0.1
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    e = rotation_error(Rz, np.eye(3))      # rotation needed to go from I to Rz
    assert np.allclose(e, [0, 0, a], atol=1e-9)


def _run(args, cwd):
    pytest.importorskip("mujoco")
    return subprocess.run([sys.executable, str(PROJECT_ROOT / "main_wbc.py"), "--headless",
                           "--no-plot", *args], cwd=cwd, capture_output=True, text=True,
                          timeout=600)


def test_wbc_stands(tmp_path):
    out = _run(["--stand", "--time", "2"], tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "WALKED / STAYED UP" in out.stdout


def test_wbc_walks_from_another_folder(tmp_path):
    out = _run(["--time", "3"], tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "WALKED / STAYED UP" in out.stdout


def test_greenhouse_scenario_starts_walking(tmp_path):
    out = _run(["--scenario", "greenhouse", "--time", "5", "--quiet"], tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "WALKED / STAYED UP" in out.stdout
