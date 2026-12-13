"""Footstep planner with double support, turning and sideways steps."""
import math
import re
import subprocess
import sys

import numpy as np
import pytest

from config.parameters import PROJECT_ROOT
from planners.footstep_planner import FootstepPlanner, StepCommand, route

HS, T, DS = 0.075, 0.45, 0.2


def make(commands, ds=DS):
    return FootstepPlanner(commands, HS, T, ds, start_time=0.6)


def test_straight_walk_matches_the_classic_footsteps():
    p = make([StepCommand(fwd=0.04) for _ in range(4)])
    xy = np.array([pl.xy for pl in p.placements])
    # stance A at the origin, then B, A, B, A ... 4 cm apart, plus the closing step
    assert np.allclose(xy[:5], [[-HS, 0.0], [HS, 0.04], [-HS, 0.08], [HS, 0.12], [-HS, 0.16]])
    assert np.allclose(xy[5], [HS, 0.16])            # closing step: feet side by side
    assert p.n_steps == 5


def test_double_support_timing():
    p = make([StepCommand(fwd=0.04)])
    assert p.T_ds == pytest.approx(0.09)
    assert p.T_ss == pytest.approx(0.36)


def test_zmp_sits_on_the_stance_foot_and_moves_in_double_support():
    p = make([StepCommand(fwd=0.04) for _ in range(4)])
    t_ss0 = 0.6 + p.T_ds + 0.1                          # inside the first single support
    assert np.allclose(p.zmp_at(t_ss0), p.placements[0].xy)
    t_mid_ds = 0.6 + p.T_ds + p.T_ss + 0.5 * p.T_ds     # middle of the first double support
    mid = 0.5 * (p.placements[0].xy + p.placements[1].xy)
    assert np.allclose(p.zmp_at(t_mid_ds), mid, atol=1e-9)
    end = 0.5 * (p.final[0].xy + p.final[1].xy)
    assert np.allclose(p.zmp_at(p.end_time + 1.0), end)


def test_no_double_support_gives_an_instant_switch():
    p = make([StepCommand(fwd=0.04) for _ in range(3)], ds=0.0)
    assert p.T_ds == 0.0 and p.T_ss == pytest.approx(T)


def test_swing_foot_is_continuous_and_lands_softly():
    p = make(route("turn", 0.04))
    ts = np.arange(0.0, p.end_time + 0.5, 0.001)
    xy = np.array([[f.xy for f in p.sample(t).feet] for t in ts])
    jumps = np.max(np.abs(np.diff(xy, axis=0)))
    assert jumps < 1e-3                                   # no teleporting feet
    # zero horizontal velocity at the end of every swing
    for k in range(p.n_steps):
        t_land = 0.6 + p.T_ds + k * T + p.T_ss - 1e-6
        s = p.sample(t_land)
        assert np.linalg.norm(s.feet[p.placements[k + 1].foot].vel) < 1e-3


def test_turn_route_ends_at_ninety_degrees():
    p = make(route("turn", 0.04))
    assert p.final_heading == pytest.approx(math.pi / 2)
    assert p.sample(p.end_time + 1).heading == pytest.approx(math.pi / 2)


def test_square_route_closes_the_loop():
    p = make(route("square", 0.04))
    end = 0.5 * (p.final[0].xy + p.final[1].xy)
    assert np.allclose(end, [0.0, 0.0], atol=1e-9)
    assert p.final_heading == pytest.approx(2 * math.pi)


@pytest.mark.parametrize("name", ["turn", "square", "side", "spin"])
def test_feet_never_cross_and_hip_yaw_stays_in_range(name):
    p = make(route(name, 0.04))
    for t in np.arange(0.0, p.end_time, 0.01):
        s = p.sample(t)
        a, b = s.feet
        # B must stay on the +lateral side of A in the robot's own frame
        lat = np.array([math.cos(s.heading), -math.sin(s.heading)])
        assert (b.xy - a.xy) @ lat > 0.10
        for f in s.feet:                                  # hip yaw limit is 0.6 rad
            assert abs(f.yaw - s.heading) < 0.6


def test_wbc_follows_the_turn_route(tmp_path):
    pytest.importorskip("mujoco")
    out = subprocess.run([sys.executable, str(PROJECT_ROOT / "main_wbc.py"), "--headless",
                          "--no-plot", "--quiet", "--route", "turn"], cwd=tmp_path,
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "WALKED / STAYED UP" in out.stdout
    err = float(re.search(r"error ([+-][\d.]+) deg", out.stdout).group(1))
    assert abs(err) < 3.0
