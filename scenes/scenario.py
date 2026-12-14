"""
scenes/scenario.py
==================
"Greenhouse patrol": the inspection run that main_wbc.py --scenario greenhouse
plays in the procedural tomato greenhouse of scenes/greenhouse.py.

    1. walk down aisle 1 between the heating pipes      (x = 0)
    2. turn left onto the concrete main path            (y = -1.95)
    3. cross to aisle 2, passing the harvest crates
    4. turn left into aisle 2                           (x = 1.2)
    5. a gust from a side vent hits the robot sideways  (5 N for 0.1 s)
    6. walk back up aisle 2 and turn in place to face a plant (inspection stop)

The route is solved from the greenhouse layout: the number of straight steps
in each leg is chosen so that the planned body line ends on the centre line of
the aisle or path it turns into (see `GreenhousePatrol._solve`).

The class also owns what the video shows: a camera that cuts between an
establishing shot, a chase view and side views, and one caption per phase.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from planners.footstep_planner import StepCommand, fwd_dir
from scenes import greenhouse as gh


@dataclass
class Phase:
    name: str
    first_step: int
    n_steps: int
    caption: str


@dataclass
class Gust:
    step: int            # command index the gust happens in
    fraction: float      # 0..1 within that step
    force: np.ndarray    # world-frame force on the torso [N]
    duration: float
    caption: str


def _end_of(commands: List[StepCommand], B=None, psi=0.0):
    """Body point (lat, fwd) and heading after `commands` (planner arithmetic)."""
    B = np.zeros(2) if B is None else np.array(B, float)
    for c in commands:
        psi_m = psi + 0.5 * c.turn
        B = B + c.fwd * fwd_dir(psi_m)
        psi += c.turn
    return B, psi


class GreenhousePatrol:
    name = "greenhouse"

    def __init__(self, rcfg, step_len=0.05, turn_steps=8, gust_force=5.0, seed=7):
        self.rcfg = rcfg
        self.L = step_len
        self.turn_steps = turn_steps
        self.gust_force = gust_force
        self.seed = seed
        self.commands, self.phases, self.gust = self._solve()

    # ------------------------------------------------------------------
    #  scene and route
    # ------------------------------------------------------------------
    def build_scene(self, force=False) -> str:
        return gh.build_scene(seed=self.seed, force=force)

    def walk(self, x, y):
        """World (x, y) -> walking frame (lat, fwd)."""
        return np.array([x - self.rcfg.mid_x, self.rcfg.hip_y - y])

    def world(self, lat, fwd):
        return np.array([self.rcfg.mid_x + lat, self.rcfg.hip_y - fwd])

    def _turn(self, deg):
        n = self.turn_steps
        return [StepCommand(fwd=0.6 * self.L, turn=math.radians(deg) / n) for _ in range(n)]

    def _straight_to(self, start_cmds, target, axis, extra_after):
        """Number of straight steps so that coordinate `axis` of the body point
        after (start + straight + extra_after) is closest to `target`."""
        best, best_err = 0, 1e9
        for n in range(0, 200):
            cmds = start_cmds + [StepCommand(fwd=self.L)] * n + extra_after
            B, _ = _end_of(cmds)
            err = abs(B[axis] - target)
            if err < best_err:
                best, best_err = n, err
        return best

    def _solve(self) -> Tuple[List[StepCommand], List[Phase], Gust]:
        L = self.L
        path_fwd = self.walk(0.0, gh.PATH_CENTRE_Y)[1]
        aisle2_lat = self.walk(gh.AISLES_X[2], 0.0)[0]
        stop_fwd = self.walk(0.0, -0.20)[1]

        turn = self._turn(90.0)
        n1 = self._straight_to([], path_fwd, 1, turn)
        leg1 = [StepCommand(fwd=L)] * n1
        n2 = self._straight_to(leg1 + turn, aisle2_lat, 0, turn)
        leg2 = [StepCommand(fwd=L)] * n2
        base = leg1 + turn + leg2 + turn
        n3 = self._straight_to(base, stop_fwd, 1, [])
        leg3 = [StepCommand(fwd=L)] * n3
        face = [StepCommand(turn=math.radians(90) / 6) for _ in range(6)]   # face the plant row
        cmds = base + leg3 + face

        phases, k = [], 0
        for name, seg, cap in (
                ("aisle 1", leg1, "Aisle 1: walking between the heating pipes"),
                ("turn 1", turn, "Turning left onto the main path"),
                ("main path", leg2, "Main path: crossing to aisle 2"),
                ("turn 2", turn, "Turning left into aisle 2"),
                ("aisle 2", leg3, "Aisle 2: walking back"),
                ("inspect", face, "Turning on the spot to face the plants")):
            phases.append(Phase(name, k, len(seg), cap))
            k += len(seg)
        g_step = phases[4].first_step + int(0.45 * n3)
        # the vent is in the side wall at +x: the gust pushes toward -x,
        # i.e. sideways for a robot walking up aisle 2 (heading +y)
        gust = Gust(g_step, 0.15, np.array([-self.gust_force, 0.0, 0.0]), 0.1,
                    f"Side-vent gust: {self.gust_force:g} N sideways for 0.1 s")
        return cmds, phases, gust

    # ------------------------------------------------------------------
    #  timing helpers (need the planner)
    # ------------------------------------------------------------------
    def attach(self, planner, t_start):
        """Store the timing of the actual plan (call once the planner exists)."""
        self.planner = planner
        self.t_start = t_start
        self.T = planner.T
        self.t_first = t_start + planner.t0 + planner.T_ds
        self.t_end = t_start + planner.end_time
        self.gust_time = self.t_first + (self.gust.step + self.gust.fraction) * self.T

    def step_time(self, k):
        return self.t_first + k * self.T

    def gust_force_at(self, t) -> Optional[np.ndarray]:
        if self.gust_time <= t < self.gust_time + self.gust.duration:
            return self.gust.force
        return None

    def caption(self, t) -> str:
        if t < self.t_first - 0.3:
            return "Tomato greenhouse patrol | 12-DoF biped, whole-body torque control"
        if self.gust_time - 0.2 <= t < self.gust_time + 1.6:
            return self.gust.caption
        if t >= self.t_end:
            return "Patrol done: back in aisle 2, facing the plant row"
        k = (t - self.t_first) / self.T
        for ph in self.phases:
            if ph.first_step <= k < ph.first_step + ph.n_steps:
                return ph.caption
        return self.phases[-1].caption

    # ------------------------------------------------------------------
    #  camera
    # ------------------------------------------------------------------
    def camera(self, t, com_xy, heading):
        """Camera (lookat, distance, azimuth, elevation) for time t.

        heading: walking-frame yaw psi. The robot's world direction of travel
        is (sin psi, -cos psi), i.e. azimuth angle psi - 90 deg."""
        travel = math.degrees(heading) - 90.0
        lookat = np.array([com_xy[0], com_xy[1], 0.16])
        chase = dict(lookat=lookat, distance=1.0, azimuth=travel + 8.0, elevation=-20.0)
        if t < self.t_first:
            # establishing shot: crane down from above the crop onto the robot
            s = np.clip((t - 0.3) / max(self.t_first - 0.6, 0.1), 0, 1)
            s = s * s * (3 - 2 * s)
            wide = dict(lookat=np.array([0.5, -0.8, 0.6]), distance=4.6,
                        azimuth=travel + 40.0, elevation=-32.0)
            return _blend(wide, chase, s)
        k = (t - self.t_first) / self.T
        ph = {p.name: p for p in self.phases}
        side = dict(lookat=lookat, distance=1.1, azimuth=travel + 25.0, elevation=-24.0)
        front = dict(lookat=lookat, distance=1.05, azimuth=travel + 172.0, elevation=-16.0)
        p1, p2, p3 = ph["main path"], ph["turn 2"], ph["aisle 2"]
        if k < p1.first_step - 2:
            return chase
        if k < p1.first_step + 2:
            return _blend(chase, side, _ease((k - p1.first_step + 2) / 4))
        if k < p2.first_step + p2.n_steps:
            return side
        if k < p3.first_step + 3:
            return _blend(side, front, _ease((k - p2.first_step - p2.n_steps) / 3))
        if t < self.t_end:
            return front
        end = dict(lookat=lookat + np.array([0, 0, 0.25]), distance=2.2,
                   azimuth=travel + 182.0, elevation=-28.0)
        return _blend(front, end, _ease((t - self.t_end) / 2.5))

    # ------------------------------------------------------------------
    def describe(self) -> str:
        lines = []
        for ph in self.phases:
            lines.append(f"  {ph.name:10s}: steps {ph.first_step:3d}-{ph.first_step + ph.n_steps - 1:3d}")
        return "\n".join(lines)


def _ease(s):
    s = float(np.clip(s, 0, 1))
    return s * s * (3 - 2 * s)


def _blend(a, b, s):
    """Interpolate two camera dicts; azimuth along the shortest arc."""
    da = (b["azimuth"] - a["azimuth"] + 180.0) % 360.0 - 180.0
    return dict(lookat=(1 - s) * np.asarray(a["lookat"]) + s * np.asarray(b["lookat"]),
                distance=(1 - s) * a["distance"] + s * b["distance"],
                azimuth=a["azimuth"] + s * da,
                elevation=(1 - s) * a["elevation"] + s * b["elevation"])


SCENARIOS = {"greenhouse": GreenhousePatrol}
