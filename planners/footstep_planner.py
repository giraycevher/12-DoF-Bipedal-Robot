"""
footstep_planner.py
===================
Footstep and ZMP plan for the whole-body walker (main_wbc.py) with

    - a DOUBLE-SUPPORT phase between steps (both feet on the ground while
      the ZMP moves from the old stance foot to the new one),
    - TURNING (each step can change the heading),
    - SIDEWAYS steps,
    - a closing step that brings the feet side by side at the end.

The older StepPlanner (used by the IK walker, main.py) switches the support
foot instantly: the ZMP reference jumps from one foot to the other between
two control ticks. The CoM then has to cross the whole gap between the feet
while only one foot can push, which is why the WBC fell after small pushes.
Here the transfer happens while both feet are down.

Coordinates
-----------
Everything is in the WALKING frame of main_wbc.py: (lat, fwd) on the ground.
The heading psi is the robot's yaw about the vertical axis, positive
counter-clockwise seen from above (the usual world convention). Because the
walking frame has fwd = -y_world, the unit vectors are

    forward  d_f(psi) = ( sin psi,  cos psi)
    lateral  d_l(psi) = ( cos psi, -sin psi)

(at psi = 0 they are (0, 1) and (1, 0)). They are orthogonal for every psi:
sin psi cos psi + cos psi (-sin psi) = 0.

Footstep generation (unicycle model)
------------------------------------
The "body" point B_j (midway between the feet lines) and heading psi_j are
advanced by one command per step,

    psi_{j+1} = psi_j + turn
    B_{j+1}   = B_j + fwd * d_f(psi_m) + side * d_l(psi_m),
                psi_m = psi_j + turn / 2   (mid-step heading)

and the swing foot lands at  B_{j+1} + o_s d_l(psi_{j+1})  with yaw
psi_{j+1}, where o_s = -/+ half_stance for foot A / B. Straight walking
gives exactly the footsteps of the old planner: (0, 0), (L, 0), (2L, 0), ...

ZMP reference
-------------
    single support of step k : p = P_k            (stance foot centre)
    double support after it  : p = P_k + (P_{k+1} - P_k) s(u),
                               s(u) = 3u^2 - 2u^3, u in [0, 1]
The smoothstep s(u) has zero slope at both ends, so the reference has no
kinks for the preview controller.

Numerical example: step period T = 0.45 s with a 20 % double support gives
T_ss = 0.36 s and T_ds = 0.09 s. At u = 0.5 of a double support between
P_k = (-0.075, 0.04) and P_{k+1} = (0.075, 0.08), s = 0.5 and
p = (0.000, 0.06): the ZMP is exactly between the feet.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

REF_LEN = 20000


def fwd_dir(psi: float) -> np.ndarray:
    """Unit forward vector in the walking frame for heading psi."""
    return np.array([math.sin(psi), math.cos(psi)])


def lat_dir(psi: float) -> np.ndarray:
    """Unit lateral vector (+lat at psi = 0) in the walking frame."""
    return np.array([math.cos(psi), -math.sin(psi)])


def smoothstep(u: float) -> Tuple[float, float]:
    """s(u) = 3u^2 - 2u^3 and its derivative ds/du = 6u(1 - u)."""
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u)


@dataclass
class StepCommand:
    """Body motion of ONE step."""
    fwd: float = 0.0      # along the heading [m]
    side: float = 0.0     # along +lateral [m]
    turn: float = 0.0     # heading change [rad], + = counter-clockwise


@dataclass
class Placement:
    """Where a foot is put down."""
    xy: np.ndarray        # (lat, fwd) of the sole centre
    yaw: float
    foot: int             # 0 = A, 1 = B


@dataclass
class FootRef:
    """Reference of one foot at one instant."""
    xy: np.ndarray
    vel: np.ndarray
    yaw: float
    yaw_rate: float


@dataclass
class PlanSample:
    feet: List[FootRef]
    swing: Optional[int]  # index of the swinging foot, None = both down
    phase: float          # 0..1 inside the single-support phase
    heading: float        # torso yaw reference (mean of the foot yaws)
    heading_rate: float


def route(name: str, step_len: float) -> List[StepCommand]:
    """Named step sequences used by main_wbc.py --route."""
    L = step_len
    if name == "straight":
        return [StepCommand(fwd=L) for _ in range(12)]
    if name == "turn":                       # walk, 90 deg left turn, walk
        return ([StepCommand(fwd=L) for _ in range(4)]
                + [StepCommand(fwd=0.6 * L, turn=math.radians(90) / 8) for _ in range(8)]
                + [StepCommand(fwd=L) for _ in range(4)])
    if name == "square":                     # closed loop: 4 x (walk + 90 deg)
        leg = [StepCommand(fwd=L) for _ in range(6)]
        corner = [StepCommand(fwd=0.5 * L, turn=math.radians(90) / 6) for _ in range(6)]
        return (leg + corner) * 4
    if name == "side":                       # sideways and back
        return ([StepCommand(side=0.02) for _ in range(6)]
                + [StepCommand(side=-0.02) for _ in range(6)])
    if name == "spin":                       # turn on the spot
        return [StepCommand(turn=math.radians(180) / 12) for _ in range(12)]
    raise ValueError(f"unknown route '{name}'")


ROUTES = ("straight", "turn", "square", "side", "spin")


class FootstepPlanner:
    """Time-continuous footstep plan plus the sampled ZMP reference.

    Parameters
    ----------
    commands      : one StepCommand per step (a closing step is appended)
    half_stance   : lateral distance of each foot from the body line [m]
    step_time     : full step period T = T_ss + T_ds [s]
    ds_ratio      : fraction of T spent in double support
    start_time    : time of the first weight shift [s]
    dt            : sampling period of the ZMP reference [s]
    n_preview     : preview horizon length [samples]
    """

    def __init__(self, commands: Sequence[StepCommand], half_stance: float,
                 step_time: float, ds_ratio: float, start_time: float,
                 dt: float = 0.01, n_preview: int = 160):
        self.hs = half_stance
        self.T = step_time
        self.T_ds = max(0.0, min(0.6, ds_ratio)) * step_time
        self.T_ss = step_time - self.T_ds
        self.t0 = start_time
        self.dt = dt
        self.n_preview = n_preview
        self.offsets = (-half_stance, +half_stance)          # foot A, foot B
        self._build_footsteps(list(commands))
        self._build_zmp_reference()

    # ------------------------------------------------------------------
    def _build_footsteps(self, commands: List[StepCommand]):
        B, psi = np.zeros(2), 0.0
        self.initial = [Placement(B + self.offsets[i] * lat_dir(psi), psi, i) for i in (0, 1)]
        # the foot on the side of the first sideways step moves first
        first_swing = 0 if (commands and commands[0].side < 0) else 1
        stance = 1 - first_swing
        self.placements: List[Placement] = [self.initial[stance]]
        if commands:
            commands = commands + [StepCommand()]            # closing step
        swing = first_swing
        for c in commands:
            psi_m = psi + 0.5 * c.turn
            B = B + c.fwd * fwd_dir(psi_m) + c.side * lat_dir(psi_m)
            psi = psi + c.turn
            self.placements.append(Placement(B + self.offsets[swing] * lat_dir(psi), psi, swing))
            swing = 1 - swing
        self.n_steps = len(self.placements) - 1
        self.final_heading = psi
        # where each step's swing foot starts from
        self._starts: List[Placement] = []
        last = list(self.initial)
        for k in range(self.n_steps):
            p = self.placements[k + 1]
            self._starts.append(last[p.foot])
            last[p.foot] = p
        self.final = last

    @property
    def end_time(self) -> float:
        """Time when the last double support ends."""
        if self.n_steps == 0:
            return self.t0
        return self.t0 + self.T_ds + self.n_steps * self.T

    def zmp_at(self, t: float) -> np.ndarray:
        """ZMP reference (lat, fwd) at time t."""
        mid0 = 0.5 * (self.initial[0].xy + self.initial[1].xy)
        if self.n_steps == 0 or t <= self.t0:
            return mid0
        P = self.placements
        tau = t - self.t0
        if tau < self.T_ds:                                   # initial weight shift
            s, _ = smoothstep(tau / max(self.T_ds, 1e-9))
            return mid0 + (P[0].xy - mid0) * s
        tau -= self.T_ds
        k = int(tau // self.T)
        if k >= self.n_steps:                                 # final: between the feet
            last = 0.5 * (self.final[0].xy + self.final[1].xy)
            u = (tau - self.n_steps * self.T + self.T) / max(self.T_ds, 1e-9)
            s, _ = smoothstep(u)
            return P[-2].xy + (last - P[-2].xy) * s
        r = tau - k * self.T
        if r < self.T_ss:                                     # single support on P_k
            return P[k].xy.copy()
        s, _ = smoothstep((r - self.T_ss) / max(self.T_ds, 1e-9))
        if k == self.n_steps - 1:                             # last landing: go to the middle
            target = 0.5 * (self.final[0].xy + self.final[1].xy)
        else:
            target = P[k + 1].xy
        return P[k].xy + (target - P[k].xy) * s

    def _build_zmp_reference(self):
        ts = np.arange(REF_LEN) * self.dt
        z = np.array([self.zmp_at(t) for t in ts[: int(self.end_time / self.dt) + 2]])
        ref = np.repeat(z[-1:], REF_LEN, axis=0)
        ref[: len(z)] = z
        self.p_ref_lat, self.p_ref_fwd = ref[:, 0].copy(), ref[:, 1].copy()

    def zmp_ref(self, k: int) -> Tuple[float, float]:
        i = min(k, REF_LEN - 1)
        return float(self.p_ref_lat[i]), float(self.p_ref_fwd[i])

    def preview_window(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.minimum(k + np.arange(self.n_preview), REF_LEN - 1)
        return self.p_ref_lat[idx], self.p_ref_fwd[idx]

    # ------------------------------------------------------------------
    def sample(self, t: float) -> PlanSample:
        """Foot references at time t (continuous, for the 1 kHz loop).

        In single support the swing foot moves with a cosine blend
            x(s) = x0 + (x1 - x0) (1 - cos(pi s)) / 2,   s = r / T_ss
            dx/dt = (x1 - x0) pi / (2 T_ss) sin(pi s)
        which starts and ends with zero velocity; the yaw uses the same blend.
        """
        feet = [FootRef(p.xy.copy(), np.zeros(2), p.yaw, 0.0) for p in self.initial]
        swing, phase = None, 0.0
        tau = t - self.t0 - self.T_ds
        if self.n_steps and tau > 0:
            k_done = min(self.n_steps, int(tau // self.T) + (0 if tau % self.T < self.T_ss else 1))
            for j in range(k_done):                     # finished steps
                p = self.placements[j + 1]
                feet[p.foot] = FootRef(p.xy.copy(), np.zeros(2), p.yaw, 0.0)
            k = int(tau // self.T)
            r = tau - k * self.T
            if k < self.n_steps and r < self.T_ss:      # step k is swinging
                p0, p1 = self._starts[k], self.placements[k + 1]
                s = r / self.T_ss
                b = 0.5 * (1.0 - math.cos(math.pi * s))
                db = 0.5 * math.pi * math.sin(math.pi * s) / self.T_ss
                feet[p1.foot] = FootRef(p0.xy + (p1.xy - p0.xy) * b, (p1.xy - p0.xy) * db,
                                        p0.yaw + (p1.yaw - p0.yaw) * b, (p1.yaw - p0.yaw) * db)
                swing, phase = p1.foot, s
        heading = 0.5 * (feet[0].yaw + feet[1].yaw)
        rate = 0.5 * (feet[0].yaw_rate + feet[1].yaw_rate)
        return PlanSample(feet=feet, swing=swing, phase=phase, heading=heading, heading_rate=rate)
