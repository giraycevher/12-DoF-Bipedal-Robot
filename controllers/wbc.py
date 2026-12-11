"""
wbc.py
======
Whole-body controller (WBC) for the GO2B biped: task-space inverse dynamics
solved as one quadratic program (QP) every control step.

What it does (in plain language)
--------------------------------
The original controller (main.py) turns the walking plan into joint ANGLES
with analytical IK and lets stiff position servos follow them. That works,
but the plan (LIPM) treats the robot as a point mass at the hip, the servos
ignore the robot's dynamics, and nobody checks whether the feet can actually
produce the forces the motion needs.

The whole-body controller instead asks, 1000 times per second:

    "Which joint accelerations qdd and which contact forces f
     make every task happen as well as possible, while obeying
     Newton's laws, keeping the stance feet glued to the ground,
     staying inside the friction cones, and respecting the motor
     torque limits?"

and then sends the joint TORQUES that realize the answer.

The tasks (soft goals, weighted against each other):

    1. CoM       : the TRUE whole-body centre of mass follows the ZMP
                   preview-control plan (position, velocity, acceleration)
    2. Torso     : the torso stays upright and facing forward
    3. Swing foot: the swinging foot follows its planned path and stays level
    4. Posture   : joints stay close to the analytical-IK posture
                   (resolves the remaining redundancy, keeps knees bent)
    5. Small regularization of qdd and of the contact forces

The constraints (hard):

    a. Floating-base dynamics (Newton-Euler for the whole robot):
           M_u qdd + h_u = J_u^T f          (6 rows, no motor on the torso)
    b. Stance feet do not move:   J_foot qdd + Jdot_foot v = 0
    c. Each contact force (one per sole corner) is inside a linearized
       friction cone:  f_z >= 0,  |f_x| <= mu f_z,  |f_y| <= mu f_z.
       Because every sole corner gets its own force, the centre of pressure
       automatically stays inside the foot.
    d. Joint torques within the motor limits:
           tau = M_a qdd + h_a - J_a^T f   in [tau_min, tau_max]

Derivation of the torque formula
--------------------------------
The equation of motion of a floating-base robot is

    M(q) qdd + h(q, v) = S^T tau + J_c(q)^T f

with S = [0_(12x6), I_12] selecting the actuated coordinates. Split every
quantity into its 6 unactuated (base, subscript u) and 12 actuated (joints,
subscript a) rows:

    M_u qdd + h_u = J_u^T f               (no motor drives the base)
    M_a qdd + h_a = tau + J_a^T f   =>   tau = M_a qdd + h_a - J_a^T f

So once the QP has chosen (qdd, f) consistent with the first 6 rows, the
torques follow from the last 12 rows with a matrix-vector product.

References
----------
- L. Sentis, O. Khatib, "Synthesis of whole-body behaviors through
  hierarchical control of behavioral primitives", IJHR 2005.
- S. Kuindersma et al., "Optimization-based locomotion planning, estimation,
  and control design for the Atlas humanoid robot", Auton. Robots 2016.
- A. Del Prete, F. Nori, G. Metta, L. Natale, "Prioritized motion-force
  control of constrained fully-actuated robots: Task Space Inverse
  Dynamics", Robotics and Autonomous Systems 2015.

This module is pure numpy: it never imports MuJoCo, so it can be reused
with another simulator or (later) on the real robot. All the dynamics
quantities are passed in by the caller (see main_wbc.py).
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from config.parameters import WBCConfig
from controllers.qp_solver import DenseADMMSolver

N_BASE = 6     # floating-base velocity coordinates
N_JOINT = 12   # actuated joints
NV = N_BASE + N_JOINT


# ===========================================================================
#  Small rotation helpers
# ===========================================================================
def rotation_error(R_ref: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector e (world frame) that rotates R onto R_ref.

    R_err = R_ref R^T is the rotation still to be done. Its axis-angle form
    (axis n, angle theta) gives e = theta * n. For small errors this is the
    familiar 1/2 * vee(R_err - R_err^T).
    """
    Re = R_ref @ R.T
    w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    s = np.linalg.norm(w)          # = 2 sin(theta)
    c = np.trace(Re) - 1.0         # = 2 cos(theta)
    if s < 1e-9:
        return 0.5 * w
    return w / s * math.atan2(s, c)


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2-D points, Andrew's monotone chain."""
    pts = sorted(set(map(tuple, np.round(points, 9))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def shrink_polygon(hull: np.ndarray, margin: float) -> np.ndarray:
    """Move every edge of a counter-clockwise convex polygon `margin` metres
    inwards and return the new corners.

    Edge i runs from a to b. Its inward normal (left side) is
        n = (-(b_y - a_y), b_x - a_x) / |b - a|.
    The shifted edge is the line  n . x = n . a + margin.
    Corner i of the new polygon lies on the shifted edges i-1 and i, so it
    solves the 2x2 system  [n_{i-1}; n_i] x = [d_{i-1}; d_i].

    Example: unit square, margin 0.1 -> the square [0.1, 0.9] x [0.1, 0.9].
    If the margin is so large that the polygon would vanish, the centre of
    the original polygon is returned as a single point."""
    n = len(hull)
    if n < 3 or margin <= 0.0:
        return hull.copy()
    normals, offsets = [], []
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        nrm = np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-12)
        normals.append(nrm)
        offsets.append(float(nrm @ a) + margin)
    out = []
    for i in range(n):
        A = np.vstack([normals[i - 1], normals[i]])
        d = np.array([offsets[i - 1], offsets[i]])
        out.append(np.linalg.solve(A, d))
    out = np.array(out)
    # the shrunk polygon must still be counter-clockwise (positive area)
    area = 0.5 * sum(out[i, 0] * out[(i + 1) % n, 1] - out[(i + 1) % n, 0] * out[i, 1]
                     for i in range(n))
    if area <= 0.0:
        return hull.mean(axis=0, keepdims=True)
    return out


def clamp_to_polygon(p: np.ndarray, hull: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Closest point to `p` inside a convex polygon shrunk by `margin`.

    For every edge (a -> b) of a counter-clockwise polygon the inside is on
    the left. If p is on the left of every (shrunk) edge it is inside and is
    returned unchanged; otherwise it is projected onto the nearest edge."""
    if len(hull) < 3:
        return p.copy()
    poly = shrink_polygon(hull, margin)
    n = len(poly)
    if n == 1:                       # margin larger than the polygon
        return poly[0].copy()
    inside = True
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0:
            inside = False
            break
    if inside:
        return p.copy()
    best, best_d = p, np.inf
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
        c = a + t * ab
        d = np.linalg.norm(p - c)
        if d < best_d:
            best, best_d = c, d
    return best


# ===========================================================================
#  Inputs to the controller
# ===========================================================================
@dataclass
class FootState:
    """Kinematics of one foot (everything in the world frame)."""
    pos: np.ndarray            # ankle point position (3)
    R: np.ndarray              # foot orientation (3x3)
    Jp: np.ndarray             # 3 x 18, Jacobian of the ankle point
    Jr: np.ndarray             # 3 x 18, rotational Jacobian of the foot
    dJp_v: np.ndarray          # Jdot*v of the ankle point (3)
    dJr_v: np.ndarray          # Jdot*v of the foot rotation (3)
    corner_pos: np.ndarray     # 4 x 3, sole corner positions
    corner_Jp: List[np.ndarray]  # 4 Jacobians (3 x 18) of the sole corners


@dataclass
class RobotState:
    """Everything the WBC needs to know about the robot at this instant."""
    M: np.ndarray              # 18 x 18 mass matrix
    h: np.ndarray              # 18 bias forces (Coriolis + gravity - passive)
    v: np.ndarray              # 18 generalized velocity
    q_joints: np.ndarray       # 12 joint angles
    com: np.ndarray            # 3 CoM position
    com_vel: np.ndarray        # 3 CoM velocity
    Jc: np.ndarray             # 3 x 18 CoM Jacobian
    dJc_v: np.ndarray          # 3 CoM drift
    torso_R: np.ndarray        # 3 x 3 torso orientation
    torso_Jr: np.ndarray       # 3 x 18 torso rotational Jacobian
    torso_dJr_v: np.ndarray    # 3 torso drift
    feet: List[FootState]      # [foot A (left), foot B (right)]


@dataclass
class Reference:
    """What the robot should do at this instant."""
    com_pos: np.ndarray
    com_vel: np.ndarray
    com_acc: np.ndarray
    torso_R: np.ndarray
    foot_pos: List[np.ndarray]   # ankle point targets for both feet
    foot_vel: List[np.ndarray]
    foot_acc: List[np.ndarray]
    foot_R: List[np.ndarray]
    q_posture: np.ndarray        # 12 joint angles (from the analytical IK)
    contact: List[bool]          # which feet are in support
    omega: float = 7.0           # LIPM natural frequency sqrt(g / z_c) [rad/s]


@dataclass
class WBCOutput:
    tau: np.ndarray = field(default_factory=lambda: np.zeros(N_JOINT))
    qdd: np.ndarray = field(default_factory=lambda: np.zeros(NV))
    forces: List[np.ndarray] = field(default_factory=lambda: [np.zeros(3), np.zeros(3)])
    cop: List[Optional[np.ndarray]] = field(default_factory=lambda: [None, None])
    iterations: int = 0
    converged: bool = True
    com_acc_cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))   # task wish
    com_acc_qp: np.ndarray = field(default_factory=lambda: np.zeros(3))    # QP result
    zmp_cmd: Optional[np.ndarray] = None                                    # DCM law ZMP


# ===========================================================================
#  The controller
# ===========================================================================
class WholeBodyController:

    def __init__(self, cfg: WBCConfig, tau_min: np.ndarray, tau_max: np.ndarray):
        self.cfg = cfg
        self.tau_min = np.asarray(tau_min, float)
        self.tau_max = np.asarray(tau_max, float)
        self.solver = DenseADMMSolver(eps_abs=cfg.qp_eps, eps_rel=cfg.qp_eps,
                                      max_iter=cfg.qp_max_iter)
        self._last_contact = None
        self.last = WBCOutput()

    # ------------------------------------------------------------------
    #  Task-space PD law:  a* = a_ref + Kp (x_ref - x) + Kd (v_ref - v)
    # ------------------------------------------------------------------
    @staticmethod
    def _pd(acc_ref, pos_err, vel_err, kp, kd):
        return acc_ref + kp * pos_err + kd * vel_err

    def _dcm_com_law(self, s: RobotState, ref: Reference, contact_sides):
        """Horizontal CoM acceleration from DCM feedback with a ZMP limit.

        LIPM:  c_dd = w^2 (c - p)          (c = CoM, p = ZMP, w = omega)
        DCM :  xi = c + c_d / w,    xi_d = w (xi - p)

        We want the DCM error e = xi - xi_ref to decay as e_d = -k e.
        Subtracting the reference DCM dynamics xi_ref_d = w (xi_ref - p_ref):
            w (xi - p*) - w (xi_ref - p_ref) = -k (xi - xi_ref)
        =>  p* = p_ref + (1 + k / w) (xi - xi_ref)
        A real foot can only push, so p* must stay inside the support
        polygon; it is clamped there. The CoM acceleration that this ZMP
        produces, c_dd = w^2 (c - p*), is what the CoM task asks for. Unlike a
        PD law, this never asks the feet for a force they cannot produce:
        when the robot is pushed, the ZMP goes to the foot edge (ankle
        strategy). Anything larger needs a footstep change (see the README
        limitations: with this gait that margin is small).

        The vertical row keeps a PD law around the constant CoM height."""
        cfg, w = self.cfg, ref.omega
        c, cd = s.com[:2], s.com_vel[:2]
        xi = c + cd / w
        xi_ref = ref.com_pos[:2] + ref.com_vel[:2] / w
        p_ref = ref.com_pos[:2] - ref.com_acc[:2] / w ** 2
        p_star = p_ref + (1.0 + cfg.dcm_k / w) * (xi - xi_ref)
        # weak pull of the CoM itself towards the plan (removes slow drift)
        p_star += cfg.dcm_com_kp / w ** 2 * (c - ref.com_pos[:2])
        corners = np.vstack([s.feet[i].corner_pos[:, :2] for i in contact_sides])
        p_star = clamp_to_polygon(p_star, convex_hull_2d(corners), cfg.zmp_margin)
        acc = np.zeros(3)
        acc[:2] = w ** 2 * (c - p_star)
        acc[2] = self._pd(ref.com_acc[2], ref.com_pos[2] - s.com[2], ref.com_vel[2] - s.com_vel[2],
                          cfg.com_kp, cfg.com_kd)
        return acc, p_star

    def compute(self, s: RobotState, ref: Reference) -> WBCOutput:
        cfg = self.cfg
        contact_sides = [i for i in (0, 1) if ref.contact[i]]
        n_f = 3 * 4 * len(contact_sides)          # 4 corners x 3D force per foot
        n = NV + n_f                              # decision vector size

        # The QP changes size when the contact set changes: drop the warm start.
        if contact_sides != self._last_contact:
            self.solver.reset()
            self._last_contact = contact_sides

        # ---------------- objective: sum_k w_k || A_k x - b_k ||^2 ------------
        P = np.zeros((n, n))
        q = np.zeros(n)

        def add_task(J_qdd, b, w):
            """Add || J_qdd * qdd - b ||^2_W to the cost (W = diag(w), w may be
            a scalar or one weight per row).

            Expanding the square: qdd^T (J^T W J) qdd - 2 b^T W J qdd + const.
            Matching the QP form 1/2 x^T P x + q^T x gives
                P += 2 J^T W J,     q += -2 J^T W b.
            Tasks only involve qdd (the first 18 entries of x)."""
            W = np.broadcast_to(np.asarray(w, float), (J_qdd.shape[0],))
            JtW = J_qdd.T * W                      # J^T diag(w)
            P[:NV, :NV] += 2.0 * (JtW @ J_qdd)
            q[:NV] += -2.0 * (JtW @ b)

        # 1) CoM task: desired CoM acceleration.
        if cfg.com_mode == "dcm":
            com_acc_cmd, zmp_cmd = self._dcm_com_law(s, ref, contact_sides)
        else:   # plain PD around the planned CoM trajectory
            com_acc_cmd = self._pd(ref.com_acc, ref.com_pos - s.com, ref.com_vel - s.com_vel,
                                   cfg.com_kp, cfg.com_kd)
            zmp_cmd = None
        # J_c qdd + Jdot_c v = a*   ->   J_c qdd = a* - Jdot_c v
        add_task(s.Jc, com_acc_cmd - s.dJc_v, cfg.w_com * np.array([1.0, 1.0, cfg.com_z_weight]))

        # 2) Torso orientation task (angular acceleration in the world frame)
        omega = s.torso_Jr @ s.v
        e_rot = rotation_error(ref.torso_R, s.torso_R)
        torso_acc = cfg.torso_kp * e_rot - cfg.torso_kd * omega
        add_task(s.torso_Jr, torso_acc - s.torso_dJr_v, cfg.w_torso)

        # 3) Swing foot tasks (position of the ankle point + orientation)
        for i in (0, 1):
            if ref.contact[i]:
                continue
            f = s.feet[i]
            v_lin = f.Jp @ s.v
            v_ang = f.Jr @ s.v
            a_lin = self._pd(ref.foot_acc[i], ref.foot_pos[i] - f.pos,
                             ref.foot_vel[i] - v_lin, cfg.foot_kp, cfg.foot_kd)
            a_ang = cfg.foot_kp * rotation_error(ref.foot_R[i], f.R) - cfg.foot_kd * v_ang
            add_task(f.Jp, a_lin - f.dJp_v, cfg.w_foot)
            add_task(f.Jr, a_ang - f.dJr_v, cfg.w_foot_rot)

        # 4) Posture task on the 12 joints
        S = np.zeros((N_JOINT, NV))
        S[:, N_BASE:] = np.eye(N_JOINT)
        qj, vj = s.q_joints, s.v[N_BASE:]
        post_acc = cfg.posture_kp * (ref.q_posture - qj) - cfg.posture_kd * vj
        add_task(S, post_acc, cfg.w_posture)

        # 5) Regularization (keeps the problem strictly convex)
        P[:NV, :NV] += 2.0 * cfg.w_qdd_reg * np.eye(NV)
        if n_f:
            P[NV:, NV:] += 2.0 * cfg.w_force_reg * np.eye(n_f)
            # prefer an even weight distribution over the corners: penalize
            # deviation from (m g / number of contact corners) in z
            n_c = 4 * len(contact_sides)
            fz_even = cfg.robot_weight / n_c
            for k in range(n_c):
                iz = NV + 3 * k + 2
                q[iz] += -2.0 * cfg.w_force_reg * fz_even

        # ---------------- constraints  lo <= A x <= up --------------------------
        rows, lo, up = [], [], []

        # (a) floating-base dynamics: M_u qdd - J_u^T f = -h_u
        Jc_corners = []           # 3 x 18 Jacobian of every contact corner
        for i in contact_sides:
            Jc_corners += list(s.feet[i].corner_Jp)
        A_dyn = np.zeros((N_BASE, n))
        A_dyn[:, :NV] = s.M[:N_BASE]
        for k, Jk in enumerate(Jc_corners):
            A_dyn[:, NV + 3 * k:NV + 3 * k + 3] = -Jk[:, :N_BASE].T
        rows.append(A_dyn)
        lo.append(-s.h[:N_BASE])
        up.append(-s.h[:N_BASE])

        # (b) stance feet do not accelerate:  J qdd = -Jdot v - Kc * v_foot
        for i in contact_sides:
            f = s.feet[i]
            Jf = np.vstack([f.Jp, f.Jr])
            dJf_v = np.concatenate([f.dJp_v, f.dJr_v])
            v_f = Jf @ s.v
            A_c = np.zeros((6, n))
            A_c[:, :NV] = Jf
            b_c = -dJf_v - cfg.contact_kd * v_f
            rows.append(A_c)
            lo.append(b_c)
            up.append(b_c)

        # (c) friction pyramid + unilateral contact for every corner force
        mu = cfg.friction
        for k in range(len(Jc_corners)):
            ix, iy, iz = NV + 3 * k, NV + 3 * k + 1, NV + 3 * k + 2
            A_fr = np.zeros((5, n))
            A_fr[0, iz] = 1.0                                   # f_z >= f_min
            A_fr[1, ix], A_fr[1, iz] = 1.0, -mu                 # f_x - mu f_z <= 0
            A_fr[2, ix], A_fr[2, iz] = -1.0, -mu                # -f_x - mu f_z <= 0
            A_fr[3, iy], A_fr[3, iz] = 1.0, -mu
            A_fr[4, iy], A_fr[4, iz] = -1.0, -mu
            rows.append(A_fr)
            lo.append(np.array([cfg.fz_min, -np.inf, -np.inf, -np.inf, -np.inf]))
            up.append(np.array([cfg.fz_max, 0.0, 0.0, 0.0, 0.0]))

        # (d) torque limits:  tau = M_a qdd + h_a - J_a^T f
        A_tau = np.zeros((N_JOINT, n))
        A_tau[:, :NV] = s.M[N_BASE:]
        for k, Jk in enumerate(Jc_corners):
            A_tau[:, NV + 3 * k:NV + 3 * k + 3] = -Jk[:, N_BASE:].T
        rows.append(A_tau)
        lo.append(self.tau_min * cfg.torque_margin - s.h[N_BASE:])
        up.append(self.tau_max * cfg.torque_margin - s.h[N_BASE:])

        A = np.vstack(rows)
        lo = np.concatenate(lo)
        up = np.concatenate(up)

        # ---------------- solve ----------------------------------------------
        res = self.solver.solve(P, q, A, lo, up)
        x = res.x
        qdd = x[:NV]
        f_all = x[NV:]

        tau = s.M[N_BASE:] @ qdd + s.h[N_BASE:]
        for k, Jk in enumerate(Jc_corners):
            tau -= Jk[:, N_BASE:].T @ f_all[3 * k:3 * k + 3]
        tau = np.clip(tau, self.tau_min, self.tau_max)

        # per-foot total force and centre of pressure (for logging / plots)
        forces, cops = [np.zeros(3), np.zeros(3)], [None, None]
        for j, i in enumerate(contact_sides):
            fc = f_all[12 * j:12 * j + 12].reshape(4, 3)
            F = fc.sum(axis=0)
            forces[i] = F
            if F[2] > 1e-6:
                cops[i] = (fc[:, 2:3] * s.feet[i].corner_pos).sum(axis=0) / F[2]

        self.last = WBCOutput(tau=tau, qdd=qdd, forces=forces, cop=cops,
                              iterations=res.iterations, converged=res.converged,
                              com_acc_cmd=com_acc_cmd, com_acc_qp=s.Jc @ qdd + s.dJc_v,
                              zmp_cmd=zmp_cmd)
        return self.last
