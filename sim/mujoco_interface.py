import math
import sys
from typing import Optional, Tuple

import numpy as np

try:
    import mujoco
except ImportError:
    sys.exit("mujoco is not installed:  pip install mujoco")

from config.parameters import RobotConfig, resolve_path
from kinematics.leg_ik import quat_to_mat


class MujocoRobot:

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        cfg.xml_path = resolve_path(cfg.xml_path)
        self.model = mujoco.MjModel.from_xml_path(cfg.xml_path)
        self.data = mujoco.MjData(self.model)

        self.torso_id = self._body_id(cfg.torso_body)
        if self.torso_id < 0:
            sys.exit(f"ERROR: body '{cfg.torso_body}' not found.")

        if self.model.nu != len(cfg.joint_order):
            sys.exit(f"ERROR: model has {self.model.nu} actuators, expected "
                     f"{len(cfg.joint_order)}. Run tools/build_model.py.")

        self.qadr, self.ctrl_idx = [], []
        for name in cfg.joint_order:
            jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if jid < 0 or aid < 0:
                sys.exit(f"ERROR: joint/actuator '{name}' not found.")
            self.qadr.append(int(self.model.jnt_qposadr[jid]))
            self.ctrl_idx.append(int(aid))
        self.qadr = np.array(self.qadr)
        self.ctrl_idx = np.array(self.ctrl_idx)

        self.ankle_roll_jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, cfg.joint_order[5])

        self.ball_qadr = self.ball_dofadr = -1
        self.ball_mass = 0.0
        bjid = self._id(mujoco.mjtObj.mjOBJ_JOINT, cfg.ball_joint)
        if bjid >= 0:
            self.ball_qadr = int(self.model.jnt_qposadr[bjid])
            self.ball_dofadr = int(self.model.jnt_dofadr[bjid])
            self.ball_mass = float(self.model.body_mass[self._body_id(cfg.ball_body)])

        self.robot_mass = float(self.model.body_subtreemass[self.torso_id])
        if self.robot_mass < cfg.min_robot_mass:
            sys.exit("ERROR: robot mass is ~0. Placeholder inertials still present, "
                     "run tools/build_model.py.")

    def _id(self, objtype, name) -> int:
        return mujoco.mj_name2id(self.model, objtype, name)

    def _body_id(self, name) -> int:
        return self._id(mujoco.mjtObj.mjOBJ_BODY, name)

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def base_height(self) -> float:
        return float(self.data.qpos[2])

    @property
    def base_rotation(self) -> np.ndarray:
        return quat_to_mat(self.data.qpos[3:7])

    @property
    def base_angular_velocity(self) -> np.ndarray:
        return self.data.qvel[3:6].copy()

    @property
    def n_contacts(self) -> int:
        return int(getattr(self.data, "ncon", -1))

    def com_state(self) -> Tuple[np.ndarray, np.ndarray]:
        mujoco.mj_subtreeVel(self.model, self.data)
        return (self.data.subtree_com[self.torso_id].copy(),
                self.data.subtree_linvel[self.torso_id].copy())

    def is_finite(self) -> bool:
        return bool(np.all(np.isfinite(self.data.qpos))
                    and np.all(np.isfinite(self.data.qvel)))

    def lowest_foot_point(self) -> float:
        zmin = np.inf
        for gi in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                      self.model.geom_bodyid[gi])
            if bname not in self.cfg.foot_bodies:
                continue
            if self.model.geom_contype[gi] == 0 and self.model.geom_conaffinity[gi] == 0:
                continue
            gp = self.data.geom_xpos[gi]
            gR = self.data.geom_xmat[gi].reshape(3, 3)
            if self.model.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.model.geom_dataid[gi]
                a = self.model.mesh_vertadr[mid]
                n = self.model.mesh_vertnum[mid]
                v = self.model.mesh_vert[a:a + n]
                zmin = min(zmin, float(np.min((v @ gR.T)[:, 2] + gp[2])))
            else:
                zmin = min(zmin, float(gp[2] - self.model.geom_rbound[gi]))
        return zmin

    def measure_ankle_height(self) -> float:
        self.data.qpos[:] = 0.0
        self.data.qpos[2] = 0.30
        self.data.qpos[3] = 1.0
        self.forward()
        zmin = self.lowest_foot_point()
        ank_z = float(self.data.xanchor[self.ankle_roll_jid][2])
        return ank_z - zmin

    # ------------------------------------------------------------------
    #  Extra measurements used by the terrain controller (main_terrain.py)
    # ------------------------------------------------------------------
    def foot_sole_bounds(self, foot_body: str, ankle_joint: str, tol: float = 0.003):
        """Sole extent of a foot relative to its ankle axis, in the walking frame.

        Measured in the q = 0 pose (call measure_ankle_height() first): the
        collision-mesh vertices within `tol` of the lowest one form the sole.
        Returns (fwd_min, fwd_max, lat_min, lat_max) [m] or None."""
        jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, ankle_joint)
        anchor = self.data.xanchor[jid]
        pts = []
        for gi in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                      self.model.geom_bodyid[gi])
            if bname != foot_body:
                continue
            if self.model.geom_contype[gi] == 0 and self.model.geom_conaffinity[gi] == 0:
                continue
            if self.model.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = self.model.geom_dataid[gi]
            a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
            gR = self.data.geom_xmat[gi].reshape(3, 3)
            pts.append(self.model.mesh_vert[a:a + n] @ gR.T + self.data.geom_xpos[gi])
        if not pts:
            return None
        P = np.vstack(pts)
        sole = P[P[:, 2] < P[:, 2].min() + tol]
        lat = sole[:, 0] - anchor[0]
        fwd = -(sole[:, 1] - anchor[1])
        return float(fwd.min()), float(fwd.max()), float(lat.min()), float(lat.max())

    def touch_forces(self) -> Tuple[float, float]:
        """Contact force [N] under foot A (left_*) and foot B (right_*)."""
        return (float(self.data.sensor("touch_left").data[0]),
                float(self.data.sensor("touch_right").data[0]))

    def ankle_height_difference(self, kin) -> float:
        """MEASURED (ankle A z) - (ankle B z) [m] from joint encoders + torso
        orientation (forward kinematics), as a real robot would compute it."""
        R_w = self.base_rotation
        pa, _ = kin.ankle_center(self.data.qpos[self.qadr[:6]], True)
        pb, _ = kin.ankle_center(self.data.qpos[self.qadr[6:]], False)
        return float((R_w @ (pa - pb))[2])

    def torso_tilt(self) -> Tuple[float, float, float, float]:
        """(pitch, roll, pitch_rate, roll_rate) of the torso in the walking frame.

        pitch > 0 = leaning forward (model -Y), roll > 0 = leaning towards model +X."""
        R = self.base_rotation
        pitch = -math.asin(float(np.clip(R[1, 2], -1.0, 1.0)))
        roll = math.asin(float(np.clip(R[0, 2], -1.0, 1.0)))
        w = R @ self.data.qvel[3:6]                       # world-frame angular velocity
        # +rotation about world +X tilts the torso towards -Y (= forward),
        # +rotation about world +Y tilts it towards +X: same signs as pitch/roll.
        return pitch, roll, float(w[0]), float(w[1])

    def make_com_model(self):
        """Return f(torso_pos, q_a, q_b) -> whole-body CoM of that posture (world).

        Uses a separate MjData, so the running simulation is not disturbed."""
        d = mujoco.MjData(self.model)

        def com(torso_pos, q_a, q_b):
            d.qpos[:] = self.model.qpos0
            d.qpos[0:3] = torso_pos
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qpos[self.qadr[:6]] = q_a
            d.qpos[self.qadr[6:]] = q_b
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            return d.subtree_com[self.torso_id].copy()
        return com

    # ------------------------------------------------------------------
    #  Whole-body control helpers (used by main_wbc.py / controllers/wbc.py)
    #
    #  The whole-body controller needs the rigid-body dynamics of the robot
    #  (mass matrix M, bias forces h, Jacobians J and their time derivatives)
    #  restricted to the robot's own 18 velocity coordinates:
    #      6 floating-base DoF (torso free joint) + 12 joints.
    #  The parked push ball has its own free joint; it is left out.
    # ------------------------------------------------------------------
    def setup_whole_body(self):
        """Prepare index arrays used by the whole-body controller. Call once."""
        jid = int(self.model.body_jntadr[self.torso_id])      # torso free joint
        base = int(self.model.jnt_dofadr[jid])
        joint_dofs = [int(self.model.jnt_dofadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, n)])
                      for n in self.cfg.joint_order]
        #: velocity indices of the robot: [6 base DoF, 12 joints in joint_order]
        self.dof_idx = np.array(list(range(base, base + 6)) + joint_dofs)
        self.nv_robot = len(self.dof_idx)
        self.foot_ids = tuple(self._body_id(b) for b in self.cfg.foot_bodies)
        self.ankle_jids = (self._id(mujoco.mjtObj.mjOBJ_JOINT, self.cfg.joint_order[5]),
                           self._id(mujoco.mjtObj.mjOBJ_JOINT, self.cfg.joint_order[11]))
        # bodies that belong to the robot (for the CoM Jacobian)
        self._robot_bodies = [b for b in range(1, self.model.nbody)
                              if self.model.body_rootid[b] == self.torso_id
                              and self.model.body_mass[b] > 0.0]
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))
        self._M = np.zeros((self.model.nv, self.model.nv))

    def set_torque_mode(self):
        """Turn every position servo into a pure torque motor.

        A MuJoCo <position> actuator produces
            tau = kp * (ctrl - q) - kv * qdot.
        Setting gain = 1 and bias = 0 turns it into tau = ctrl, i.e. the
        controller now commands joint TORQUES directly. The torque limits
        (forcerange in the XML) are kept and used as the new ctrl range.
        """
        m = self.model
        for a in self.ctrl_idx:
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_gainprm[a, :] = 0.0
            m.actuator_gainprm[a, 0] = 1.0
            m.actuator_biasprm[a, :] = 0.0
            m.actuator_ctrllimited[a] = 1
            m.actuator_ctrlrange[a] = m.actuator_forcerange[a]
        self.torque_limits = m.actuator_forcerange[self.ctrl_idx].copy()   # (12, 2)

    def send_torque(self, tau12):
        """Command 12 joint torques [Nm], in cfg.joint_order (torque mode)."""
        self.data.ctrl[self.ctrl_idx] = tau12

    @property
    def q_joints(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    @property
    def v_robot(self) -> np.ndarray:
        """Robot velocity vector (18): base velocity (MuJoCo convention:
        linear velocity in the world frame, angular velocity in the torso
        frame) followed by the 12 joint rates."""
        return self.data.qvel[self.dof_idx].copy()

    def mass_matrix(self) -> np.ndarray:
        """Joint-space inertia matrix M(q), 18 x 18 (armature included)."""
        if hasattr(self.data, "qM"):          # MuJoCo 2.x / 3.x
            mujoco.mj_fullM(self.model, self._M, self.data.qM)
        else:                                 # MuJoCo 4.x: mj_fullM(m, d, dst)
            mujoco.mj_fullM(self.model, self.data, self._M)
        return self._M[np.ix_(self.dof_idx, self.dof_idx)].copy()

    def bias_forces(self) -> np.ndarray:
        """h(q, v) = Coriolis/centrifugal + gravity - passive (joint damping).

        The equation of motion is   M qdd + h = S^T tau + J_c^T f.
        MuJoCo's qfrc_bias holds Coriolis + gravity; qfrc_passive holds the
        joint damping/spring forces, which act on the robot like an extra
        applied force, so they are subtracted here."""
        h = self.data.qfrc_bias - self.data.qfrc_passive
        return h[self.dof_idx].copy()

    def point_jacobian(self, body_id: int, point_w):
        """Translational and rotational Jacobians (3 x 18 each) of a point
        fixed to `body_id`, plus their time derivatives times v
        (the 'drift' terms Jdot*v), all in the world frame."""
        p = np.asarray(point_w, float).reshape(3)
        mujoco.mj_jac(self.model, self.data, self._jp, self._jr, p, body_id)
        Jp = self._jp[:, self.dof_idx].copy()
        Jr = self._jr[:, self.dof_idx].copy()
        mujoco.mj_jacDot(self.model, self.data, self._jp, self._jr, p, body_id)
        v = self.data.qvel[self.dof_idx]
        dJp_v = self._jp[:, self.dof_idx] @ v
        dJr_v = self._jr[:, self.dof_idx] @ v
        return Jp, Jr, dJp_v, dJr_v

    def com_jacobian(self):
        """Whole-body CoM position, velocity, Jacobian (3 x 18) and drift.

        c = (1/m) sum_i m_i p_i            (p_i = CoM of body i)
        J_c = (1/m) sum_i m_i J_i          (J_i = Jacobian of p_i)
        Jdot_c v = (1/m) sum_i m_i Jdot_i v
        """
        m = self.model
        mass = 0.0
        Jc = np.zeros((3, self.nv_robot))
        dJc_v = np.zeros(3)
        v = self.data.qvel[self.dof_idx]
        for b in self._robot_bodies:
            mb = float(m.body_mass[b])
            p = self.data.xipos[b]
            mujoco.mj_jac(m, self.data, self._jp, self._jr, p, b)
            Jc += mb * self._jp[:, self.dof_idx]
            mujoco.mj_jacDot(m, self.data, self._jp, self._jr, p, b)
            dJc_v += mb * (self._jp[:, self.dof_idx] @ v)
            mass += mb
        Jc /= mass
        dJc_v /= mass
        com = self.data.subtree_com[self.torso_id].copy()
        return com, Jc @ v, Jc, dJc_v

    def body_pose(self, body_id: int):
        """World position and rotation matrix of a body frame."""
        return (self.data.xpos[body_id].copy(),
                self.data.xmat[body_id].reshape(3, 3).copy())

    def ankle_point(self, side: int) -> np.ndarray:
        """World position of the ankle-roll axis anchor of foot `side`
        (0 = A/left, 1 = B/right)."""
        return self.data.xanchor[self.ankle_jids[side]].copy()

    def sole_corners_local(self, side: int, tol: float = 0.003) -> np.ndarray:
        """Four sole corners of a foot, in the FOOT BODY frame (4 x 3).

        Computed from the collision mesh in the current pose (call it while
        the soles are level): the lowest vertices form the sole, and their
        bounding rectangle gives the four corners.
        """
        foot = self.foot_ids[side]
        pts = []
        for gi in range(self.model.ngeom):
            if self.model.geom_bodyid[gi] != foot:
                continue
            if self.model.geom_contype[gi] == 0 and self.model.geom_conaffinity[gi] == 0:
                continue
            if self.model.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = self.model.geom_dataid[gi]
            a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
            gR = self.data.geom_xmat[gi].reshape(3, 3)
            pts.append(self.model.mesh_vert[a:a + n] @ gR.T + self.data.geom_xpos[gi])
        P = np.vstack(pts)
        sole = P[P[:, 2] < P[:, 2].min() + tol]
        x0, x1 = sole[:, 0].min(), sole[:, 0].max()
        y0, y1 = sole[:, 1].min(), sole[:, 1].max()
        z = sole[:, 2].min()
        corners_w = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
        pf, Rf = self.body_pose(foot)
        return (corners_w - pf) @ Rf          # each row: Rf^T (p - pf)

    def set_pose(self, torso_pos, q_a, q_b):
        # Start from the model's default qpos (model.qpos0), not all-zero:
        # zeroing the whole array would also teleport any other free body
        # (e.g. the parked push_ball, defined at pos="8 8 0.03" in the XML)
        # to the world origin, dropping it inside the robot at t=0.
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[0:3] = torso_pos
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.qadr[0]:self.qadr[0] + 6] = q_a
        self.data.qpos[self.qadr[6]:self.qadr[6] + 6] = q_b
        self.forward()

    def settle_on_ground(self):
        self.data.qpos[2] -= self.lowest_foot_point()
        self.forward()

    def send(self, q_a, q_b):
        self.data.ctrl[self.ctrl_idx[:6]] = q_a
        self.data.ctrl[self.ctrl_idx[6:]] = q_b

    def forward(self):
        mujoco.mj_forward(self.model, self.data)

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def step_begin(self):
        """First half of a simulation step: positions, velocities, mass
        matrix, bias forces and Jacobians are computed for the CURRENT state,
        so a controller can read them before choosing the torques.
        Must be followed by step_end()."""
        mujoco.mj_step1(self.model, self.data)

    def step_end(self):
        """Second half of a simulation step: apply ctrl and integrate."""
        mujoco.mj_step2(self.model, self.data)

    def clear_push(self):
        self.data.xfrc_applied[self.torso_id, :] = 0.0

    def apply_push(self, force: float, axis: str):
        if axis == "lat":
            self.data.xfrc_applied[self.torso_id, 0] = force
        else:
            self.data.xfrc_applied[self.torso_id, 1] = -force

    def push_direction(self, axis: str, force: float) -> np.ndarray:
        d = np.array([1.0, 0.0, 0.0]) if axis == "lat" else np.array([0.0, -1.0, 0.0])
        return d * (1.0 if force >= 0 else -1.0)

    def arrow_points(self, axis: str, force: float):
        # Drawn at the torso CENTER OF MASS: xfrc_applied acts there, and the
        # push ball is aimed there (the body origin lies outside the base plate).
        p = self.data.xipos[self.torso_id].copy()
        d = self.push_direction(axis, force)
        length = 0.10 + 0.010 * min(abs(force), 40.0)
        return p - d * length, p + d * 0.05, d

    def launch_projectile(self, axis: str, force: float, duration: float,
                          distance: float = 0.60) -> Optional[float]:
        if self.ball_qadr < 0:
            return None
        d = self.push_direction(axis, force)
        v = abs(force) * duration / max(1e-6, self.ball_mass)
        self.data.qpos[self.ball_qadr:self.ball_qadr + 3] = \
            self.data.xipos[self.torso_id] - d * distance
        self.data.qpos[self.ball_qadr + 3:self.ball_qadr + 7] = [1, 0, 0, 0]
        self.data.qvel[self.ball_dofadr:self.ball_dofadr + 3] = d * v
        self.data.qvel[self.ball_dofadr + 3:self.ball_dofadr + 6] = 0.0
        return v


def add_arrow(scn, p_from, p_to, width, rgba):
    if scn is None or scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW,
                        np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    a, b = np.asarray(p_from, float), np.asarray(p_to, float)
    try:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, a, b)
    except AttributeError:
        mujoco.mjv_makeConnector(g, mujoco.mjtGeom.mjGEOM_ARROW, width,
                                 a[0], a[1], a[2], b[0], b[1], b[2])
    scn.ngeom += 1


def draw_push(scn, robot: MujocoRobot, axis: str, force: float,
              alpha: float, reset: bool = True):
    if scn is None:
        return
    if reset:
        scn.ngeom = 0
    if alpha <= 0.0:
        return
    a, b, _ = robot.arrow_points(axis, force)
    add_arrow(scn, a, b, 0.012, [1.0, 0.15, 0.1, float(alpha)])
    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.018, 0.0, 0.0]), b, np.eye(3).flatten(),
                            np.array([1.0, 0.6, 0.1, float(alpha)], dtype=np.float32))
        scn.ngeom += 1


def draw_force(scn, robot: MujocoRobot, force, alpha: float):
    """Arrow for a world-frame force on the torso (scenario disturbances)."""
    if scn is None or alpha <= 0.0:
        return
    f = np.asarray(force, float)
    n = float(np.linalg.norm(f))
    if n < 1e-9:
        return
    d = f / n
    p = robot.data.xipos[robot.torso_id].copy()
    length = 0.10 + 0.010 * min(n, 40.0)
    add_arrow(scn, p - d * length, p + d * 0.05, 0.012, [1.0, 0.15, 0.1, float(alpha)])


class VideoRecorder:

    def __init__(self, model, path: str, fps: int, width: int, height: int):
        self.path, self.fps = path, fps
        try:
            self.renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception as e:
            sys.exit(f"Renderer failed: {e}\nResolution may exceed offwidth/offheight "
                     f"declared in the XML.")
        self.kind, self.writer = self._open(path, fps)

    @staticmethod
    def _open(path, fps):
        try:
            import imageio.v2 as imageio
            return "imageio", imageio.get_writer(path, fps=fps, macro_block_size=None,
                                                 codec="libx264", quality=8)
        except Exception as e1:
            try:
                import cv2
                return "cv2", [cv2, None]
            except Exception as e2:
                sys.exit("Video writing needs:  pip install imageio imageio-ffmpeg\n"
                         f"  imageio: {e1}\n  opencv : {e2}")

    @property
    def scene(self):
        return self.renderer.scene

    def capture(self, data, camera=None):
        if camera is None:
            self.renderer.update_scene(data)
        else:
            self.renderer.update_scene(data, camera)

    def follow(self, data, distance=0.75, azimuth=130.0, elevation=-18.0, height=0.10,
               target=None):
        """Capture with a camera that follows the torso (recording only), the
        same framing main_terrain.py uses. Without it the default free camera
        sits far away and the robot is only a few pixels tall. With `target`
        (x, y) the camera looks at that fixed ground point instead."""
        if getattr(self, "_follow_cam", None) is None:
            self._follow_cam = mujoco.MjvCamera()
            self._follow_cam.distance = distance
            self._follow_cam.azimuth = azimuth
            self._follow_cam.elevation = elevation
        x, y = (data.qpos[0], data.qpos[1]) if target is None else target
        self._follow_cam.lookat[:] = [x, y, height]
        self.renderer.update_scene(data, self._follow_cam)

    def view(self, data, lookat, distance, azimuth, elevation):
        """Capture with a fully specified free camera (scripted shots)."""
        if getattr(self, "_view_cam", None) is None:
            self._view_cam = mujoco.MjvCamera()
        cam = self._view_cam
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        self.renderer.update_scene(data, cam)

    @staticmethod
    def _caption(frame, text):
        """Burn a one-line caption into the bottom of the frame."""
        from PIL import Image, ImageDraw, ImageFont
        img = Image.fromarray(frame)
        h, w = frame.shape[:2]
        size = max(12, h // 26)
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:                       # Pillow < 10.1
            font = ImageFont.load_default()
        draw = ImageDraw.Draw(img, "RGBA")
        pad = size // 2
        box = draw.textbbox((0, 0), text, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        y0 = h - th - 3 * pad
        draw.rectangle([pad, y0, pad + tw + 2 * pad, h - pad], fill=(20, 24, 28, 170))
        draw.text((2 * pad, y0 + pad - box[1]), text, font=font, fill=(245, 245, 240, 255))
        return np.asarray(img)

    def write(self, caption=None):
        frame = self.renderer.render()
        if caption:
            frame = self._caption(frame, caption)
        if self.kind == "imageio":
            self.writer.append_data(frame)
        else:
            cv2, vw = self.writer
            if vw is None:
                h, w = frame.shape[:2]
                vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     self.fps, (w, h))
                self.writer = [cv2, vw]
            vw.write(frame[:, :, ::-1])

    def close(self):
        if self.kind == "imageio":
            self.writer.close()
        else:
            _, vw = self.writer
            if vw is not None:
                vw.release()
        self.renderer.close()
