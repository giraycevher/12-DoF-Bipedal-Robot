#!/usr/bin/env python3
"""
main_wbc.py
===========
GO2B walking with a torque-controlled WHOLE-BODY CONTROLLER (WBC).

Same walking plan as main.py (footsteps + ZMP preview control), but instead
of converting the plan to joint angles with IK and letting stiff position
servos follow them, every millisecond a quadratic program chooses joint
accelerations and contact forces that

    - make the TRUE whole-body centre of mass follow the preview plan,
    - keep the torso upright and the swing foot on its path,
    - obey the floating-base dynamics, the friction cones and the motor
      torque limits,

and the resulting joint TORQUES are sent to the motors. See
controllers/wbc.py for the formulation and docs/wbc_tr.md for the
step-by-step derivation (in Turkish).

Usage (works from any folder)
-----------------------------
    python main_wbc.py                          # viewer window
    python main_wbc.py --headless               # no window: summary + plot
    python main_wbc.py --push 5 --push-axis lat    # 5 N lateral push at t = 6 s
    python main_wbc.py --stand                  # balance in place (no steps)
    python main_wbc.py --record wbc_walk.mp4    # video (needs imageio-ffmpeg)

Key options: --step-len, --step-time, --steps, --dcm (DCM foot placement),
--com-kp, --time, --speed. Run with --help for the full list.
"""

import argparse
import math
import sys
import time

# Raise Windows timer resolution to 1 ms (default ~15.6 ms breaks real-time pacing)
try:
    import ctypes
    ctypes.windll.winmm.timeBeginPeriod(1)
except Exception:
    pass

import numpy as np

try:
    import mujoco  # noqa: F401  (only to give a clear error if it is missing)
except ImportError:
    sys.exit("mujoco not installed:  pip install mujoco")

from config.parameters import SimConfig, WBCConfig
from controllers.preview_controller import ZMPPreviewController
from controllers.push_recovery import DCMRecovery, RecoveryOutput
from controllers.wbc import FootState, Reference, RobotState, WholeBodyController
from kinematics.leg_ik import LegKinematics
from planners.step_planner import StepPlanner
from sim.mujoco_interface import MujocoRobot, VideoRecorder, draw_push
from utils.data_logger import TelemetryLogger


# ===========================================================================
#  FRAME TRANSFORMS (same convention as main.py)
# ===========================================================================
def to_model(rcfg, lat, fwd, up):
    """Walking frame (lateral, forward, height) -> world/model axes.

    The robot faces model -Y; lateral is model +X."""
    return np.array([rcfg.mid_x + lat, rcfg.hip_y - fwd, up])


def to_walk(rcfg, p):
    """World position -> walking frame (lateral, forward, height)."""
    return np.array([p[0] - rcfg.mid_x, rcfg.hip_y - p[1], p[2]])


def vel_to_model(lat, fwd, up):
    """Walking-frame velocity/acceleration -> world axes (no offset)."""
    return np.array([lat, -fwd, up])


# ===========================================================================
#  CLI
# ===========================================================================
def build_arg_parser(sim: SimConfig, wcfg: WBCConfig) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--xml", default=sim.robot.xml_path)
    ap.add_argument("--stand", action="store_true", help="balance in place, take no steps")
    ap.add_argument("--step-len", type=float, default=sim.gait.step_len)
    ap.add_argument("--step-time", type=float, default=sim.gait.step_time * sim.gait.dt_mpc,
                    help="duration of one step [s]")
    ap.add_argument("--steps", type=int, default=sim.gait.n_steps)
    ap.add_argument("--push", type=float, default=0.0, help="push force [N] at t = 6 s for 0.1 s")
    ap.add_argument("--push-time", type=float, default=sim.push.time)
    ap.add_argument("--push-axis", default="lat", choices=["lat", "fwd"])
    ap.add_argument("--push-viz", default="arrow", choices=["arrow", "ball", "none"])
    ap.add_argument("--dcm", action="store_true",
                    help="also move the footsteps with the DCM error (capture point)")
    ap.add_argument("--com-kp", type=float, default=wcfg.com_kp, help="CoM task stiffness [1/s^2]")
    ap.add_argument("--time", type=float, default=sim.max_time)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed: 1.0 = real time, 0 = as fast as possible")
    ap.add_argument("--record", metavar="FILE.mp4", default=None)
    ap.add_argument("--fps", type=int, default=sim.fps)
    ap.add_argument("--width", type=int, default=sim.width)
    ap.add_argument("--height", type=int, default=sim.height)
    ap.add_argument("--plot", default="walk_wbc.png", help="telemetry plot file")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--dump", metavar="FILE.npz", default=None,
                    help="save a 100 Hz log of the controller signals")
    ap.add_argument("--quiet", action="store_true", help="no per-second status lines")
    return ap


# ===========================================================================
#  Swing-foot height profile
# ===========================================================================
def swing_lift(phase: float, height: float, duration: float):
    """Vertical lift of the swing foot and its 1st/2nd time derivatives.

        z(s) = h/2 (1 - cos(2 pi s)),   s = phase in [0, 1]

    Unlike h sin(pi s) (used by the IK walker), this profile starts AND
    lands with zero vertical velocity, so the foot touches down softly:
        dz/dt   = h pi / T sin(2 pi s)          -> 0 at s = 0 and s = 1
        d2z/dt2 = 2 h pi^2 / T^2 cos(2 pi s)
    """
    if phase <= 0.0 or phase >= 1.0:
        return 0.0, 0.0, 0.0
    w = 2.0 * math.pi
    z = 0.5 * height * (1.0 - math.cos(w * phase))
    dz = 0.5 * height * w * math.sin(w * phase) / duration
    ddz = 0.5 * height * w * w * math.cos(w * phase) / duration ** 2
    return z, dz, ddz


# ===========================================================================
#  MAIN PROGRAM
# ===========================================================================
def main(argv=None):
    sim, wcfg = SimConfig(), WBCConfig()
    args = build_arg_parser(sim, wcfg).parse_args(argv)
    rcfg, gait = sim.robot, sim.gait
    rcfg.xml_path = args.xml
    gait.step_len = args.step_len
    gait.step_time = max(10, int(round(args.step_time / gait.dt_mpc)))
    gait.n_steps = 1 if args.stand else max(2, args.steps)
    sim.max_time = args.time
    sim.dcm.enabled = args.dcm
    wcfg.com_kp = args.com_kp
    wcfg.com_kd = 2.0 * math.sqrt(args.com_kp)        # critical damping

    # ------------------------------------------------------------------
    #  Robot, standing posture
    # ------------------------------------------------------------------
    robot = MujocoRobot(rcfg)
    robot.setup_whole_body()
    ik = LegKinematics(rcfg)
    dt = robot.timestep
    ankle_h = robot.measure_ankle_height()

    def leg_ik(hip_ref_w, fA_w, fB_w):
        torso_w = hip_ref_w - rcfg.body_ref_offset
        return ik.solve(fA_w - torso_w, left=True), ik.solve(fB_w - torso_w, left=False), torso_w

    feet0 = [to_model(rcfg, gait.lat_a, 0.0, ankle_h), to_model(rcfg, gait.lat_b, 0.0, ankle_h)]
    qA0, qB0, torso0 = leg_ik(to_model(rcfg, 0.0, 0.0, gait.z_hip), *feet0)
    robot.set_pose(torso0, qA0, qB0)
    robot.settle_on_ground()

    # quantities measured once in the standing pose
    corners_local = [robot.sole_corners_local(0), robot.sole_corners_local(1)]
    foot_R0 = [robot.body_pose(robot.foot_ids[i])[1] for i in (0, 1)]
    # the controlled foot point is the IK "ankle centre" (= sole centre), stored
    # in the foot body frame so it moves with the foot
    foot_pt_local = []
    for i in (0, 1):
        pf, Rf = robot.body_pose(robot.foot_ids[i])
        foot_pt_local.append(Rf.T @ (feet0[i] + np.array([0, 0, robot.base_height - torso0[2]]) - pf))
    ground_dz = robot.base_height - torso0[2]           # settle shift (tiny)
    torso_R0 = robot.base_rotation.copy()
    com0 = robot.data.subtree_com[robot.torso_id].copy()
    com0_w = to_walk(rcfg, com0)
    hip_minus_com = to_walk(rcfg, to_model(rcfg, 0.0, 0.0, gait.z_hip)) - com0_w
    z_com = float(com0[2])
    omega = math.sqrt(9.81 / z_com)

    robot.set_torque_mode()
    wcfg.robot_weight = robot.robot_mass * 9.81
    wbc = WholeBodyController(wcfg, robot.torque_limits[:, 0], robot.torque_limits[:, 1])

    # The LIPM height is the height of the TRUE CoM (the IK walker uses the hip).
    planner = StepPlanner(gait)
    preview_lat = ZMPPreviewController(gait.dt_mpc, z_com, gait.n_preview)
    preview_fwd = ZMPPreviewController(gait.dt_mpc, z_com, gait.n_preview)
    preview_lat.reset(com0_w[0])
    preview_fwd.reset(com0_w[1] - wcfg.zmp_fwd_offset)
    dcm = DCMRecovery(sim.dcm, rcfg)
    dcm_out = RecoveryOutput()
    telemetry = TelemetryLogger(report_period=1.0)

    print(f"model        : {rcfg.xml_path}")
    print(f"robot mass   : {robot.robot_mass:.3f} kg   CoM height {z_com * 1000:.1f} mm"
          f"   (LIPM omega = {math.sqrt(9.81 / z_com):.2f} rad/s)")
    print(f"controller   : whole-body QP, torque mode, {1 / dt:.0f} Hz")
    print(f"gait         : {gait.n_steps} steps x {gait.step_len * 100:.1f} cm,"
          f" {gait.step_time * gait.dt_mpc:.2f} s/step, DCM {'on' if sim.dcm.enabled else 'off'}")

    # ------------------------------------------------------------------
    #  Viewer / recorder
    # ------------------------------------------------------------------
    viewer = None
    if not args.headless:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(robot.model, robot.data)
        viewer.__enter__()
    recorder = None
    if args.record:
        recorder = VideoRecorder(robot.model, args.record, args.fps, args.width, args.height)
        print(f"recording    : {args.record}")

    # ------------------------------------------------------------------
    #  Loop state
    # ------------------------------------------------------------------
    tick = 0                                    # planner tick (every dt_mpc)
    ticks_per_mpc = max(1, int(round(gait.dt_mpc / dt)))
    sub = 0                                     # sim steps since the last tick
    targets = planner.current_targets(0)
    prev_feet = [np.array([targets.a_lat, targets.a_fwd]), np.array([targets.b_lat, targets.b_fwd])]
    cur_feet = [f.copy() for f in prev_feet]
    s_lat0 = s_lat1 = preview_lat.state.copy()
    s_fwd0 = s_fwd1 = preview_fwd.state.copy()
    contact_hold = [True, True]
    exit_reason = "time limit reached"
    t_wall = time.perf_counter()
    next_sync = next_frame = 0.0
    log = {k: [] for k in ("t", "com_lat", "com_fwd", "ref_lat", "ref_fwd", "com_z",
                           "tau_max", "qp_iter", "fz_a", "fz_b", "pitch", "roll")}
    worst_iter, not_converged, solve_time = 0, 0, 0.0
    ball_fired = False

    try:
        while robot.time < sim.max_time:
            if viewer is not None and not viewer.is_running():
                exit_reason = "viewer window closed"
                break
            t = robot.time
            robot.clear_push()
            pushing = bool(args.push) and args.push_time < t < args.push_time + 0.1
            if args.push and args.push_viz == "ball":
                if not ball_fired and t >= args.push_time:
                    ball_fired = robot.launch_projectile(args.push_axis, args.push, 0.1) is not None
            elif pushing:
                robot.apply_push(args.push, args.push_axis)

            robot.step_begin()     # kinematics + dynamics of the current state

            # -------------------------------------------- planner (100 Hz)
            if sub == 0:
                lat_now, fwd_now = planner.zmp_ref(tick)
                lat_win, fwd_win = planner.preview_window(tick)
                s_lat0, s_fwd0 = preview_lat.state.copy(), preview_fwd.state.copy()
                preview_lat.update(lat_now, lat_win)
                preview_fwd.update(fwd_now, fwd_win)
                s_lat1, s_fwd1 = preview_lat.state.copy(), preview_fwd.state.copy()

                if sim.dcm.enabled:
                    com_p, com_v = robot.com_state()
                    com_p = com_p + np.array([0.0, wcfg.zmp_fwd_offset, 0.0])
                    dcm_out = dcm.compute(com_p, com_v,
                                          (s_lat0[0], s_lat0[1]), (s_fwd0[0], s_fwd0[1]),
                                          planner.swing_phase(tick))
                targets = planner.update(tick, correction=dcm_out.as_tuple)
                prev_feet = cur_feet
                cur_feet = [np.array([targets.a_lat, targets.a_fwd]),
                            np.array([targets.b_lat, targets.b_fwd])]
                tick += 1

            # ---------------------- references, interpolated to 1 kHz
            tau_s = sub * dt                         # time since the last tick

            def interp(s0, s1):
                # exact LIPM-jerk integration between two preview samples
                jerk = (s1[2] - s0[2]) / gait.dt_mpc
                p = s0[0] + s0[1] * tau_s + 0.5 * s0[2] * tau_s ** 2 + jerk * tau_s ** 3 / 6
                v = s0[1] + s0[2] * tau_s + 0.5 * jerk * tau_s ** 2
                a = s0[2] + jerk * tau_s
                return p, v, a
            pl, vl, al = interp(s_lat0, s_lat1)
            pf, vf, af = interp(s_fwd0, s_fwd1)
            pf += wcfg.zmp_fwd_offset
            com_ref = to_model(rcfg, pl, pf, z_com)
            com_vel_ref = vel_to_model(vl, vf, 0.0)
            com_acc_ref = vel_to_model(al, af, 0.0)

            swing = targets.swing            # "A", "B" or None (both feet down)
            phase = targets.phase + tau_s / (gait.step_time * gait.dt_mpc)
            T_step = gait.step_time * gait.dt_mpc
            foot_pos, foot_vel, foot_acc, contact = [], [], [], []
            for i, name in enumerate(("A", "B")):
                frac = tau_s / gait.dt_mpc
                xy = prev_feet[i] + (cur_feet[i] - prev_feet[i]) * frac
                vxy = (cur_feet[i] - prev_feet[i]) / gait.dt_mpc
                if swing == name:
                    z, dz, ddz = swing_lift(phase, wcfg.swing_height, T_step)
                else:
                    z = dz = ddz = 0.0
                foot_pos.append(to_model(rcfg, xy[0], xy[1], ankle_h + ground_dz + z))
                foot_vel.append(vel_to_model(vxy[0], vxy[1], dz))
                foot_acc.append(vel_to_model(0.0, 0.0, ddz))
                contact.append(swing != name)

            # A foot that has just been planned back into support only becomes a
            # contact once the touch sensor feels it (otherwise the QP would lean
            # on a foot that is still in the air). It keeps descending meanwhile.
            for i in (0, 1):
                if contact[i] and not contact_hold[i]:
                    if robot.touch_forces()[i] > wcfg.touchdown_force * wcfg.robot_weight:
                        contact_hold[i] = True
                    else:
                        contact[i] = False
                        foot_pos[i] = foot_pos[i] - np.array([0.0, 0.0, 0.003])
                elif not contact[i]:
                    contact_hold[i] = False
            if not any(contact):                 # never leave the robot without support
                contact = [True, True]

            # posture reference: analytical IK with the hip placed where it
            # sits relative to the CoM in the standing pose
            hip_ref = to_model(rcfg, pl + hip_minus_com[0], pf + hip_minus_com[1], gait.z_hip)
            qa_ik, qb_ik, _ = leg_ik(hip_ref, foot_pos[0] - [0, 0, ground_dz],
                                     foot_pos[1] - [0, 0, ground_dz])
            q_post = np.concatenate([qa_ik, qb_ik])

            # ------------------------------------------- robot state
            com, com_vel, Jc, dJc_v = robot.com_jacobian()
            _, Jr_t, _, dJr_t = robot.point_jacobian(robot.torso_id, robot.data.xpos[robot.torso_id])
            feet = []
            for i in (0, 1):
                fid = robot.foot_ids[i]
                p_body, R_body = robot.body_pose(fid)
                p_pt = p_body + R_body @ foot_pt_local[i]
                Jp, Jr, dJp, dJr = robot.point_jacobian(fid, p_pt)
                c_pos = p_body + corners_local[i] @ R_body.T
                c_J = [robot.point_jacobian(fid, c)[0] for c in c_pos]
                feet.append(FootState(pos=p_pt, R=R_body, Jp=Jp, Jr=Jr, dJp_v=dJp, dJr_v=dJr,
                                      corner_pos=c_pos, corner_Jp=c_J))
            state = RobotState(M=robot.mass_matrix(), h=robot.bias_forces(), v=robot.v_robot,
                               q_joints=robot.q_joints, com=com, com_vel=com_vel, Jc=Jc,
                               dJc_v=dJc_v, torso_R=robot.base_rotation, torso_Jr=Jr_t,
                               torso_dJr_v=dJr_t, feet=feet)
            ref = Reference(com_pos=com_ref, com_vel=com_vel_ref, com_acc=com_acc_ref,
                            torso_R=torso_R0, foot_pos=foot_pos, foot_vel=foot_vel,
                            foot_acc=foot_acc, foot_R=foot_R0, q_posture=q_post,
                            contact=contact, omega=omega)

            # ------------------------------------------- whole-body QP
            t0 = time.perf_counter()
            out = wbc.compute(state, ref)
            solve_time += time.perf_counter() - t0
            worst_iter = max(worst_iter, out.iterations)
            not_converged += int(not out.converged)
            robot.send_torque(out.tau)
            robot.step_end()
            sub = (sub + 1) % ticks_per_mpc

            if not robot.is_finite():
                exit_reason = "NaN (simulation diverged)"
                break

            # ------------------------------------------- logging
            cw = to_walk(rcfg, com)
            pitch, roll, _, _ = robot.torso_tilt()
            telemetry.record(t=t, com_fwd=cw[1], com_lat=cw[0], plan_fwd=pf, plan_lat=pl,
                             base_z=robot.base_height, dcm_lat=dcm_out.d_lat, dcm_fwd=dcm_out.d_fwd)
            if sub == 0:
                log["t"].append(t)
                log["com_lat"].append(cw[0])
                log["com_fwd"].append(cw[1])
                log["ref_lat"].append(pl)
                log["ref_fwd"].append(pf)
                log["com_z"].append(com[2])
                log["tau_max"].append(float(np.max(np.abs(out.tau) / robot.torque_limits[:, 1])))
                log["qp_iter"].append(out.iterations)
                log["fz_a"].append(out.forces[0][2])
                log["fz_b"].append(out.forces[1][2])
                log["pitch"].append(pitch)
                log["roll"].append(roll)

            if not args.quiet and telemetry.due(t):
                err = np.hypot(cw[0] - pl, cw[1] - pf) * 1000
                print(f"  t={t:4.1f}s  fwd={cw[1] - com0_w[1]:+.3f}m  CoM err={err:5.1f}mm"
                      f"  CoM z={com[2] * 1000:5.1f}mm  swing={swing or '-'}"
                      f"  Fz=({out.forces[0][2]:5.1f},{out.forces[1][2]:5.1f})N"
                      f"  |tau|max={np.max(np.abs(out.tau)):4.1f}Nm  QP it={out.iterations}")

            if robot.base_height < sim.fall_height:
                exit_reason = "robot fell (torso z below fall_height)"
                print(f"t={t:.2f}s  torso z={robot.base_height:.3f} -- robot fell.")
                break

            arrow_alpha = 0.0
            if args.push and args.push_viz == "arrow":
                if pushing:
                    arrow_alpha = 1.0
                elif args.push_time <= t < args.push_time + 0.7:
                    arrow_alpha = 1.0 - (t - args.push_time - 0.1) / 0.6

            if recorder is not None and robot.time >= next_frame:
                next_frame += 1.0 / max(1, args.fps)
                recorder.capture(robot.data)
                if arrow_alpha > 0:
                    draw_push(recorder.scene, robot, args.push_axis, args.push,
                              arrow_alpha, reset=False)
                recorder.write()

            if viewer is not None and robot.time >= next_sync:
                next_sync += sim.view_dt
                if args.push_viz == "arrow":
                    draw_push(viewer.user_scn, robot, args.push_axis, args.push,
                              arrow_alpha, reset=True)
                viewer.sync()
                if args.speed > 0 and recorder is None:
                    target = t_wall + robot.time / args.speed
                    now = time.perf_counter()
                    if target > now:
                        time.sleep(target - now)
    finally:
        if viewer is not None:
            viewer.__exit__(None, None, None)
        if recorder is not None:
            recorder.close()
            print(f"video written: {args.record}")

    print(telemetry.summary(exit_reason, gait.initial_delay * gait.dt_mpc,
                            0, sim.max_time))
    lat_err = np.asarray(log["com_lat"]) - np.asarray(log["ref_lat"])
    fwd_err = np.asarray(log["com_fwd"]) - np.asarray(log["ref_fwd"])
    if lat_err.size:
        rms = math.sqrt(float(np.mean(lat_err ** 2 + fwd_err ** 2))) * 1000
        n_steps = max(1, int(robot.time / dt))
        print(f"CoM tracking : RMS {rms:.1f} mm, max {np.max(np.hypot(lat_err, fwd_err)) * 1000:.1f} mm")
        print(f"torque use   : max {np.max(log['tau_max']) * 100:.0f} % of the motor limit")
        print(f"QP           : {solve_time / n_steps * 1000:.2f} ms/solve on average,"
              f" worst {worst_iter} iterations, {not_converged} solves hit the iteration cap")
    if args.dump:
        np.savez(args.dump, **{k: np.asarray(v) for k, v in log.items()})
        print(f"log written  : {args.dump}")
    if not args.no_plot:
        if telemetry.plot(args.plot, push_time=args.push_time, push_force=args.push):
            print(f"plot         : {args.plot}")
    return exit_reason, telemetry


if __name__ == "__main__":
    main()
