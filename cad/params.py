"""Dimensions of the GO2B CAD model (millimetres, kilograms).

The joint axes below are the kinematic skeleton that the controllers use
(config/parameters.py and kinematics/leg_ik.py). The CAD is built around
them, so moving an axis here without changing the controllers would make the
simulation and the IK disagree.

World frame (robot standing, all joints at zero): X = lateral (left leg at -X),
Y = forward/backward (the robot walks towards -Y), Z = up.
"""

# ---------------------------------------------------------------- skeleton
# Joint axes in the world frame with the torso origin at z = 280 mm.
TORSO_ORIGIN = (0.0, 0.0, 280.0)

LEGS = {
    # side: dict of axis positions. s = +1 means "outward" is +X.
    "left": dict(
        s=-1.0,
        yaw_x=-80.4341, yaw_y=67.9133,          # hip yaw axis (vertical line)
        hip_x=-80.4341, hip_y=67.4382, hip_z=229.80,   # hip roll x pitch centre
        knee_z=143.3977,
        ankle_x=-80.7575, ankle_y=67.4382, ankle_z=54.99,  # ankle roll x pitch centre
    ),
    "right": dict(
        s=+1.0,
        yaw_x=69.5659, yaw_y=67.9133,
        hip_x=69.5659, hip_y=67.4382, hip_z=229.80,
        knee_z=143.3977,
        ankle_x=69.2425, ankle_y=67.4382, ankle_z=54.99,
    ),
}
# Plane halfway between the two legs. The torso is symmetric about it.
MID_X = -5.4341

# ---------------------------------------------------------------- servo
# Serial bus servo, case of the ST/STS 3xxx family. The shaft axis is z_s,
# the horn mounting face is at z_s = 0 and the case lies behind it (-z_s).
SERVO = dict(
    L=45.2,            # case length (along x_s)
    W=24.7,            # case width  (along y_s)
    shaft_from_end=11.3,   # shaft axis to the near short end
    horn_r=11.0, horn_t=3.0,     # output horn disc
    boss_r=5.0, boss_t=3.0,      # output boss between horn and case
    case_t=32.5,                 # case height along the shaft
    idler_r=4.0, idler_t=2.5,    # rear idler boss (coaxial with the shaft)
    mass_case=0.056, mass_horn=0.004,
)
# distances behind the horn face (along -z_s)
HORN_BACK = SERVO["horn_t"]
CASE_FRONT = SERVO["horn_t"] + SERVO["boss_t"]                 # 6.0
CASE_BACK = CASE_FRONT + SERVO["case_t"]                       # 38.5
IDLER_BACK = CASE_BACK + SERVO["idler_t"]                      # 41.0
SERVO_STACK = IDLER_BACK

# ---------------------------------------------------------------- brackets
T_AL = 2.5          # aluminium bracket thickness
T_PLA = 3.0         # printed plate thickness
ARM_HALF_W = 14.0   # half width of the leg side plates
ROLL_FACE = 15.1    # roll horn face, distance behind the hip / ankle centre (+Y)
SIDE_GAP = 0.25     # clearance between a plate and the servo case it carries

# ---------------------------------------------------------------- foot
SOLE_Z0 = -1.7      # bottom of the sole (56.7 mm below the ankle axis)
SOLE_T = 4.0
SOLE_FRONT = 53.0   # sole extends this far in front of the ankle centre (-Y)
SOLE_BACK = 57.0    # ... and this far behind it (+Y)
SOLE_HALF_W = 46.0
PAD_W = 22.0         # rubber corner pads, lateral size
PAD_L = 26.0         # rubber corner pads, fore-aft size

# ---------------------------------------------------------------- torso
TORSO_HALF_W = 98.0
TORSO_Y = (34.0, 102.0)     # pod front (faces -Y) and back
POD_TOP = 356.0             # top of the pod
POD_WALL = 2.5
POD_R_SIDE = 26.0           # plan radius of the pod's vertical edges
POD_R_TOP = 22.0            # radius of the pod's top edges
VISOR_Z = (318.0, 338.0)    # smoked band across the front
HANDLE_R = 36.0             # outer radius of the carry handle arch
PELVIS_Z = 270.0            # underside of the pelvis plate
YAW_HORN_FACE_Z = 266.5     # yaw horn face (the yaw link plate hangs below it)

# ---------------------------------------------------------------- materials
DENSITY = {            # kg / mm^3
    "aluminium": 2.70e-6,
    "pla": 1.24e-6 * 0.55,   # printed at about 55 % effective fill
    "rubber": 1.15e-6,
    "pcb": 1.85e-6,
}
BATTERY = dict(size=(105.0, 34.0, 25.0), mass=0.185)   # 3S 2200 mAh LiPo
ELECTRONICS_MASS = 0.080    # Teensy 4.1, carrier board, IMU, regulator
BATTERY_Y = 67.9    # battery centre (Y); moves the CoM fore and aft
PCB_Y = 67.9

# ---------------------------------------------------------------- foot shape
TOE_R = 20.0        # plan radius of the two toe corners
HEEL_R = 10.0       # plan radius of the two heel corners
ARCH_R = 50.0       # inner-edge arch: radius ...
ARCH_DEPTH = 6.0    # ... and depth at its deepest point
