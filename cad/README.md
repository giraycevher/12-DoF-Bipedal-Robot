# CAD

The robot's mechanical design is written as code with
[CadQuery](https://cadquery.readthedocs.io/). The same script writes the STEP
files for manufacturing and the STL meshes that the MuJoCo model uses, so the
simulation is the CAD, part for part.

![Model views](../assets/model_views.png)

## Rebuild

```bash
pip install -r cad/requirements.txt
python cad/build_cad.py            # STEP + STL + cad/parts.json, checks that the legs are mirror images
python cad/build_mjcf.py           # robot_walk.xml from cad/parts.json and assets/meshes
python cad/check_interference.py   # no parts inside each other, joint ranges are free
```

| File | What it is |
| --- | --- |
| `params.py` | All dimensions: joint axes, servo case, brackets, foot, torso, densities |
| `frames.py` | MuJoCo body frames, the same as `kinematics/leg_ik.py` |
| `build_cad.py` | The 69 parts, the mirror check and the export |
| `build_mjcf.py` | Writes `robot_walk.xml`: one mesh geom per part, inertia summed from the parts |
| `check_interference.py` | Mesh boolean checks on the exact simulation meshes |
| `step/go2b_assembly.step` | Whole robot, coloured, for any CAD program |
| `step/parts/*.step` | One file per part, in the robot's standing pose |

## Design

- 12 serial bus servos (ST/STS 3xxx size case, 45.2 × 24.7 × 32.5 mm).
- Torso: a rounded white pod on a graphite base, with a smoked face band and a teal light strip in front, an arched carry handle on top and cooling slots at the back. The battery (3S 2200 mAh) sits on a mid plate and the control board on a deck above it.
- Legs: 2.5 mm graphite anodised aluminium side plates with a bone profile (round lobes at the joints, a narrow waist, a teardrop cut-out), holding each servo on the horn side and on the idler side.
- White curved covers on the thighs and shins, and teal caps over the hip, knee and ankle axes. The covers sit outside the circles that the servo cases sweep, so they do not limit any joint.
- Feet: graphite sole with a round toe, a tighter heel and an arch on the inner edge, a teal toe cap, and four 1 mm rubber pads under the sole corners. Only the rubber pads collide with the ground.
- The right leg is built by the same code as the left one and is checked to be its exact mirror image.
- The joint axes are the kinematic skeleton of the controllers (`kinematics/leg_ik.py`), so the IK did not change.

Total mass 1.42 kg: servos 0.67 kg (+0.05 kg horns), aluminium 0.21 kg, PLA 0.22 kg, battery 0.19 kg, board 0.08 kg, rubber 0.005 kg.

Joint ranges in which no part runs into another (`config/parameters.py`):

| Joint | Range |
| --- | --- |
| hip yaw | ±34° |
| hip roll | ±46° |
| hip pitch | −57° … +103° |
| knee | −3° … +132° (checked in a crouch, hip and ankle pitch at half the knee angle) |
| ankle pitch | −54° … +86° |
| ankle roll | ±46° |

## Assumptions

Servo masses (56 g case + 4 g horn), the battery and board masses and the
material densities are estimates, not weighed parts. Bolts, wires and
bearings are not modelled.
