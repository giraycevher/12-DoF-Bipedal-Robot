# GO2B: 12-DoF Bipedal Robot

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://github.com/giraycevher/12-DoF-Bipedal-Robot/actions/workflows/python-package.yml/badge.svg)
![Simulator](https://img.shields.io/badge/simulator-MuJoCo-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Paper](https://img.shields.io/badge/paper-UMTIK%202026-lightgrey)

GO2B is a 12-DoF biped robot we built at TOBB ETÜ. The idea was to make a biped that can walk and recover from pushes on cheap hardware like a Teensy 4.1. This repo has the simulation and control code in Python with [MuJoCo](https://mujoco.org/).

The main idea is simple: the heavy computation (ZMP preview control) is done offline before walking, and while walking only a light loop (LQR + DCM) corrects the errors.

| Walking, ZMP preview + IK | 15 N push, DCM recovery | Rough terrain |
| :---: | :---: | :---: |
| ![Walking](assets/ik_walk.gif) | ![Push recovery](assets/ik_push.gif) | ![Rough terrain](assets/rough_terrain_walk.gif) |
| Square route, torque control (2.5× speed) | 10 N push, torque control | 180° turn |
| ![Square route](assets/wbc_square.gif) | ![WBC push](assets/wbc_push.gif) | ![Spin](assets/wbc_spin.gif) |

Blue and orange marks are the planned footprints, yellow dots are the path of the center of mass.

Only the simulation is here. The firmware is not included and testing on the real robot is future work.

## Paper

Ecevit, O., Eser, G. C., Lotfi, B., Ünver, H. Ö. (2026). "Development of Model Predictive Controlled 12-DoF Bipedal Robot." In *Proceedings of the 21st International Conference on Machine Design and Production (UMTIK 2026)*, pp. 216–235, Istanbul, Türkiye. [Proceedings PDF](https://2026.umtik.com/files/Proceedings/UMTIK_2026_Proceedings.pdf)

## My part

I did most of the software and control work:

- the Python/MuJoCo simulation
- ZMP preview control and the online LQR stabilizer
- DCM-based foot placement for push recovery
- analytical inverse kinematics of the 6-DoF legs
- embedded software on the real robot, IMU and foot contact sensors
- the experiments, figures and writing the paper

The paper was done together with all the authors listed above.

## How it works

The robot is modeled as a point mass at a constant height $z_c$ (linear inverted pendulum, LIPM):

$$\ddot{x} = \omega^2 (x - p), \qquad \omega = \sqrt{g / z_c}$$

Here $x$ is the center of mass (CoM) and $p$ is the zero moment point (ZMP), which has to stay inside the foot. Preview control plans the CoM so that the ZMP follows the footsteps that are coming. When the robot is pushed, the capture point

$$\xi = x + \dot{x} / \omega$$

moves away from the foot, and the controller moves the next footstep toward it. Inverse kinematics turns the CoM and foot targets into 12 joint angles.

```mermaid
flowchart LR
    subgraph OFF["Offline"]
        P[Step planner] --> Z[ZMP preview control<br/>LIPM + DARE]
    end
    subgraph ON["Online loop"]
        Z --> IK[Analytical IK] --> S[(MuJoCo / robot)]
        S --> L[LQR stabilizer] --> IK
        S --> D[DCM push recovery] -- foot correction --> IK
    end
```

Later I also added a whole-body controller (`main_wbc.py`). Instead of joint angles it sends torques. Every millisecond a QP picks joint accelerations and contact forces so that the real CoM follows the plan, while respecting the robot dynamics, friction and torque limits. There is also a footstep planner for turning and sideways steps. The derivations are in [`docs/wbc_tr.md`](docs/wbc_tr.md) (in Turkish).

## How to run

Python 3.10+.

```bash
git clone https://github.com/giraycevher/12-DoF-Bipedal-Robot.git
cd 12-DoF-Bipedal-Robot
pip install -r requirements.txt

python main.py                               # walking on flat ground
python main.py --push 15 --push-axis lat     # 15 N side push at t = 6 s
python main_wbc.py                           # whole-body torque control
python main_wbc.py --route square            # also: turn, spin, side
python main_terrain.py --rough 1.0           # rough terrain
python tools/push_benchmark.py               # push test (~20 min)
python -m pytest
```

All scripts have `--headless`, `--record FILE.mp4` and `--help`. Gains and limits are in `config/parameters.py`. If recording fails on Linux without a display, set `MUJOCO_GL=egl`.

```
├── main.py, main_terrain.py, main_wbc.py
├── robot_walk.xml            # MuJoCo model built from the CAD (1.42 kg)
├── cad/                      # CAD as code: STEP, STL meshes, checks (see cad/README.md)
├── config/parameters.py
├── kinematics/leg_ik.py
├── controllers/              # preview control, DCM, whole-body control, QP solver
├── planners/                 # footstep planners
├── sim/                      # MuJoCo wrapper, terrain generator
├── tools/push_benchmark.py
├── utils/ tests/ docs/ assets/
```

## Results

### Flat ground (`main.py`)

Without disturbance the robot walks 0.72 m in 14 s. With a 15 N, 0.1 s side push it keeps walking when DCM is on, and falls with `--no-dcm`.

| No push | 15 N side push |
| :---: | :---: |
| ![Scenario 1 graph](assets/result1.png) | ![Scenario 2 graph](assets/result2.png) |

### Whole-body control (`main_wbc.py`)

| Test | Result | CoM error (RMS / max) | Peak torque |
| --- | --- | --- | --- |
| Standing 6 s | stayed up | 0.5 / 1.1 mm | 2% |
| 20 × 4 cm steps | walked 0.80 m | 3.9 / 5.8 mm | 30% |
| 20 × 6 cm steps | walked 1.20 m | 4.5 / 6.8 mm | 30% |
| 90° turn | heading error 0.0° | 3.7 / 5.9 mm | 30% |
| 180° turn on the spot | heading error 0.2° | 3.3 / 5.8 mm | 30% |
| Square route | back within 3 mm of the start | 3.9 / 5.8 mm | 31% |
| Sideways and back | back within 2 mm | 3.4 / 6.9 mm | 35% |

### Push test

A 0.1 s side push is applied at 5 different moments of a step, and the table shows how often the robot keeps walking (`tools/push_benchmark.py`).

| Side push | 5 N | 10 N | 15 N | 20 N | 25 N | 30 N |
| --- | --- | --- | --- | --- | --- | --- |
| IK + servos + DCM (`main.py`) | 100% | 40% | 20% | 0% | 0% | 0% |
| WBC with double support | 100% | 40% | 0% | 0% | 0% | 0% |
| WBC without double support | 80% | 20% | 0% | 0% | 0% | 0% |

![Push benchmark](assets/push_benchmark.png)

The robot weighs only 1.42 kg, so a 10 N push already changes its speed by 0.7 m/s. Both controllers keep walking after 10 N pushes at 2 of the 5 moments, and the double support phase still helps the WBC (100% vs 80% at 5 N). For bigger pushes the WBC would need step timing adaptation.

### Rough terrain (`main_terrain.py`)

24 steps of 3 cm, 0.9 s per step. For this I added terrain-aware swing, foot orientation that follows the slope and an ankle balance loop. Notes (in Turkish): [`docs/rough_terrain_methods.pdf`](docs/rough_terrain_methods.pdf), [`docs/code_guide_tr.pdf`](docs/code_guide_tr.pdf).

| Terrain | Result |
| --- | --- |
| Flat, `--rough 0.3`, `--rough 0.6` | walked 0.68 m |
| `--rough 1.0`, 6 terrains | 6 / 6 walked |
| `--rough 1.5`, 3 terrains | 2 / 3 walked |
| `--rough 2.0` | fell |
| `--rough 1.0 --blind` (no height map) | walked 0.59 m |

![Rough-terrain result](assets/rough_terrain_result.png)

## Hardware

| | |
| --- | --- |
| Processor | Teensy 4.1 (500 Hz loop) |
| Actuators | ST series serial bus servos (ST 3025) |
| Sensors | MPU6050 IMU, FSR pads under the feet |

The simulated robot is the CAD design in [`cad/`](cad/README.md): 69 parts, 1.42 kg.

![CAD model](assets/model_views.png)

## Limitations and next steps

- Only simulation, only MuJoCo. Actuator dynamics and sensor noise are not modeled in detail.
- The terrain controller gets the ground height from the simulator.
- Both controllers often fall after side pushes of 10 N and more. With a 0.36 s swing the capture point error grows about 14 times before the next step lands, and moving the foot alone was not enough.

Next: step timing adaptation for the WBC, a real height map from sensors, actuator and sensor models, running the controller on the Teensy, and testing on the real robot.

## Citation

```bibtex
@inproceedings{ecevit2026go2b,
  title     = {Development of Model Predictive Controlled 12-DoF Bipedal Robot},
  author    = {Ecevit, Ozan and Eser, Giray Cevher and Lotfi, Bahram and {\"U}nver, Hakk{\i} {\"O}zg{\"u}r},
  booktitle = {Proceedings of the 21st International Conference on Machine Design and Production (UMTIK 2026)},
  pages     = {216--235},
  year      = {2026},
  publisher = {Middle East Technical University},
  address   = {Istanbul, T{\"u}rkiye},
  url       = {https://2026.umtik.com/files/Proceedings/UMTIK_2026_Proceedings.pdf}
}
```

## References

- S. Kajita et al., "Biped walking pattern generation by using preview control of zero-moment point," *ICRA*, 2003.
- J. Pratt et al., "Capture Point: A Step toward Humanoid Push Recovery," *IEEE-RAS Humanoids*, 2006.
- J. Englsberger, C. Ott, A. Albu-Schäffer, "Three-Dimensional Bipedal Walking Control Based on Divergent Component of Motion," *IEEE T-RO*, 2015.
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.

## License

[MIT](LICENSE)
