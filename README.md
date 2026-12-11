# GO2B — 12-DoF Bipedal Robot

**ZMP Preview Control · DCM Push Recovery · Whole-Body Control · Rough-Terrain Walking · MuJoCo**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://github.com/giraycevher/12-DoF-Bipedal-Robot/actions/workflows/python-package.yml/badge.svg)
![Simulator](https://img.shields.io/badge/simulator-MuJoCo-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Paper](https://img.shields.io/badge/paper-UMTIK%202026-lightgrey)

| Walking (ZMP preview + IK) | 30 N push, DCM recovery | Whole-body torque control | Rough terrain |
| :---: | :---: | :---: | :---: |
| ![Walking](assets/ik_walk.gif) | ![Push recovery](assets/ik_push.gif) | ![Whole-body control](assets/wbc_walk.gif) | ![Rough terrain](assets/rough_terrain_walk.gif) |

**GO2B** is a custom-built 12-DoF biped designed for low-budget hardware such as the Teensy 4.1. This repository holds its simulation and control software in Python on [MuJoCo](https://mujoco.org/).

> **Do the heavy math offline. Keep the real-time loop tiny.** Walking trajectories are planned ahead of time (ZMP preview control); a light online loop (LQR + DCM) only corrects errors.

Simulation-only release: the firmware is not included and sim-to-real transfer is future work.

---

## Paper

> Ünver, H. Ö., Lotfi, B., Eser, G. C., Ecevit, O. (2026). **"Development of Model Predictive Controlled 12-DoF Bipedal Robot: A Two-Phase Control Architecture Tailored for Low-Budget Bipedal Systems."** *21st International Conference on Machine Design and Production (UMTIK 2026), Istanbul, Türkiye.* [PDF](assets/Development_of_Model_Predictive_Controlled_12-DoF_Bipedal_Robot.pdf)

## My Contributions

I was responsible for the main software and control development of GO2B:

- Python and MuJoCo simulation environment
- ZMP preview-control pipeline and online LQR stabilization
- DCM-based corrective foot placement
- Analytical inverse kinematics for the 6-DoF legs
- Embedded software for the physical robot; IMU and foot-contact sensing integration and calibration
- Telemetry, data-logging and experiment tools; running and analyzing the experiments
- Technical figures and results; the complete conference paper and final manuscript
- Refactoring, documenting and maintaining the public codebase

The publication was produced with the technical, academic and supervisory contributions of all listed authors; the manuscript was written by Giray Cevher Eser.

---

## Features

- **Two-phase control:** offline ZMP preview control (LIPM + DARE) plans the CoM; an online LQR stabilizer corrects balance in real time.
- **DCM push recovery:** moves the next foot landing toward the capture point; survives a 30 N lateral push.
- **Whole-body control:** `main_wbc.py` sends joint **torques** from a 1 kHz quadratic program (dynamics, contact forces, friction, torque limits); the true CoM follows the plan within about 7 mm RMS.
- **Rough-terrain walking:** `main_terrain.py` walks over forest-floor-like ground with terrain-aware swing, slope-adapted feet and an ankle balance loop.
- **Analytical IK**, push visualization, video recording, telemetry plots, and 56 automated tests on GitHub Actions.

## How It Works

The robot is modeled as a point mass at constant height $z_c$ (LIPM):

$$\ddot{x} = \omega^2 (x - p), \qquad \omega = \sqrt{g / z_c}$$

where $x$ is the centre of mass (CoM) and $p$ the zero-moment point (ZMP), which must stay inside the foot. **Preview control** plans the CoM so that the ZMP follows the footsteps ahead. When the robot is pushed, the **divergent component of motion** (capture point)

$$\xi = x + \dot{x} / \omega$$

jumps away from the foot, and the controller moves the next footstep toward it. Analytical **inverse kinematics** turns the CoM and foot targets into 12 joint angles.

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

---

## Quick Start

Python 3.10 or newer.

```bash
git clone https://github.com/giraycevher/12-DoF-Bipedal-Robot.git
cd 12-DoF-Bipedal-Robot
pip install -r requirements.txt

python main.py                               # flat-ground walking (viewer)
python main.py --push 30 --push-axis lat     # 30 N lateral push at t = 6 s
python main.py --push 30 --push-viz ball     # push with a real ball impact
python main_wbc.py                           # whole-body torque control
python main_terrain.py --rough 1.0           # rough terrain
python main.py --headless --record walk.mp4  # no window, record a video
python -m pytest                             # automated tests
```

Every script accepts `--headless`, `--time`, `--record FILE.mp4` and `--help`. All gains and limits are in `config/parameters.py`.

```
├── main.py / main_terrain.py / main_wbc.py   # entry points
├── robot_walk.xml                            # MuJoCo model (full CAD meshes, 2.99 kg)
├── config/parameters.py                      # every tunable number
├── kinematics/leg_ik.py                      # analytical IK / FK
├── controllers/                              # preview control, DCM, whole-body control, QP solver
├── planners/                                 # flat and terrain footstep planners
├── sim/                                      # MuJoCo wrapper, terrain generator
├── utils/ tools/ tests/ docs/ assets/
```

---

## Results

### Flat ground (`main.py`)

Undisturbed walking covers 0.72 m in 14 s. With a 30 N, 0.1 s lateral push the robot keeps walking with DCM on and falls with `--no-dcm`.

| Undisturbed | 30 N lateral push |
| :---: | :---: |
| ![Scenario 1 graph](assets/result1.png) | ![Scenario 2 graph](assets/result2.png) |

### Whole-body control (`main_wbc.py`)

Every millisecond a QP chooses joint accelerations and sole-corner contact forces so that the **true** CoM follows the plan, subject to the floating-base dynamics, friction cones and motor torque limits; the resulting torques go to the motors. It is solved in 1–2 ms by a small built-in ADMM solver. Step-by-step derivations (Turkish): [`docs/wbc_tr.md`](docs/wbc_tr.md).

| Walking | 5 N lateral push |
| :---: | :---: |
| ![WBC walking](assets/wbc_walk.gif) | ![WBC push](assets/wbc_push.gif) |

| Scenario | Outcome | True-CoM error (RMS / max) | Peak torque |
| --- | --- | --- | --- |
| Standing 6 s | stayed up | 0.9 / 1.8 mm | 6 % |
| 20 × 4 cm steps | walked 0.76 m | 6.7 / 12.6 mm | 40 % |
| 20 × 6 cm steps | walked 1.14 m | 7.3 / 12.6 mm | 39 % |
| 5 N lateral push | kept walking | 10.4 / 35.8 mm | 40 % |
| 10 N lateral push | fell | — | 100 % |

![WBC result](assets/wbc_result.png)

Push recovery is weaker than `main.py`: the planner has no double-support phase, so when support switches the CoM is about 78 mm from the new stance foot, whose sole is only ±46 mm wide.

### Rough terrain (`main_terrain.py`)

24 steps of 3 cm at 0.9 s per step. The controller adds terrain-aware swing, slope-adapted foot orientation, early touchdown and an ankle balance loop. Methods note (Turkish): [`docs/rough_terrain_methods.pdf`](docs/rough_terrain_methods.pdf); code guide: [`docs/code_guide_tr.pdf`](docs/code_guide_tr.pdf).

| Experiment | Result |
| --- | --- |
| Flat, `--rough 0.3`, `--rough 0.6` | walked, 0.68 m |
| `--rough 1.0`, 6 terrains | 6 / 6 walked |
| `--rough 1.5`, 3 terrains | 3 / 3 walked |
| `--rough 2.0` | fell |
| `--rough 1.0 --blind` (no height map) | walked, 0.65 m |

![Rough-terrain result](assets/rough_terrain_result.png)

---

## Hardware

| Subsystem | Choice |
| --- | --- |
| Processing | Teensy 4.1 (500 Hz stabilization loop) |
| Actuation | ST series serial bus servos (e.g. ST 3025) |
| Sensing | MPU6050 IMU; FSR foot pads for ground force and ZMP |

![Prototype](assets/prototype.jpeg)

## Limitations and Roadmap

- Simulation only, MuJoCo only; actuator dynamics and sensor noise are not modeled in detail.
- The terrain controller reads the ground height from the simulator.
- Push tests are single runs at a fixed time, not a full recovery envelope.

Next: WBC double-support phase and hip strategy, faster terrain gait, perception-based height map, actuator and sensor models, processor-in-the-loop on a Teensy 4.1, firmware release and sim-to-real validation.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| No window (remote server, WSL, CI) | Use `--headless`. |
| Recording fails on Linux without a display | Set `MUJOCO_GL=egl` or `osmesa`, or run under `xvfb-run`. |
| Simulation too slow or too fast | `--speed 1.0` = real time, `0` = as fast as possible. |

---

## Citation

```bibtex
@inproceedings{unver2026go2b,
  title     = {Development of Model Predictive Controlled 12-DoF Bipedal Robot: A Two-Phase Control Architecture Tailored for Low-Budget Bipedal Systems},
  author    = {{\"U}nver, Hakk{\i} {\"O}zg{\"u}r and Lotfi, B. and Eser, Giray Cevher and Ecevit, O.},
  booktitle = {21st International Conference on Machine Design and Production (UMTIK)},
  year      = {2026},
  address   = {Istanbul, T{\"u}rkiye}
}
```

## References

- S. Kajita et al., "Biped walking pattern generation by using preview control of zero-moment point," *ICRA*, 2003.
- J. Pratt et al., "Capture Point: A Step toward Humanoid Push Recovery," *IEEE-RAS Humanoids*, 2006.
- J. Englsberger, C. Ott, A. Albu-Schäffer, "Three-Dimensional Bipedal Walking Control Based on Divergent Component of Motion," *IEEE T-RO*, 2015.
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.

## License

[MIT](LICENSE)
