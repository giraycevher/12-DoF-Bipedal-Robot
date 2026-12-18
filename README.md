# GO2B — 12-DoF Bipedal Robot

**ZMP Preview Control · Whole-Body Torque Control · Greenhouse Patrol Scenario · Turning & Sideways Walking · Push-Robustness Benchmark · Rough Terrain · MuJoCo**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://github.com/giraycevher/12-DoF-Bipedal-Robot/actions/workflows/python-package.yml/badge.svg)
![Simulator](https://img.shields.io/badge/simulator-MuJoCo-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Paper](https://img.shields.io/badge/paper-UMTIK%202026-lightgrey)

![Greenhouse patrol](assets/greenhouse_patrol.gif)

**Greenhouse patrol** (`python main_wbc.py --scenario greenhouse`, 3× speed): the biped walks an inspection round through a procedurally generated tomato greenhouse under whole-body torque control, takes a 5 N side-vent gust in aisle 2 and stops facing the plant row.

| Greenhouse, procedural scene | Rough terrain |
| :---: | :---: |
| ![Greenhouse scene](assets/greenhouse_scene.png) | ![Rough terrain](assets/rough_terrain_walk.gif) |

**GO2B** is a custom-built 12-DoF biped designed for low-budget hardware such as the Teensy 4.1. This repository holds its simulation and control software in Python on [MuJoCo](https://mujoco.org/).

> **Do the heavy math offline. Keep the real-time loop tiny.** Walking trajectories are planned ahead of time (ZMP preview control); a light online loop (LQR + DCM) only corrects errors.

Simulation-only release: the firmware is not included and sim-to-real transfer is future work.

---

## Paper

> Ecevit, O., Eser, G. C., Lotfi, B., Ünver, H. Ö. (2026). **"Development of Model Predictive Controlled 12-DoF Bipedal Robot."** In *Proceedings of the 21st International Conference on Machine Design and Production (UMTIK 2026)*, pp. 216–235, Istanbul, Türkiye. [Proceedings PDF](https://2026.umtik.com/files/Proceedings/UMTIK_2026_Proceedings.pdf)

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
- **DCM push recovery:** moves the next foot landing toward the capture point; keeps walking after a 15 N lateral push at any moment of the step.
- **Whole-body control:** `main_wbc.py` sends joint **torques** from a 1 kHz quadratic program (dynamics, contact forces, friction, torque limits); the true CoM follows the plan within about 3 mm RMS.
- **Turning and sideways walking:** a footstep planner with a double-support phase walks routes (90° turn, closed square, 180° spin, sideways) and ends within 0.5° of the planned heading.
- **Push-robustness benchmark:** `tools/push_benchmark.py` pushes each controller at five moments of the step and reports how often it keeps walking.
- **Greenhouse patrol scenario:** `--scenario greenhouse` builds a tomato greenhouse from code (120 plants with leaves, fruit trusses and flowers, film-covered beds, drip lines, pipe-rail heating, steel structure, crates, sun shadows; 2.2 M triangles, no downloaded assets), solves a 109-step route from its layout and records a captioned video with a moving camera.
- **Rough-terrain walking:** `main_terrain.py` walks over forest-floor-like ground with terrain-aware swing, slope-adapted feet and an ankle balance loop.
- **Analytical IK**, push visualization, video recording with footprints, telemetry plots, and 74 automated tests on GitHub Actions.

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
python main_wbc.py --scenario greenhouse     # greenhouse patrol (builds the scene on first run, ~7 s)
python main_wbc.py --route square            # walk a closed square (also: turn, spin, side)
python main_wbc.py --turn 90 --steps 12      # any turn / --side mix
python tools/push_benchmark.py               # push-robustness benchmark (~20 min)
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
├── planners/                                 # footstep planners: flat, turning + double support, terrain
├── scenes/                                   # procedural greenhouse (meshes, textures, MJCF) and patrol scenario
├── sim/                                      # MuJoCo wrapper, terrain generator
├── tools/push_benchmark.py                   # push-robustness benchmark
├── utils/ tests/ docs/ assets/
```

---

## Results

### Flat ground (`main.py`)

Undisturbed walking covers 0.72 m in 14 s. With a 30 N, 0.1 s lateral push the robot keeps walking with DCM on and falls with `--no-dcm`.

| Undisturbed | 30 N lateral push |
| :---: | :---: |
| ![Scenario 1 graph](assets/result1.png) | ![Scenario 2 graph](assets/result2.png) |

### Whole-body control (`main_wbc.py`)

Every millisecond a QP chooses joint accelerations and sole-corner contact forces so that the **true** CoM follows the plan, subject to the floating-base dynamics, friction cones and motor torque limits; the resulting torques go to the motors. It is solved in about 1 ms by a small built-in ADMM solver. The footstep planner puts a **double-support phase** (20 % of each step) between steps, so the weight moves to the new foot while both feet are down, and every step can **turn** or **step sideways**. Step-by-step derivations with numerical examples (Turkish): [`docs/wbc_tr.md`](docs/wbc_tr.md).

| Scenario | Outcome | True-CoM error (RMS / max) | Peak torque |
| --- | --- | --- | --- |
| Standing 6 s | stayed up | 0.9 / 1.8 mm | 6 % |
| 20 × 4 cm steps | walked 0.80 m (plan 0.80 m) | 3.0 / 4.7 mm | 35 % |
| 20 × 6 cm steps | walked 1.20 m (plan 1.20 m) | 3.3 / 5.1 mm | 35 % |
| `--route turn` (90° left) | heading error 0.0°, end point within 5 mm | 2.8 / 4.7 mm | 35 % |
| `--route spin` (180° on the spot) | heading error 0.1° | 2.5 / 4.7 mm | 35 % |
| `--route square` (closed loop) | heading error 0.5°, back within 5 mm of the start | 3.0 / 4.7 mm | 35 % |
| `--route side` (sideways and back) | back within 5 mm | 2.7 / 5.2 mm | 39 % |

### Greenhouse patrol (`main_wbc.py --scenario greenhouse`)

The route goes down aisle 1, turns left onto the concrete main path, crosses to aisle 2, turns left again, walks back up aisle 2 and turns on the spot to face the plants: 109 steps of 5 cm and +270° of turning in 53 s. The number of straight steps in each leg is solved from the greenhouse layout, so each turn ends on the centre line of the next aisle. Derivation with a numerical example (Turkish): [`docs/wbc_tr.md`](docs/wbc_tr.md), section 11.

| Side-vent gust in aisle 2 (0.1 s) | Outcome | Heading error | True-CoM error (RMS / max) |
| --- | --- | --- | --- |
| none | walked, end point within 5 mm of the plan | −0.3° | 3.3 / 4.8 mm |
| 5 N (default) | walked, end point within 5 mm of the plan | −0.3° | 3.4 / 10.1 mm |
| 8 N | fell at t = 40 s | – | – |

The scene is visual only: plants, pipes and crates do not collide with the robot, which walks on the flat floor.

### Push-robustness benchmark

A push of 0.1 s is applied at 5 moments spread over one step period (a push at lift-off is much harder than one before touchdown); the table gives how often the robot keeps walking. 180 runs, `python tools/push_benchmark.py`.

| Lateral push | 5 N | 10 N | 15 N | 20 N | 25 N | 30 N |
| --- | --- | --- | --- | --- | --- | --- |
| IK + servos + DCM stepping (`main.py`) | 100 % | 100 % | 100 % | 40 % | 40 % | 40 % |
| WBC + double support (`main_wbc.py`) | 100 % | 100 % | 40 % | 20 % | 20 % | 20 % |
| WBC, no double support (`--ds-ratio 0`) | 100 % | 60 % | 0 % | 0 % | 0 % | 20 % |

Forward pushes: all three keep walking at 10 N and fall from 15 N.

![Push benchmark](assets/push_benchmark.png)

The double-support phase is what makes the torque controller robust to 10 N at any moment. The stiff position-controlled walker is still more robust to larger lateral pushes; the WBC needs step timing adaptation for those (see the roadmap).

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
- The greenhouse is a visual scene: the robot does not touch the plants or step over the heating pipes.
- The WBC falls after lateral pushes above 15 N at most moments of the step: with a 0.36 s swing the capture-point error grows about 13 times (e^(ωT)) before the next touchdown. Moving the landing point alone did not help in tests.

Next: step timing adaptation and hip strategy for the WBC, faster terrain gait, perception-based height map, actuator and sensor models, processor-in-the-loop on a Teensy 4.1, firmware release and sim-to-real validation.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| No window (remote server, WSL, CI) | Use `--headless`. |
| Recording fails on Linux without a display | Set `MUJOCO_GL=egl` or `osmesa`, or run under `xvfb-run`. |
| Simulation too slow or too fast | `--speed 1.0` = real time, `0` = as fast as possible. |

---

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
