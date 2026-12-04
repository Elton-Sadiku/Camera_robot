# Meshari: the arm touches the egg the camera sees

How the meshari robot in Isaac Sim finds an egg with the real Intel RealSense D455 camera and touches it with the tip
of its index finger: the robot itself, how the egg is detected and chosen, how the arm motion is planned, how
everything is started, the settings, the tests, and the limits.

Everything here is **simulation**: the real camera sees the real egg, and the **simulated** arm in Isaac Sim touches
the **simulated twin** of that egg. No real motor is driven.

---


> **Files now (clean-up 2026-12-02).** The project holds only what the robot needs to run plus the latest packages:
> `run_robot.sh` (start Isaac Sim + the scene), `Meshari2arm_O6.usd` (the scene) with `LinkerO6/*/linkerhand_o6_*`
> (the O6 hands it loads), `meshari2arm_brain.py` and `o6_hand_control.py` (started by the scene), the arm program
> `touch_egg.py` + `touch_settings.py` / `arm_model.py` / `motion_planner.py` / `egg_tracking.py` (touch_egg.py split
> into parts, same behaviour - checked bit for bit), `ready_cache.json` (the saved rise), `open_in_isaac.py`,
> `Read_acuator/` (ROS 2 motor reader) and `STM32_CAN_Bridge/` (Nucleo firmware, `build/can_bridge.bin`).
> Everything else mentioned in the sections below (build scripts, test files, the old scenes `Meshari2arm.usd`,
> `meshari 1 (1).usd`, `MeshariHand.usd`, the hands' URDF / meshes, the unit tests) was moved, not deleted, to
> `~/Desktop/Mesharimovmentarm_removed_2026-12-02/`. Settings that sections below give as "in touch_egg.py" are now in
> `touch_settings.py`.


> **How to read this document (3 December 2026):** it is the project's development log. The current state is in
> the main `README.md`, section 13 (known limits), 23 (current robot / detection) and 24 (real motors and power).
> Older sections describe earlier stages; files they mention that are no longer in the repository (the YOLO path
> `ros2/egg_xyz.py` / `egg_yolo.launch.py`, `isaac/`, the measuring and recording scripts) are in git history.

## Contents
1. [Quick start](#1-quick-start)
2. [The whole system at a glance](#2-the-whole-system-at-a-glance)
3. [The robot: joints and degrees of freedom](#3-the-robot-joints-and-degrees-of-freedom)
4. [Coordinates, table and reach](#4-coordinates-table-and-reach)
5. [Detecting the egg](#5-detecting-the-egg)
6. [Choosing the right egg](#6-choosing-the-right-egg)
7. [Moving the arm](#7-moving-the-arm)
8. [The behaviour while running](#8-the-behaviour-while-running)
9. [Starting everything](#9-starting-everything)
10. [Files](#10-files)
11. [Settings reference](#11-settings-reference)
12. [Tests and results](#12-tests-and-results)
13. [Known limits and next steps](#13-known-limits-and-next-steps)
14. [Troubleshooting](#14-troubleshooting)
15. [How the work went (timeline)](#15-how-the-work-went-timeline)

---

## 1. Quick start

**One command** (camera + detection + Isaac Sim + the arm):
```bash
cd ~/Desktop/camera/Camera1/Task2 && scripts/start_all.sh
```
or

**Open the scene file and press Play:**
1. `cd ~/Desktop/camera/Camera1/Task2 && isaac/isaac_ros2.sh` (Isaac Sim with ROS 2)
2. File → Open → `~/Desktop/Mesharimovmentarm/Meshari2arm.usd`, allow its script when asked
3. **Play** - the camera + detection start in their own window, the twin egg follows the real egg, the arm touches it.

Put the real egg **30–50 cm in front of the camera** (the distance `egg_xyz` prints), near the middle.
Stop: Ctrl+C in the terminal (or Stop / close in Isaac Sim).

---

## 2. The whole system at a glance

```
 real egg ──► D455 camera (colour + depth, 30 fps)
                │  realsense2_camera
                ▼
            yolo_ros (model egg_ball_ls_yolov8s.pt, GPU)        one box per object (agnostic NMS)
            yolo_node ─► tracking_node (ByteTrack, stable id) ─► detect_3d_node (depth in the box → X, Y, Z)
                │  /yolo/detections_3d
                ▼
            ros2/egg_xyz.py   filters: class "egg", score ≥ 0.70, not the same object as a surer "ball",
                │             20 cm – 1 m from the camera, egg-sized (2–10 cm)
                │  /egg/points (all eggs, base_link)  +  /egg/scores (their scores)  +  /egg/point (best)
                ▼
 Isaac Sim ─ egg TWIN: every real egg → a sim egg at the same place (real → sim shift, height above the table)
                │
                ▼
            touch_egg.py (inside Isaac Sim)
              1. choose the egg: steadiest + surest, remembered once touched
              2. wait until it is still, lock its position
              3. plan: inverse kinematics + whole-hand collision check + one smooth human-like path
              4. play it: joint drive targets every frame; hold if the egg disappears; back home
              5. 5 s later: look again, touch again
```

---

## 3. The robot: joints and degrees of freedom

The robot ("meshari", file `meshari 1.usd`) is a fixed torso with **two arms with hands**. The base is fixed to the
world (`root_joint`), so the robot itself does not drive around.

* **26 revolute joints** = **26 degrees of freedom (DOF)**: **13 per side** = 7 arm + 6 hand.
* **15 fixed joints** (0 DOF): the base, the two shoulder-blade mounts, and the outer finger segments (each finger has
  ONE moving joint at the knuckle; the segments after it are glued to it).
* Every revolute joint has an angular drive (motor) with a target angle. In the file: stiffness 30, damping 10.
  For the arm joints the arm script uses **stiffness 2000, damping 100** so the arm really follows its targets
  (`Meshari2arm.usd` has these values saved).

Directions in `base_link`: **forward = −Y, left = +X, up = +Z**. At rest (all angles 0) the arms hang straight
down. The "movement" column describes the motion starting from that pose.

### Arm joints (controlled by `touch_egg.py`) - 7 DOF per arm

| # | Joint | Axis (in the file → in the world) | Range LEFT arm | Range RIGHT arm | Movement (human equivalent) |
|---|---|---|---|---|---|
| 1 | `Blade` | X → left-right axis | −90° … +90° | −90° … +90° | swings the whole arm **forward / backward** (shoulder flexion / extension) |
| 2 | `Shoulder` | Y → forward-back axis | 0° … +90° | −90° … 0° | lifts the arm **sideways, away from the body** (abduction) |
| 3 | `Biceps` | Z → along the upper arm | −45° … +45° | −45° … +45° | **turns the upper arm** about its own length (humeral rotation) |
| 4 | `Elbow` | X → left-right axis | −100° … 0° | 0° … +120° | **bends the elbow** (flexion) |
| 5 | `Forearm` | Z → along the forearm | −30° … +170° | −170° … +30° | **twists the forearm** (pronation / supination) |
| 6 | `Wrist_lr` | Y → forward-back axis | −15° … +15° | −15° … +15° | tilts the hand **left / right** (radial / ulnar deviation) - very small range |
| 7 | `Wrist` | X → left-right axis | 0° … +40° | −40° … 0° | bends the hand **up / down** (wrist flexion) - one direction only |

The left and right arms are mirror images: the axes of some joints point the other way, so the signs of their
ranges are swapped (e.g. Elbow −100…0 left, 0…+120 right). The two arms are **not exact mirrors** in the file
(different ranges for Elbow, Forearm), which is why the left arm sometimes cannot do what the right arm can.

7 DOF per arm is one more than the 6 needed to place a fingertip anywhere *and* orient it: the arm is
**redundant**, like a human arm - the same fingertip position can be reached with many elbow positions. The planner
uses this freedom to keep the rest of the hand away from the egg and the table (section 7).
**Limitation:** the wrist moves very little (±15° and 0–40°), so the finger can **not** point straight down at an
egg; it always touches at a slant (finger direction about 35–55° below horizontal).

### Hand joints (not moved - held at 0) - 6 DOF per hand

| Joint | Axis | Range | Movement |
|---|---|---|---|
| `Index`, `Middle`, `Ring`, `Pinky` | knuckle axis (≈ left-right) | −60° … 0° | curls the whole finger (the finger segments after the knuckle are fixed) |
| `Thumb_lr` | Z (vertical) | −30° … 0° | swings the thumb sideways (abduction) |
| `Thumb` | diagonal | −60° … 0° | curls the thumb |

Note: in the file, several hand joints have an **empty axis** (`Left_Index`, `Left_Ring`, `Left_Pinky`,
`Left_Thumb`, and on the right `Index`, `Middle`, `Ring`, `Pinky`, `Thumb`). They need a real axis before the
fingers can be used for grasping (section 13).

### Summary

| | Count |
|---|---|
| Revolute joints (DOF) | 26 (13 per side) |
| Moved by the arm script | 14 (7 per arm) - one arm at a time |
| Held still | 12 (the hands) |
| Fixed joints | 15 |
| Mobile base | none (fixed) |

The **touching point** is the tip of the index finger: the mesh point of its last segment farthest from the knuckle,
found automatically from the USD. The kinematic model built from the USD reproduces the file's own pose with
**0.00 mm** error.

---

## 4. Coordinates, table and reach

* **base_link** (robot frame) = Isaac Sim world: origin on the floor, forward −Y, left +X, up +Z.
* The robot's centre is at x = 0.13. Shoulders: right arm at x ≈ 0.01, left arm at x ≈ 0.25, height 1.26 m.
* **Sim test table**: top at **z = 0.953 m**, near edge at **y = −0.243** (20 cm in front of and 20 cm below the
  camera), 1.10 m wide (x −0.42 … 0.68), 0.60 m deep.
* **Real → sim**: the real camera's middle is at (0, 0) in the real `base_link`, the sim camera slot at
  (0.1306, −0.043), so the twin shifts every real egg by **(+0.1306, −0.043)**. Height: the sim egg keeps its height
  above the table (real table on the desk rig z = 1.011).

**Reach (operation zone)** - where the fingertip can touch a lying egg (`operation_zone.png`, computed with the
first version of the planner; the current one covers about the same area):

| | Left–right (x) | Forward (from the robot) |
|---|---|---|
| Left arm | −0.04 … 0.68 m | 0.26 … 0.64 m |
| Right arm | −0.42 … 0.30 m | 0.26 … 0.64 m |
| Both arms | −0.04 … 0.28 m | up to 0.56 m |

In terms of the real camera: put the egg where `egg_xyz` prints **~30–52 cm** from the camera. Closer than ~28 cm
the twin lands in front of the sim table or the hand has no room; farther than ~55 cm the arm cannot reach.
About **63 of 77** test spots on the table are reachable with a clean path; the rest are at the edges.

---

## 5. Detecting the egg

The detection project is in `~/Desktop/camera/Camera1/Task2` (its own README has all the details); here is what
matters for the arm, and what was changed today.

1. **Camera** - the D455 gives a colour image and a depth image aligned to it (30 fps).
2. **Model** - a YOLOv8s trained on real and Isaac Sim images with two classes, **egg** and **ball** (so a
   ping-pong ball is not called an egg). It runs on the GPU (RTX 5070, ~4 ms per image).
3. **One box per object** *(new)* - `agnostic_nms` is on in `ros2/egg_yolo.launch.py`. Before, an object could get
   an "egg" box AND a "ball" box at the same time (overlap removal only worked within one class).
4. **Tracking** - ByteTrack gives every object a stable id (`#1`, `#42`, ...).
5. **3D** - the depth pixels inside the box give the egg's X, Y, Z in `base_link`.
6. **Filters in `ros2/egg_xyz.py`**:
   * class must be `egg`;
   * **score ≥ 0.70** *(new)* - a white ping-pong ball was sometimes called "egg" at 0.2–0.75 for a frame; real eggs
     scored 0.77+;
   * **not the same object as a surer "ball"** *(new)* - an egg box within 3 cm of a ball box that scores at least
     as high is dropped;
   * 20 cm – 1 m from the camera; real size 2–10 cm.
7. **Outputs** - `/egg/points` (all accepted eggs), `/egg/scores` *(new: their scores, same order)*, `/egg/point`
   (the best one).
8. **Twin in Isaac Sim** - each real egg gets a sim egg at the same place (up to 6), hidden 1 s after the camera
   loses it.

**What the scores look like in practice** (measured today):

| Object | Average "egg" score |
|---|---|
| Real egg lying on the table | 0.88 – 0.90 |
| Real egg up on a can (bright wall behind) | ~0.78 |
| White ping-pong ball with red print | ~0.77 (single frames up to 0.90) |
| Other round objects | 0.72 – 0.76 |

So the score alone separates a real egg *on the table* from the ball, but not an egg in an unusual place. That is
why the egg choice (next section) uses more than the score.

---

## 6. Choosing the right egg

All of this is in `touch_egg.py` (`EggTracker`, `SteadyEgg`, `pick_egg`). It runs every frame (~60 times a second).

1. **Track every egg** over the last **2 s**: how much of that time it was detected (**stability**, 0–1) and its
   **average score** (from `/egg/scores`, matched to the sim egg by position).
2. **Pick, in this order:**
   1. **The remembered egg** - the egg the arm went to last time, as long as the camera keeps seeing it (it is
      followed when it moves). It only needs an average score of **0.70**, because a real egg in an odd place
      scores as low as a look-alike - but "the one I touched" is known.
   2. **A sure egg** - stability ≥ 0.5 and average score **≥ 0.80**, the best by stability × score.
   3. **A clear leader** - when several eggs are in view: average **≥ 0.75** and at least **0.03 higher** than every
      other egg (e.g. egg on a can 0.78 vs object on the table 0.74).
   * An egg the arm **cannot reach safely** is skipped until it is moved (3 cm) or out of view for 2 s.
   * A **lone** egg below 0.80 is not touched (it could be a look-alike ball).
3. **Wait until it is still** - the chosen egg must stay within 5 mm for **0.8 s**; then its position is locked
   (median of that time) for the whole motion.

---

## 7. Moving the arm
* 

### 7.1 The model of the arm
* Read from the USD: for each of the 7 joints its two attachment frames, axis and limits → forward kinematics
  (joint angles → hand pose). Checked: 0.00 mm against the file.
* The **whole hand** as ~2400 points (palm and all finger segments, from the meshes), split into "the touching
  fingertip" (last 2 cm of the index finger) and "the rest of the hand".

### 7.2 Inverse kinematics (where must the joints be?)
* **Damped least squares** on the fingertip position (Jacobian by small joint steps, damping 0.02, steps ≤ 0.2 rad,
  joint limits respected).
* **Many starts at once (batched)**: the touch pose is solved from **300 start poses** in one go (numpy, all
  configurations at once - ~6× faster than one by one; the GPU would not help for problems this small).
* **Choosing among the solutions** (the arm is redundant):
  1. it must reach the point (< 3 mm);
  2. **the rest of the hand must keep ≥ 2 mm from the egg** and **≥ 1 cm from the table**;
  3. then: more room to the egg and table, the finger pointing as much down as possible, close to the start pose.
* The **egg model** for this check: lying on the table, round 57 mm across in any direction (its heading is not
  known) and 44 mm tall. The table: everything over the table top must stay 1 cm above it.

### 7.3 The path - one smooth, human-like reach
1. **Fixed rise**: from arms-down the hand always rises the same way to a fixed **READY** pose (fingertip 2 cm
   before the table edge, 6–10 cm above the table; the whole hand ≥ 3 cm above it). This part never depends on the
   egg and never goes over the table, so the arm cannot hit the table edge while rising.
2. **Curve to the egg**: 15 cm before READY the path curves (corner radius 6 cm) towards a point **6 cm back from
   the egg along the finger**, then comes in **along the finger** (like poking) - so the rest of the hand stays
   behind and above the fingertip.
3. **Speed profile** (bell-shaped, like a human reach): smooth speed-up (1 m/s²), **0.35 m/s** cruise, slowing down
   only **in the last 7 cm**, **0.03 m/s** in the last 2 cm, a soft stop on the egg; no joint faster than
   **180°/s**.
4. **Touch**: 0.5 s on the egg.
5. **Back exactly the same way** (slow off the egg, then fast, the fixed rise in reverse) to arms-down.
6. **Checks before moving**: fingertip within 1 cm of its path, the whole hand/arm ≥ 1 cm above the table and the
   rest of the hand ≥ 1 mm from the egg all the way. If anything fails: the other arm is tried; if both fail, the
   arm does not move and the reason is printed.

Typical numbers: touch after **3.8–4.4 s**, whole touch **9–10 s**, planning **0.3–1.2 s**.

### 7.4 Driving the simulated arm
Every frame the planned joint angles (interpolated in time) are written as **drive targets** of the 7 joints
(`UsdPhysics.DriveAPI`, degrees); PhysX moves the joints there with stiffness 2000 / damping 100. Which arm: the
one whose shoulder is closer to the egg; the other one if the first cannot do it cleanly.

---

## 8. The behaviour while running

| Situation | What the arm does |
|---|---|
| An egg is chosen and still for 0.8 s | locks its position, plans, reaches, touches (0.5 s), goes back home |
| 5 s after a touch | looks again and touches the egg where it is **now** |
| The egg was **moved** during those 5 s | goes to the new place **at once** |
| The egg **disappears** while the arm goes to it (0.3 s, from the camera's own detections) | **stops and holds** that pose; the next egg is reached **from there** (if the other arm must take it, the held arm first goes home through READY) |
| The egg disappears while the arm is already coming back | finishes going home |
| Egg out of reach / no clean path | skipped (message), waits for another egg or for this one to move |
| Several eggs | remembered egg → sure egg → clear leader (section 6) |
| Script run again (Script Editor) | stops |
| Scene closed | the arm script stops |

---

## 9. Starting everything

### 9.1 `scripts/start_all.sh` (Task2)
| Command | Starts |
|---|---|
| `scripts/start_all.sh` (= `twin`) | real camera + detection + Isaac Sim with the twin egg **+ the arm** (`--touch touch_egg.py`) |
| `scripts/start_all.sh detect` | real camera + detection only (what `Meshari2arm.usd` starts on Play) |
| `scripts/start_all.sh sim` | Isaac Sim with its own simulated camera + test egg (+ the arm) |
| `scripts/start_all.sh real` | real camera + detection + RViz, no Isaac Sim |
| `TOUCH=0 scripts/start_all.sh` | any mode without the arm |

The terminal shows a **compact live view** (`scripts/show_status.py`): one line with the eggs in view (id, average
score - green ≥ 0.80, yellow ≥ 0.75 -, distance, position), rewritten in place, plus the arm's messages with the
time. The full logs stay in `/tmp/meshari_egg/` (`egg_xyz.log`, `isaac.log`, `yolo.log`, `camera.log`).
**Stop the old run (Ctrl+C) before starting a new one** - two runs at the same time give every egg twice.

### 9.2 `Meshari2arm.usd` + Play
The scene file contains the robot, the D455, the test table and egg, the stronger arm drives and a **behaviour
script** (`meshari2arm_brain.py`, attached to `/World` via Isaac's `omni.kit.scripting`). On **Play** it:
1. starts the camera + detection (`start_all.sh detect` in a new terminal) unless already running;
2. starts the egg twin (without camera data the test egg stays on the table);
3. starts the arm (`touch_egg.py`).
Isaac asks once whether to allow the file's script - answer Yes. Rebuild the file after changing the camera scene:
`~/isaacsim/python.sh ~/Desktop/Mesharimovmentarm/build_meshari2arm.py`.

### 9.3 By hand
Isaac Sim → Window → Script Editor → paste `touch_egg.py` → Run (Run again = stop).
Offline check (no Isaac): `python3 touch_egg.py "meshari 1 (1).usd" x y z` prints the plan for an egg at x, y, z.

---

## 10. Files

**`~/Desktop/Mesharimovmentarm/`**
| File | What it is |
|---|---|
| `touch_egg.py` | **the arm**: egg choice, kinematics, IK, collision checks, path, timing, the running loop (~1000 lines) |
| `meshari2arm_brain.py` | behaviour script of `Meshari2arm.usd`: on Play starts detection, twin and arm |
| `build_meshari2arm.py` | builds `Meshari2arm.usd` |
| `Meshari2arm.usd` | robot + D455 + table + egg + arm drives + brain - open and press Play |
| `meshari 1 (1).usd` | the original robot (unchanged) |
| `operation_zone.png` | map of where each arm can touch an egg |
| `move_arms_only.py`, `move_arms_isaac_script_editor.py` | the first experiments: wave the arms (ROS 2 / Script Editor) |
| `DOCUMENTATION.md` | this file |

**`~/Desktop/camera/Camera1/Task2/`** (changed today; the same changes are in `Camera_robot/`, the git copy - not committed)
| File | Change |
|---|---|
| `ros2/egg_xyz.py` | score ≥ 0.70, "same object as a ball" check, publishes `/egg/scores` |
| `ros2/egg_yolo.launch.py` | `agnostic_nms` on (one box per object) |
| `isaac/meshari_d455.py` | `--touch <script>`: starts the arm inside Isaac Sim |
| `scripts/start_all.sh` | starts the arm, `detect` mode, live view |
| `scripts/show_status.py` | the compact live view (new) |
| `README.md` | the above documented |

---

## 11. Settings reference

All in the SETTINGS block at the top of `touch_egg.py` (units: metres, seconds, degrees).

| Group | Setting | Value | Meaning |
|---|---|---|---|
| Egg source | `EGG_SOURCE` | `"scene"` | the sim egg(s) (twin of the real camera, or the test egg); `"topic"`: a sim PointStamped |
| Waiting | `STEADY_S` / `STEADY_TOLERANCE` | 0.8 / 0.005 | egg must be still this long / within this |
| Loop | `CONTINUOUS`, `RETOUCH_DELAY_S` | True, 5.0 | keep going; look again after 5 s |
| Choice | `STABILITY_WINDOW_S`, `MIN_STABILITY` | 2.0, 0.5 | steadiness window and minimum |
| | `MIN_AVG_SCORE` | 0.80 | sure egg |
| | `MIN_AVG_SCORE_LEADER`, `LEAD_MARGIN` | 0.75, 0.03 | clear leader among several |
| | `MIN_AVG_SCORE_TOUCHED` | 0.70 | the remembered egg |
| | `HANDLED_RADIUS`, `HANDLED_FORGET_S` | 0.03, 2.0 | skipped eggs |
| Lost egg | `LOST_RADIUS`, `LOST_CONFIRM_S` | 0.05, 0.3 | when the arm stops and holds |
| Arm | `ARM` | `"auto"` | or `"Left"` / `"Right"` |
| Touch | `TOUCH_ABOVE_CENTER`, `HOLD_S` | 0.022, 0.5 | fingertip on the egg's top; time on it |
| Path | `APPROACH_HEIGHT`, `CORNER_RADIUS`, `LIFT_CUT` | 0.06, 0.06, 0.15 | approach along the finger, rounded corners |
| Speed | `FAST_SPEED`, `SLOW_SPEED` | 0.35, 0.03 | m/s |
| | `SLOW_NEAR`, `SLOW_FAR`, `ACCEL` | 0.02, 0.07, 1.0 | slow zone and acceleration |
| | `MAX_JOINT_SPEED_DEG` | 180 | joint speed cap |
| Accuracy | `PATH_TOLERANCE`, `MAX_TOUCH_ERROR`, `TOUCH_IK_TRIES` | 0.01, 0.015, 300 | |
| Table | `TABLE_TOP`, `TABLE_NEAR_EDGE_Y`, `TABLE_CLEARANCE` | 0.953, −0.243, 0.01 | change for another table / the real robot |
| Egg model | `EGG_RADIUS`, `EGG_HALF_HEIGHT` | 0.0285, 0.022 | |
| Clearances | `EGG_CLEARANCE`, `EGG_PATH_CLEARANCE`, `TIP_CONTACT_ZONE` | 0.002, 0.001, 0.02 | |
| READY | `READY_BEHIND_EDGE`, `READY_ABOVE_TABLE`, `READY_HAND_ABOVE_TABLE` | 0.02, 0.10, 0.03 | |
| Drives | `STIFFNESS`, `DAMPING` | 2000, 100 | |

Twin settings (`meshari2arm_brain.py`, same as Task2): `TWIN_REAL_TABLE_Z = 1.011` (desk rig; `None` on the
robot), `REAL_TO_SIM` shift (0.1306, −0.043), hide after 1 s, up to 6 eggs.
Detection (`egg_xyz.py`): `MIN_SCORE = 0.70`, `SAME_OBJECT_M = 0.03`.

---

## 12. Tests and results

| Test | How | Result |
|---|---|---|
| Kinematic model | rest pose from the model vs the USD | 0.00 mm |
| Touch accuracy | planner, many egg spots | fingertip on the target 0.0 mm; path within 1 cm |
| Table safety (fixed rise) | 82 egg spots | lowest hand/arm point ≥ 10–42 mm above the table (before the fix: up to 55 mm **into** it) |
| Whole-hand check | the egg from the screenshot where fingers went into it | before: 20 mm into the egg; now refused / clean poses only |
| Coverage | 77 grid spots on the table | 63 reachable with a clean path |
| Motion | 6 spots | one continuous motion, touch after 3.8–4.4 s, total 9–10 s, last 2 cm at 0.03–0.04 m/s |
| Planning speed | batched IK | first plan 8 s → 0.6 s; per egg 2 s → 0.3–1.2 s |
| Egg choice | fake camera scores | real egg vs ball at equal score: stays on the real (remembered) egg; 0.78 vs 0.74: picks the real egg; lone 0.77: no touch |
| Lost / moved egg | fake Isaac runs | holds 0.3 s after loss; goes to a moved egg at once; other arm takes over, held arm goes home first |
| Ghost filter | today's detection log | min score 0.70 removes all but 2 of ~470 ghost lines, 0 real-egg lines |
| Real Isaac Sim | headless, test egg | auto-start via `--touch`: 5 touches; `Meshari2arm.usd` + Play: 3 touches; Stop / close clean |
| Real camera | `start_all.sh` runs | arm touched the real egg on the table, on a can, followed it when moved, chose it over a look-alike |

---

## 13. Known limits and next steps (state 3 December 2026)

* **The real arm is not driven yet** - the simulation picks the egg; the real motors are only read
  (`Read_acuator/`). For the real robot: a motor controller with limits inside the motors, a hardware emergency stop,
  the real table height (`TABLE_TOP`, `TWIN_REAL_TABLE_Z = None`) and the camera tilt measured on the robot.
* **Grip:** about 1 pick in 5 still slips (section 23); the finger force is an assumption (`FINGER_TRANSMISSION`).
* **Real motors vs the simulation:** the real arm has RS03 (Blade, Shoulder), RS02 (Biceps), RS00 (Elbow, Forearm)
  and SCS0009 servos on the wrists; the simulation still uses RS02 on Elbow / Forearm and RS00 on the wrists
  (`JOINT_MOTOR`). The **SCS0009 is too weak for the wrist** (section 24).
* **Reach:** the far row of the table (y = -0.48) and the middle zone near (0.04, -0.36) cannot be pinched by either
  arm; re-planning from the middle of a motion still fails in some poses (the arm then goes on or waits).
* **Camera:** tested on the desk rig; its tilt looks slightly off (egg centre ~3 cm low at 56 cm) - measure with
  fitting the table plane in the depth image and with a ruler (the measuring scripts are in git history), then `RIG=robot`.
* **Axis convention:** base_link forward = -Y (ROS REP-103 says +X) - consistent here, different from the standard.
* **Two pipelines at once** give every egg twice - always stop the old run (camera window too) first.

---

## 14. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Arm does not start, live view shows eggs | no egg qualifies: lone egg below 0.80, or two objects within 0.03 of each other - put the egg where the camera sees it clearly (on the table ~0.90) |
| `NOT touching the egg ... no touch pose` | egg too close to the robot / table edge, or out of reach - move it to 30–50 cm, nearer the middle |
| Extra egg blinking in Isaac Sim | a weak detection of a look-alike (score 0.70–0.79); the arm ignores it |
| Every egg appears twice with two ids | two runs of `start_all.sh` at the same time - stop one |
| The robot goes to a ball | it scored like an egg and was the only candidate - retrain, or use the scores (`/egg/scores` must be running) |
| Isaac freezes when running a script | a script that blocks (e.g. `rclpy.spin`) in the Script Editor - use `touch_egg.py`, which runs one step per frame |
| The arm lags or swings past its path | lower `MAX_JOINT_SPEED_DEG` or raise `STIFFNESS` |
| `the egg disappeared - ... holds here` | the camera lost the egg for 0.3 s (hand in front, egg removed); it continues with the next egg it sees |

---

## 15. How the work went (timeline)

1. **Moving only the arms** - found the robot's 26 joints; first scripts drove only the 7 arm joints per side (ROS 2
   `/joint_command`, then a Script Editor version that does not block Isaac Sim).
2. **Touching the egg** - kinematics from the USD, fingertip from the finger mesh, IK; first touch of the test egg.
3. **Operation zone** - mapped where each arm can reach.
4. **Not touching the table** - a fixed rise to a READY pose before the table edge (the old path went up to 55 mm
   into the table for far eggs).
5. **Real camera** - the arm follows the egg the real D455 sees (via the Isaac twin), waits until it is still.
6. **Detection fixes** - minimum score 0.70, one box per object, ball-overlap check, scores published.
7. **Whole-hand collision check** - the other fingers had gone 20 mm into an egg; now the whole hand is checked,
   the finger pokes in along its own direction, the other arm is tried.
8. **Continuous behaviour** - look again after 5 s, hold when the egg disappears, react to moved eggs.
9. **Choosing the right egg** - steadiness, average score, clear leader, remembered egg.
10. **Speed and human-like motion** - batched IK (planning 6× faster), one continuous reach with rounded corners and
    a bell-shaped speed profile, slow only in the last few cm.
11. **One click** - `start_all.sh` starts the arm too; compact live view; `Meshari2arm.usd` runs everything on Play.

## 16. Linker Hand O6 hands (`Meshari2arm_O6.usd`)

`Meshari2arm_O6.usd` = `Meshari2arm.usd` with both meshari hands replaced by **Linker Hand O6** hands
(`LinkerO6/`, from `Linker Hand O6 files.zip`). `Meshari2arm.usd` is not changed.

* Rebuild: `~/isaacsim/python.sh ~/Desktop/Mesharimovmentarm/build_meshari2arm_o6.py`
  (the left hand USD comes from its URDF: `~/isaacsim/python.sh convert_o6_urdf.py left` - only needed once).
* The old palm + fingers are switched off (deactivated); each O6 hand sits under `/World/Sim/<Side>_O6`, its base on
  the wrist pivot where the old palm was, fingers down, index towards the body, palm facing back. The arm's
  `<Side>_Wrist` joint now ends on the O6 base -> **one articulation, 36 DOF** (14 arm + 2 x 11 hand).
* Each hand: **6 motors** (`*_index/middle/ring/pinky_mcp_pitch`, `*_thumb_cmc_yaw`, `*_thumb_cmc_pitch`, prefix `rh_` /
  `lh_`) and **5 coupled joints** (`*_dip` = 0.89 x knuckle, `*_thumb_ip` = 1.86 x thumb pitch).
* Fixes made by the build script: the coupling of the O6 files was a soft spring (fingertips flopped under gravity)
  -> made rigid; the left hand's drives were "acceleration" type -> "force" like the right; the hand parts, wrist
  and forearm do not collide with each other (self-collision is on in the robot). Motors: stiffness 20, damping 1,
  max 2 N m (settings at the top of the script).
* `touch_egg.py` finds the fingertip of either hand (meshari `<Side>_Index` or O6 `*_index_mcp_pitch`).
* Checked headless in Isaac Sim 5.1: elbows/wrists and all 12 finger motors reach their targets, coupled joints follow
  exactly; offline `touch_egg.py` plan for the test egg: kinematics check 0.00 mm, clean path.
* **Control window** `o6_hand_control.py` (attached to `/World` next to the brain, opens with the file; or paste
  into the Script Editor): per hand one slider per motor (0 % = open, 100 % = closed = joint limit), poses Open,
  Fist, Point, Pinch, Thumbs up per hand or both; motors move at 57 deg/s (O6 URDF 1 rad/s). From code:
  `import builtins; c = builtins._meshari_o6; c.pose("Right", "Fist"); c.motor("Left", "Index", 50)`.
  Checked headless: Fist / Pinch / Open / 50 % land on the expected angles. (`hand_control.py` stays for
  `MeshariHand.usd`.)
* The ROS 2 joint-state graph now carries the 36 joints with the O6 names.

## 17. Rise above the table with the least movement (`READY_MIN_MOTION`)

`touch_egg.py` now lifts the hand from arms-down to READY (whole hand above the table at its near edge) with as
little movement as possible, **inside the joint limits** from the USD (all 7 arm joints are still used).

* **How:** once per arm, scipy SLSQP chooses a middle pose and READY so that the total joint turning
  (+ `READY_PATH_WEIGHT` x the fingertip path) is smallest. Every joint goes home -> middle -> READY, each part in a
  straight line in joint space (no going back and forth), the corner rounded so the arm does not stop. Conditions:
  every hand / arm point stays `READY_KEEPOUT` (2 cm) above the table top or behind its near edge on the way up;
  at READY the whole hand is 3 cm above the table, within its width, the fingertip at the near edge and at most
  `READY_SIDE_RANGE` (15 cm) sideways from where it hangs (in front of its own shoulder). The result is saved in
  `ready_cache.json` (~1 min per arm the first time; recomputed automatically when the robot or these settings
  change; delete the file to force it). No scipy / no solution / table check fails -> the old rise.
* **Result (Meshari2arm_O6.usd):**

| | old rise | new rise |
|---|---|---|
| Right arm | 612 deg joint turning, fingertip 63 cm, 20.4 s | **176 deg**, 58 cm, **2.1 s** |
| Left arm | 512 deg, 58 cm, 2.9 s | **216 deg**, 83 cm, 2.8 s |
| whole reach to the egg (20 egg spots) | 725 deg on average, 20/20 eggs | **476 deg**, 20/20 eggs |

* Isaac Sim (headless, physics): right arm egg at x 0.05 and left arm egg at x 0.30 - 3 touches each, back home
  every time. Whole touch: right 8.5 s (old 9.5), left 10.5 s (old 8.8).
* **Lag fixed** (the arm now follows the planned path, so the planner's table / egg checks hold for the real
  motion): measured in Isaac Sim, the largest gap between a joint's target and where it really is
  went from up to 17.7 deg to **at most 4.3 deg** (most joints under 2.5 deg). Two causes, two fixes:
  1. `FEEDFORWARD_VELOCITY = True`: every frame the drive gets the planned joint **speed** as well (target velocity),
     not only the angle. Before, the damping held every moving joint back by speed x DAMPING / STIFFNESS
     (= speed x 0.05 s, ~9 deg at 180 deg/s).
  2. `JOINT_SPEED_DEG = {"Blade": 90, "Shoulder": 90}`: the two heavy shoulder joints carry the whole arm; faster,
     their drive reaches its 100 N m maximum and falls behind. All other joints keep `MAX_JOINT_SPEED_DEG` (180).
  Cost: some touches are a little slower (left egg at x 0.30: 11.2 s, was 10.5; average reach 5.0 s, was 4.8).
* Back to the old rise: `READY_MIN_MOTION = False`.

## 18. Safe elbow, hand fist / index, retry on every change (`touch_egg.py`)

**1. Parts must not go into each other (`SAFE_RANGE_DEG = {"Elbow": 90.0}`).** Measured on the robot's own meshes
(convex hulls, compared with the overlap the parts already have at rest): bending the elbow past ~90 deg pushes the
forearm housing (`Elbow_1`) into the upper arm (`Biceps_1`):

| elbow bend | right: share of the forearm housing's surface inside the upper arm | left |
|---|---|---|
| up to 90 deg | none beyond rest | none |
| 95 deg | 0.5 % | none |
| 100 deg | 1.9 % | 1.4 % |
| 120 deg (right limit in the USD) | 12.3 % | - |

On the real prototype that breaks the shell, so the planner never bends the elbow more than 90 deg (stricter than the
USD limits 0...120 right / -100...0 left). The other joints (Biceps +-45 deg, ...) showed no such contact. The
least-movement rise (section 17) is recomputed with this range: right 209 deg of joint turning (READY elbow 90),
left 311 deg.

**2. The hand (`CONTROL_HAND = True`, `HAND_SHAPES`, `FINGER_SPEED_DEG`).** `touch_egg.py` now moves the O6 fingers of
the arm it uses: **fist** while the arm moves, a short stop just above the egg while the **index opens** (point:
index straight, the other fingers and the thumb closed), the touch, back out, the index closes, back home as a fist,
and the hand **opens** at home. The motors move at 57 deg/s (O6 URDF), so each stop is ~1.6 s.
The planner builds the hand itself in all three shapes from the finger joints and their couplings (dip = 0.89 x
knuckle, thumb ip = 1.86 x pitch; checked: "open" matches the file to < 0.001 mm), so it no longer depends on what the
fingers do in the scene (before, pressing Fist in the hand window made it refuse every egg). Every check uses the
shape the hand really has at that moment (both shapes while the fingers move). Closed fingers do not hang below the
palm, so the hand can come closer to the table at the egg.

**3. Retry on every change (`HANDLED_RADIUS = 0.005`).** An egg the arm could not touch is tried again as soon as it
moves more than 5 mm (= `STEADY_TOLERANCE`, the detection noise) - before 3 cm.

**Checks:** 20 egg spots on the table (x -0.05...0.31, y -0.30...-0.48): **20/20 touched**, largest elbow bend 90 deg,
hand / arm at least 1.9 cm from the table, a whole touch (there and back, with the two finger stops) 15.6 s on average.
**Isaac Sim (headless, physics):** right arm (egg x 0.05) and left arm (egg x 0.30) touched the egg 2-3 times each and
came back every time. The fingers did exactly: open -> fist (rising) -> point (above the egg) -> fist -> open (home).
Largest arm lag 3.7 deg, largest elbow bend 90 deg. A whole touch: right 17.6 s, left 14.6 s.
Remaining small overlaps at the READY poses (under 1 % of a part's surface, convex-hull estimate, which over-estimates
hollow parts): right Blade/Shoulder 0.8 %, left Wrist_lr/Forearm/hand 0.5-0.6 % - worth a look on the real robot.

## 19. Human-like motion and the real motors (RobStride + SCS0009)

**What changed in `touch_egg.py`:**
* **No stops for the fingers.** The hand closes to a fist from the start of the rise, the index straightens WHILE the arm
  travels (straight `FINGER_LEAD_S` = 0.15 s before the hand is above the egg), closes as soon as the fingertip has left
  the egg, and the hand opens while the arm comes down - open when it arrives. Every safety check uses the hand
  shape(s) of that moment (both shapes while the fingers move).
* **Real finger speed.** The fingers are Feetech SCS0009 servos: datasheet 0.1 s / 60 deg (600 deg/s) without load at
  6 V, stall 2.3 kg cm (0.226 N m), rated 0.75 kg cm. `FINGER_SPEED_DEG = 300` (half the no-load speed, for the load):
  a finger opens / closes fully in ~0.3 s (was 1.6 s). In the scene (build script): finger max torque 0.226 N m,
  max speed 600 deg/s; the hand window (`o6_hand_control.py`) uses 300 deg/s too.
* **One minimum-jerk movement** (`human_timing`, Flash & Hogan 1985 - the standard model of human reaching): the
  whole reach, and the whole way back, follow one smooth bell of speed with zero speed and acceleration at both
  ends. Peak fingertip speed `FAST_SPEED` = 0.6 m/s (a human reach peaks at ~0.6-1 m/s); the curve is slowed where
  needed so no joint passes its limit; only the last 1-4 cm before the egg are softer (`SLOW_*`).
* **Joints move together** (`JOINT_SPACE_TRANSPORT`): over the table the arm follows one smooth curve in joint space
  (cubic Bezier from the end of the fixed rise, past READY, to the pose above the egg, arriving in the direction of
  the poke) instead of following a straight fingertip line point by point - all joints rise and fall together
  like a human arm, no sudden forearm / wrist twist near the egg (before: up to 160 deg/s for ~0.3 s). Only the last
  few cm (in along the finger) are a straight line. `POSTURE_WEIGHT` makes the pose at the egg stay close to READY.
* **Real arm motors** (`ROBSTRIDE`, `JOINT_MOTOR`): each arm joint's sim drive gets its motor's peak torque (max
  force), no-load speed (max joint speed) and largest MIT gains kp / kd (stiffness / damping); the planned joint speed
  is sent as target velocity (as the motor's MIT mode takes it). RS00 14 / 5 N m peak / rated, 315 rpm, kp <= 500,
  kd <= 5; RS02 17 / 6 N m, 410 rpm, kp <= 500, kd <= 5; RS03 60 / 20 N m, 195 rpm, kp <= 5000, kd <= 100.
  Joint -> motor (`JOINT_MOTOR`, as on the real arm): **RS03** Blade + Shoulder (the two at the body), **RS02** Biceps +
  Elbow + Forearm, **RS00** Wrist_lr + Wrist (the last two).

**Broken mass data fixed (build script).** Four left arm parts and `Rightt_Elbow_1` have mass 0 in the robot file
(PhysX computes it from the shape) but a centre of mass ~1.26 m away from the part, which made PhysX give them huge
inertias (Left_Shoulder_1: 2.5 kg m2 for 1.6 kg; realistic ~0.006). With the real motor limits the left shoulder hit
60 N m and the elbow 17 N m (their peaks) and lagged up to 15 deg. Now the centre of mass / inertia of those parts are
computed by PhysX from the shape too (Left_Shoulder_1: 0.006 kg m2). The masses themselves are still the file's /
PhysX's (right arm ~18 kg, left ~9 kg) - **the real masses should be put in when known**.

**Results:**

| | before (section 18) | now |
|---|---|---|
| eggs touched (20 spots) | 20/20 | 20/20 |
| whole touch (there + back) | 15.6 s, two finger stops | **9.2 s**, no stops |
| reach to the egg | - | 3.9 s |
| largest joint lag in Isaac (RobStride model) | - | **3.0 deg** (all four test eggs, both arms) |
| motor torque at its limit | - | never |
| largest elbow bend | 90 deg | 90 deg |
| closest to the table | 1.9 cm | 1.4 cm |

**Sideways swing (`READY_SIDE_WEIGHT`).** The least-movement rise counted only joint turning and hand path, so the
right arm rose out to the side like a wing (51 cm sideways, Shoulder -43 deg) - few degrees, but not human. Now every
metre the hand / wrist / elbow goes out to the side costs like 10 rad of joint turning, and each arm's search also
starts from the other arm's solution mirrored (the arms are mirror images; one search had got stuck at a 24 cm
swing). Result - both arms rise IN FRONT of the body, mirror images of each other:

| | sideways swing | joint turning | rise |
|---|---|---|---|
| right, before | 51 cm | 209 deg | 4.0 s |
| right, now | **6 cm** | 311 deg | 2.6 s |
| left, now | **6 cm** | 308 deg | 2.6 s |

Final check: 20/20 eggs, whole touch 9.2 s on average (reach 3.9 s), closest to the table 1.9 cm, elbow <= 90 deg;
Isaac (RobStride model, 3 eggs, both arms): largest joint lag 3.1 deg, every touch done.

**Why no "training" (reinforcement learning):** RL learns from a reward; it would need human motion data or a
human-likeness score to learn "human" - and it gives no guarantee about the elbow range, the table or the egg. The
established models of human arm motion (minimum jerk, joint synergy, reach-to-grasp hand shaping during the
transport) give human-like motion directly, every limit stays checkable, and the result is the same every time.
The GPU is used for the physics simulation (Isaac Sim). RL (Isaac Lab 2.3.2) becomes useful later e.g. for grasping
with contact forces.

## 20. Following an egg that moves during the reach

The egg rolls easily on the table. Before, two things went wrong while the hand was close to it:
* a move **under 5 cm** (`LOST_RADIUS`) was not noticed - the finger went to the egg's OLD spot;
* a bigger move - or the hand itself hiding the egg from the camera near the touch - counted as "egg disappeared":
  the arm stopped, and the new plan started with a **fist**, so the index closed right next to the egg.

Now (`touch_egg.py`):
* **Re-target on the move** (`RETARGET_RADIUS` 8 mm, `RETARGET_CONFIRM_S` 0.15 s): while the arm goes to the egg, an
  egg seen 8 mm or more from where the arm is going (averaged over the 0.15 s, so camera noise does not count) makes
  the arm re-plan from where it is to the new spot and go on at once - no stop, no "disappeared". The quick re-plan
  (`plan(..., quick=True)`, `TOUCH_IK_TRIES_QUICK` 60) took 0.26-0.39 s.
* **The index stays out** once it is out: a plan that starts with the index already straight keeps it straight until
  the touch (the fist comes only after the touch, on the way back).
* **Hidden near the egg is expected**: from the moment the hand is above the egg (`t_near`) a missing detection no
  longer stops the arm; only an egg clearly seen at another spot re-targets it.

Test (Isaac, right arm, egg at x 0.05): egg moved 2.7 cm during the transport and 1.5 cm when the hand was already above
it, and hidden from 5.9 to 6.6 s -> the arm re-targeted twice on the move, the index stayed straight from 4.9 s to the
touch, it touched the egg at its final spot (index tip as close as with an egg that does not move) and came back.

## 21. Picking up the egg with thumb + index (virtual egg, `ARM_TASK = "pick"`)

The camera still finds the real egg; in Isaac a **virtual physical egg** (`/World/GraspEgg`, 62 g, convex collider,
egg-shell friction) is placed where the camera sees it, lying on the table. The robot then picks it up between the
thumb and index pads, lifts it, holds it, puts it back and returns (`pick_planner.py`, called from `touch_egg.py`).

* **Grip**: end-to-end pinch along the egg's long axis (57 mm between the pads). Across the width (44 mm) the centre of
  mass was off the pinch axis and the egg rolled out (left arm). `pinch_open` 133 mm wide on the way in, `pinch` at
  contact, `squeeze` (index 42 %, thumb pitch 57 %) so the servos keep pressing.
* **Finger force**: SCS0009 stall 0.226 N m is too weak at the finger joint alone; `FINGER_TRANSMISSION = 2.5` is an
  **assumption** (linkage / tendon reduction). Put the real value of your hand in `touch_settings.py`.
* **Gravity feed-forward** (`GRAVITY_FEEDFORWARD`): the arm drives get an offset -tau_g/kp (like MIT-mode t_ff on the
  RobStride), including the held egg, so the arm does not sag and the egg does not shake while held.
* **No jump of the egg**: after the first cycle the egg lying within `PICK_REUSE_RADIUS` (3 cm) of the camera spot is
  picked where and as it lies (its real pose from PhysX); it is only re-placed when it cannot be picked from there.
* Settings: `PICK_ABOVE`, `PICK_LIFT`, `PICK_HOLD_S`, `PICK_SETTLE_S`, `PICK_FINGER_TABLE_CLEARANCE`, `PICK_IK_TRIES`,
  `PICK_CENTRE_DZ`, `EGG_REST_CENTRE_Z`, `EGG_MASS`, `EGG_FRICTION`, `FINGER_PAD_FRICTION`, `GRIP_PATCH_RADIUS`.
  `ARM_TASK = "touch"` gives back the old index touch.

Test (Isaac, 2 cycles per spot): right (0.05,-0.30), (-0.05,-0.42); left (0.21,-0.36), (0.31,-0.36) -> every cycle
lifted the egg 72-77 mm and held it. Offline grid: 16 of 20 table spots pickable; the far row (y = -0.48) is out of
reach or the fingers come within 7-9 mm of the table.
The egg and the thumb / index pads need `PhysxCollisionAPI` applied, else PhysX ignores `GRIP_PATCH_RADIUS` (fixed).
After that fix (3-4 cycles each at left (0.13,-0.36) and right (0.05,-0.30)): 8 of 8 pick-ups held, 74-85 mm up.
**Why the egg "jumped" (and how it is fixed):** the hand can pinch an egg end-to-end only in a narrow range of
directions at each spot (right arm at (0.05,-0.30): 120-140 deg; left at (0.13,-0.36): 40-65 deg - the O6 wrist cannot
turn further). Every put-down the egg drifted ~1 cm and turned 3-13 deg, so after 2-3 cycles it lay outside that range
and was re-placed under the camera spot (the jump). Now (`pick_planner.py`):
* `plan_pick_centred`: the first pick of a new egg probes the directions around the planned one
  (`PICK_YAW_PROBE_DEG` 8 deg, `PICK_YAW_PROBE_N` 4 steps each way, `PICK_YAW_PROBE_TRIES`) and uses the middle of the
  pickable range, so a turned egg stays pickable;
* the egg is **carried back to the spot and direction of its first pick** before it is put down (`_PLACE`), and the
  put-down corrects for how the egg sits in the hand, measured on every lift (`_IN_HAND`, `_IN_HAND_YAW`: ~12 mm off
  the pinch centre, turned 6-19 deg) - so the drift does not add up;
* `pinch_candidates` / `PICK_GRASP_CANDIDATES`: several grasp poses are tried until one has straight moves down / up.
Test (Isaac, 150 s each): left (0.13,-0.36) 8 of 8 held, egg back within 5 mm and 48-55 deg every cycle, no jump;
right (0.05,-0.30) 7 of 8 held, egg back within 13 mm and 123-134 deg, no jump after the first cycle.
**First grasp slipped (right arm) - fixed:** the finger torque limit (`FINGER_MAX_TORQUE`, 0.565 N m) and the RobStride
arm gains were set only when the first job started, as a live change during the simulation; PhysX did not use them
yet for the first grasp, so the fingers squeezed with the file's 0.226 N m and the right hand's first pick slipped
every time (3 of 3 runs). Now `setup_drives` (both arms) and `setup_finger_pads` run once when the script starts.
Test (3 fresh-egg runs, right arm): first grasp held every time (73, 73, 72 mm), all later cycles held (72-77 mm);
once a put-back egg was re-placed. Left spots were not re-run after this change (they held 6 of 6 before it). Tried and NOT used: a lower grip torque while holding (35 %: 15 of 18 cycles slipped - the grip is
force-limited) and a deeper index squeeze (46 %: worse on the right arm).
The right arm's Blade / Shoulder / Biceps have no mass in the file; PhysX computes 3.7 / 6.8 / 3.6 kg from their
colliders (left: 1.4 / 1.6 / 0.9 kg) - set the real masses in the robot file when they are known.
Later changes (same day, evening):
* the in-hand offset / turn is averaged over the lifts (one lift is noisy: +4 to +28 deg), and the put-down backs off
  (full, half, no turn correction) when the corrected pose would bring the arm too close to the table; the put-down
  pose is checked against the table when it is chosen;
* `plan_pick` tries the next grasp pose when the table / egg clearance check fails (`skip`), not only for the lines;
* `FINGER_SYNC`: the finger servos are timed so that the thumb and index pads TOUCH the egg together (at "pinch"),
  then press - before, the index often reached the egg first and pushed it 1-2 cm away (right arm at (-0.10,-0.36)).
Test, 5 cycles per spot, fresh egg each run - held:
| finger timing            | left (0.31,-0.36) | left (0.13,-0.36) | right (-0.10,-0.36) | total |
| each finger at full speed| 4 of 5            | 5 of 5            | 1 of 5              | 10/15 |
| arrive together at goal  | 3 of 5            | 3 of 5            | 4 of 5              | 10/15 |
| touch together (used)    | 4 of 5            | 4 of 5            | 4 of 5              | 12/15 |
Earlier in the evening (before the finger timing): left (0.21,-0.42) 5/5, right (-0.05,-0.42) 5/5, right (0.05,-0.30)
6/6 (then 3 re-placed eggs; after the put-down back-off 6/6 with 1 re-placed).
Planning speed (the simulation stands still while the arm plans, so it showed as a delay after moving the egg):
the IK computes the pose and its 7 finite-difference neighbours in one batch, the finger poses per hand shape and the
hand points per shape are cached. A new egg now takes 0.5-1.6 s to plan (was 1.1-4.7 s), an egg that already lies
there 0.3-0.4 s (was 0.4-0.8 s) - same grasps as before.
Re-plan loop (fixed): with the egg at the edge of reach (x 0.449) the camera position jumped 3 cm while the hand
came over it (the hand hides the egg); the re-plan "from here" failed and was tried again every frame. Now a spot a
re-plan failed for is not tried again (the arm goes on with its plan), and in pick mode there is no re-plan once the
hand is above the egg (`t_near`).
Still: about 1 grasp in 5-6 slips (mostly a put-back egg lying at the edge of the pickable directions), and now and
then a put-back egg is re-placed. The grip force itself is an assumption (`FINGER_TRANSMISSION`).
Planning the first pick of a new egg takes ~4 s (the direction probes) instead of ~1 s.

### Scene already holding the egg: `Meshari2arm_O6_holding.usd`

Built by `tools/build_holding_scene.py [Right|Left]` (a 3 kB layer on top of `Meshari2arm_O6.usd`, which must stay
next to it). No scripts run; the right hand starts in the pinch with the egg between the pads, 17 cm above the table,
and the finger motors aim at `squeeze`. Press Play: the egg stays in the hand. Test: held 3 s, and after the hand
opens it falls (so it is really held by the fingers, not stuck).

## 22. Camera fixes (3 December 2026)

Tested first in a separate copy (`~/Documents/Meshari2_camera_fixes`) with the real D455 and the robot in Isaac Sim,
then made the main code. The old files are in `~/Desktop/camera_fixes_backup_2026-12-03/`.

| Fix | File (camera project) |
|---|---|
| **Egg centre:** yolo_ros gives the egg's visible front surface, ~2 cm short of its centre. The point is now moved 22 mm (the egg radius) further along the camera's line of sight (parameter `surface_offset_m`). | `ros2/egg_xyz.py` |
| **License:** the license-free D-FINE detector (Apache-2.0 / MIT, onnxruntime) is the default; `DETECTOR=yolo scripts/start_all.sh ...` gives the YOLO one (ultralytics, AGPL-3.0). | `scripts/start_all.sh` |
| **Scores:** the free detector now publishes `/egg/scores` (same order as `/egg/points`), which the robot uses to tell a real egg from a look-alike. | `free_detector/egg_detect_node.py` |
| **Desk or robot:** one switch `RIG=desk` (default) or `RIG=robot` (uses `shared/d455_model.py`; re-measure the tilt on the robot with `scripts/measure_mount.py` first). | `scripts/start_all.sh` |
| The scene's brain also recognises the free detector as "camera already running". | `meshari2arm_brain.py` |

Test (real D455, egg not moved): free detector X -0.144 Y -0.505 Z 1.002, YOLO with the fix X -0.144 Y -0.510 Z 1.001
- the two detectors agree within 5 mm (without the fix YOLO was ~2.2 cm closer to the camera). Free detector: score
0.96, 9.5 positions / s. In Isaac Sim with the robot: the right arm picked the real-camera egg at (0.071, -0.357), held
72 mm up; the left arm at (0.236, -0.437), held 73 mm up; a weaker look-alike (score 0.43-0.63) was ignored.

Found: at 41 cm from the camera the egg centre comes out at z 1.036 (an egg on the table: 1.011 + 0.022 = 1.033 - right),
at 56 cm at z 1.00 (~3 cm too low): the desk rig's camera tilt is probably slightly off. Measure with a ruler:
(the ruler test script `scripts/measure_accuracy.py` is in git history).
Not changed: the axis convention (base_link forward = -Y; ROS REP-103 says +X) - that needs the robot model and the
planners changed together. (The free detector now also runs on the GPU - section 23.)

## 23. Robot in the repository, one egg, following, gentle grip, GPU detection (3 December 2026)

**Where the project lives now:** the git repository `~/Desktop/camera/Camera1/Task2` (GitHub
`Elton-Sadiku/Camera_robot`, branches `task2` and `main`). The robot is its folder `Meshari2arm/`, the camera side is
the rest. Run: `cd Meshari2arm && ./run_robot.sh`. The other copies (`~/Desktop/Mesharimovmentarm`,
`~/Documents/Meshari2main`, `~/Documents/Meshari2_camera_fixes`) are archives.
* All paths point into the repository: `run_robot.sh` / the brain use the camera side one level up,
  `scripts/start_all.sh` starts `Meshari2arm/touch_egg.py`.
* `open_in_isaac.py` sets the scene's two scripts (`/World omni:scripting:scripts`) to its own folder before opening
  (saved once) - so the folder can be moved or copied to another PC.
* **Not in git** (too big / not ours): `Meshari2arm/Meshari2arm_O6.usd` (279 MB), `Meshari2arm/LinkerO6/`, the
  detector weights `free_detector/models/` (+ `detection/yolo/*.pt`). They come with a GitHub Release zip.

**One egg (camera side, `free_detector/egg_detect_node.py`):** with one egg on the table only the "egg" box with the
highest average score is sent (`ONE_EGG`, `SCORE_AVG` 0.4, `BEST_HOLD_S` 0.5 s, `SWITCH_MARGIN` 0.05); look-alikes the
model also calls egg are drawn grey as "not egg". Before, the arm switched between the egg and a look-alike 6 cm away.

**Following an egg moved during the reach** (`touch_egg.py`, `pick_planner.py`):
* an egg seen up to 20 cm away is followed (`LOST_RADIUS` 0.20); once the hand is above the egg (it hides it from the
  camera, readings jump ~3 cm) only a move > 5 cm counts (`RETARGET_HIDDEN_RADIUS`);
* a spot a re-plan already failed for is not tried again every frame (the arm goes on);
* re-plans on the move use the fast planner (`plan_pick_new`, no direction probes); a hand already open for the pinch
  stays open; from a low pose the arm first rejoins the safe rise, over the table it first lifts straight up.

**Put-down learns from the result** (`_learn_put_bias`, `PUT_BIAS_GAIN` 0.6, `PUT_BIAS_MAX_DEG` 30): each time the
put-back egg lies there again, its direction is compared with its first one and the next put-down aims against part of
the error. Before, the direction walked away (112 -> 118 -> 126 deg) until the hand could not pinch it; now it stays
within about +-12 deg.

**Gentle lift** (`PICK_LIFT_S` 1.2 s): the lift and the put-down with the egg in the hand take at least 1.2 s (the same
minimum-jerk move, ~16x less acceleration). Lifted in ~0.3 s, the hand rose 23 mm while the egg rose 9 mm and fell
out (the grasp before the lift was identical in held and slipped tries).
Test (headless Isaac, 3 spots, ~8 cycles each): **21 of 26 picks held** (before 10 of 17; the fresh egg at
(-0.067, -0.404) that slipped 4x in a row now holds the first time).

**Egg detection on the GPU** (camera side): the D-FINE weights (`model.safetensors`) run with PyTorch on the RTX 5070,
**~27 egg positions per second** (CPU: ~10), identical detections on the 215 validation images. Packages for it in
`~/egg_free_pkgs_gpu` (no change to the system Python); without them / a GPU the detector uses the CPU.

**Live with the real D455** (robot from the repository): 3 of 3 picks held (74, 74, 76 mm), including the put-back
egg picked as it lay and an egg moved to a new spot; the look-alike was ignored 61 times. With GPU detection: the
arm locked onto the egg at once; one grasp slipped, the next held 75 mm.

## 24. Real motors and power (one arm)

| Joint | Motor | Supply, rated | Supply, short peak |
|---|---|---|---|
| Blade, Shoulder | 2x RobStride RS03 (48 V, 20 / 60 N m) | 2x 10.4 A | 2x 37 A |
| Biceps | RobStride RS02 (48 V, 6 / 17 N m) | 6.1 A | 20 A |
| Elbow, Forearm | 2x RobStride RS00 (48 V, 5 / 14 N m) | 2x 4.1 A | 2x 13.4 A |
| Wrist_lr, Wrist | 2x Feetech SCS0009 (6 V, 0.07 / 0.23 N m) | 0.3 A | 2 A |
| Hand | 5x Feetech SCS0009 (6 V) | 0.75 A | 5 A |

Supply current = at most 0.87 x the datasheet's phase current (only at full torque and full speed together). Real use
(slow moves, at most a book of ~1 kg in the hand): ~100-300 W per arm, short bursts 500-700 W.
**Recommended:** 48 V >= 20 A (~1000 W) per arm (e.g. Mean Well RSP-1000-48; both arms RSP-2000-48 or two of them),
6 V >= 10 A per arm for the servos (separate supply or 48 -> 6 V converter), a braking resistor / large capacitor for
the motors' braking energy, a fuse per motor, an emergency stop that cuts the 48 V.

**Wrist:** the O6 hand weighs 0.37 kg; its centre is 175 mm from the Wrist_lr axis and 93 mm from the Wrist axis.
Holding the hand alone needs ~0.74 / 0.39 N m, with a 1 kg book ~2.35 / 1.25 N m - the SCS0009 gives 0.23 N m at
stall: it needs a gear / linkage of about 10:1 or a stronger servo (e.g. Feetech STS3215, ~2-3 N m). With a book the
Biceps (RS02) and Elbow (RS00) are near their rated torque when the arm is stretched out.
Values from reseller copies of the RobStride / Feetech datasheets - check the official manuals before buying.

## 25. Distance accuracy measured with a laser (4 December 2026)

Laser from the camera glass in front of the left lens (the depth origin) to the egg's shell, compared with the
detector's "cm from the camera" (the egg's centre = shell + 22 mm):

| Laser to shell | + 22 mm (centre) | Camera before | Camera with `DEPTH_CORRECTION_M` (+13 mm) | Left |
|---|---|---|---|---|
| 29.3 cm | 31.5 cm | 30.0 cm | 31.3 cm | -2 mm |
| 38.9 cm | 41.1 cm | 39.9 cm | 41.2 cm | +1 mm |
| 48.9 cm | 51.1 cm | 50.0 cm | 51.3 cm (checked live) | +2 mm |
| 49.0 cm | 51.2 cm | - | 51.0 cm (new point, after the correction) | -2 mm |

The camera placed the egg's centre a constant ~13 mm too close (differences between the points were right within
~2 %), so one correction along the line of sight fixes it: `DEPTH_CORRECTION_M = 0.013` in
`free_detector/egg_detect_node.py` (parameter `depth_correction_m`). Distance error now within +-2.5 mm. The depth
origin lies a few mm behind the glass (Intel D400 datasheet, "Depth Start Point"), so measured from that point the
correction could be a few mm larger. Still to do on the robot: check X, Y, Z separately from the robot's base.

