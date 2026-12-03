# Meshari2 - egg pick-up with a real D455 camera and the Meshari2arm in Isaac Sim

A real **Intel RealSense D455** finds an egg on the table (license-free **D-FINE** detector, ROS 2 Humble). In
**NVIDIA Isaac Sim 5.1** a digital-twin egg follows it, and **Meshari2arm** with two **Linker Hand O6** hands picks it
up between thumb and index, lifts it, holds it and puts it back. The project also contains the code for the real
motors: RobStride actuators over CAN through an STM32.

## Project structure

```
.
├── README.md                     this file
├── env.sh                        ROS 2 environment for the camera side (sourced by scripts/start_all.sh)
├── config/fastdds_shm.xml        Fast DDS profile (shared memory, needed for the camera's data rate)
├── shared/d455_model.py          where the D455 sits on the robot (position and tilt) - one place for all
├── ros2/d455.launch.py           D455 driver (colour + aligned depth) + the robot -> camera transform
├── free_detector/                the egg detector (D-FINE, Apache-2.0)
│   ├── egg_detect_node.py        ROS 2 node: image + depth -> one egg's centre in base_link (GPU, CPU fallback)
│   ├── train_dfine.py            train the model on egg / ball images
│   ├── export_onnx.py            trained model -> model.onnx (for the CPU path)
│   ├── eval_compare.py           measure the model on the validation images
│   └── README.md                 detector details, license table
├── scripts/
│   ├── start_all.sh              camera + detection + live status (the robot starts it on Play)
│   └── show_status.py            the live status line in the camera window
└── Meshari2arm/                  the robot (see Meshari2arm/README.md)
    ├── run_robot.sh              start: Isaac Sim + ROS 2, opens the robot scene
    ├── touch_egg.py, pick_planner.py, motion_planner.py, arm_model.py, egg_tracking.py, touch_settings.py
    ├── meshari2arm_brain.py      the scene's script: camera, egg twin, arm
    ├── o6_hand_control.py        control window for the O6 hands
    ├── Read_acuator/             C++ ROS 2 node reading the RobStride motors over CAN
    ├── STM32_CAN_Bridge/         NUCLEO-L432KC firmware: the PC's CAN interface
    └── DOCUMENTATION.md          full technical documentation and test results
```

**Not in git** (too big / trained weights - from the GitHub Release zip): `Meshari2arm/Meshari2arm_O6.usd`,
`Meshari2arm/LinkerO6/`, `free_detector/models/dfine_s_egg_ball/` (`model.onnx`, `labels.json`, `model.safetensors`,
`config.json`).

## Requirements

| | |
|---|---|
| Ubuntu 22.04, NVIDIA GPU | tested on an RTX 5070 laptop |
| NVIDIA Isaac Sim 5.1 | in `~/isaacsim` (another place: `ISAACSIM=/path ./run_robot.sh`) |
| ROS 2 Humble | `sudo apt install ros-humble-desktop ros-humble-realsense2-camera ros-humble-rqt-image-view` |
| onnxruntime (detector, CPU) | `/usr/bin/python3 -m pip install --target ~/egg_free_pkgs --no-deps onnxruntime==1.20.1` |
| detector on the GPU (optional) | CUDA PyTorch for ROS's Python 3.10, and `/usr/bin/python3 -m pip install --target ~/egg_free_pkgs_gpu --no-deps transformers==4.57.1 safetensors==0.6.2 huggingface_hub==0.35.3 tokenizers==0.22.1 pillow==11.3.0` |
| Intel RealSense D455 | on USB 3 |

## Run

```bash
cd Meshari2arm
./run_robot.sh
```
Allow the scene's scripts (**Yes**), press **Play**: the camera + egg detection open in their own window, the
sim egg follows the real one, and the arm picks it up once it has lain still for 0.8 s. Keep the egg within reach:
x -0.10 ... 0.33 m, y -0.30 ... -0.42 m.

| | |
|---|---|
| Without the real camera (scene egg only) | `MESHARI2ARM_DETECTION=0 ./run_robot.sh` |
| Camera + detection only (no Isaac Sim) | `scripts/start_all.sh detect` |
| Camera mounted in the robot | `RIG=robot scripts/start_all.sh detect` (after putting its measured tilt into `shared/d455_model.py`) |
| Stop | close the Isaac Sim window and the camera window (or Ctrl+C in them) |

## How it works

1. **Camera:** the D455 gives a colour image and a depth image aligned to it (~30 per second).
2. **Detection** (`free_detector/egg_detect_node.py`): D-FINE finds "egg" and "ball" boxes; weak or duplicate boxes
   are dropped, objects keep their ID between frames, and only **one egg** is sent - the highest average score
   (a look-alike is ignored). Runs on the GPU (~27 eggs / s), else on the CPU (~10 / s).
3. **3D:** the depth inside the box gives the egg's front surface; + 22 mm along the line of sight = its centre;
   then into robot coordinates (`base_link`: X left, Y forward = minus, Z up, origin on the floor under the robot).
   Accepted only 20 cm - 1 m from the camera and 2 - 10 cm in size. Published on `/egg/points` + `/egg/scores`.
4. **Twin + arm** (`Meshari2arm/`): the sim egg follows the real one; when it has lain still for 0.8 s the closer
   arm rises, pinches the egg along its long axis, lifts it gently, holds it, puts it back and returns.

Details: `free_detector/README.md` (detector), `Meshari2arm/README.md` and `Meshari2arm/DOCUMENTATION.md` (robot).

## Topics

| Topic | Type | Content |
|---|---|---|
| `/camera/camera/color/image_raw` | sensor_msgs/Image | D455 colour image |
| `/camera/camera/aligned_depth_to_color/image_raw` | sensor_msgs/Image | depth in mm, aligned to the colour image |
| `/egg/point` | geometry_msgs/PointStamped | the egg's centre in `base_link` |
| `/egg/points` | geometry_msgs/PoseArray | the egg (empty = none seen) |
| `/egg/scores` | std_msgs/Float32MultiArray | its detection score |
| `/free/dbg_image` | sensor_msgs/Image | the image with the boxes |

## Libraries and licenses

| Library | Used for | License |
|---|---|---|
| ROS 2 Humble, realsense2_camera, cv_bridge, tf2 | camera, messages, transforms | Apache-2.0 / BSD |
| D-FINE (model code + start weights) | the egg detector | Apache-2.0 |
| onnxruntime | detector on the CPU | MIT |
| PyTorch, transformers, safetensors, huggingface_hub, tokenizers, Pillow | detector on the GPU, training | BSD-3 / Apache-2.0 / HPND |
| OpenCV, numpy | images, 3D math | Apache-2.0 / BSD |
| NVIDIA Isaac Sim | simulation, digital twin | NVIDIA license |

No YOLO / ultralytics (AGPL) or yolo_ros (GPL) code is used. *Not legal advice - check before a product release.*

## Status and next steps

* The simulation picks the real-camera egg (about 4 of 5 picks hold); the real arm is not driven yet (its motors
  are only read).
* Next: measure the camera tilt on the robot (`RIG=robot`), a stronger wrist drive (the SCS0009 is too weak), the
  real motor controller with an emergency stop. Open points in `Meshari2arm/DOCUMENTATION.md`, section 13.
