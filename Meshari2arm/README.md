# Meshari2arm - the arms with the Linker Hand O6 (Isaac Sim) + the real-motor code

The robot side of the project: Meshari2arm with two Linker Hand O6 hands in NVIDIA Isaac Sim 5.1 picks up the egg
that the real D455 sees (camera side: the rest of this repository) between thumb and index, lifts it, holds it and
puts it back. Plus the code for the real motors (RobStride over CAN through an STM32).
Full description, changes and test results: `DOCUMENTATION.md`.

## Run

```bash
./run_robot.sh        # Isaac Sim + ROS 2 bridge, opens Meshari2arm_O6.usd; allow its scripts (Yes), press Play
```

On Play the scene starts the camera + egg detection (`../scripts/start_all.sh detect`: D455 + license-free D-FINE
detector, on the GPU when possible, one egg = the highest score), the egg twin and the arm.
Without the real camera: `MESHARI2ARM_DETECTION=0 ./run_robot.sh`. Keep the egg within reach: x -0.10 ... 0.33 m,
y -0.30 ... -0.42 m.

## What the PC needs

| | |
|---|---|
| Ubuntu 22.04, NVIDIA GPU | tested on an RTX 5070 laptop |
| NVIDIA Isaac Sim 5.1 | in `~/isaacsim` (another place: `ISAACSIM=/path ./run_robot.sh`) |
| ROS 2 Humble | `sudo apt install ros-humble-desktop ros-humble-realsense2-camera ros-humble-rqt-image-view` |
| onnxruntime (egg detector, CPU) | `/usr/bin/python3 -m pip install --target ~/egg_free_pkgs --no-deps onnxruntime==1.20.1` |
| GPU detection (optional, ~27 instead of ~10 eggs / s) | CUDA PyTorch in ROS's Python 3.10 + `/usr/bin/python3 -m pip install --no-deps --target ~/egg_free_pkgs_gpu transformers==4.57.1 safetensors==0.6.2 huggingface_hub==0.35.3 tokenizers==0.22.1 pillow==11.3.0` |
| Intel RealSense D455 | on USB 3 |

## Not in the repository

| File | Why | Where |
|---|---|---|
| `Meshari2arm_O6.usd` (robot scene, ~279 MB) | over GitHub's 100 MB limit | the GitHub Release zip -> next to `run_robot.sh` |
| `LinkerO6/` (Linker Hand O6 left / right models) | the hand manufacturer's models | the GitHub Release zip -> next to `run_robot.sh` |
| `../free_detector/models/dfine_s_egg_ball/` (`model.onnx`, `labels.json`; for the GPU also `model.safetensors`, `config.json`) | trained weights are kept out of git | the GitHub Release zip |

The scene runs its two scripts (`meshari2arm_brain.py`, `o6_hand_control.py`) from the folder its file sets
(`/World` attribute `omni:scripting:scripts`); `open_in_isaac.py` sets it to this folder before opening, so the
folder can be anywhere.

## Files

| File | What it does |
|---|---|
| `run_robot.sh`, `open_in_isaac.py` | start Isaac Sim with the ROS 2 environment and open the scene |
| `meshari2arm_brain.py` | the scene's script: starts the camera + detection, the egg twin and the arm |
| `touch_egg.py` | the arm program: waits for a still egg, plans, drives the arm and fingers, checks the egg was lifted, follows a moved egg |
| `pick_planner.py` | the thumb + index pick-up: grasp pose along the egg's long axis, straight moves down / up, lift, hold, put-down |
| `motion_planner.py` | human-like rise, minimum-jerk timing, table / egg / self-collision checks (elbow never past 90 deg) |
| `arm_model.py` | arm + O6 hand kinematics read from the scene, gravity torques |
| `egg_tracking.py` | which egg is the real one and whether it lies still |
| `touch_settings.py` | all settings (task, speeds, clearances, hand shapes, RobStride RS00 / RS02 / RS03 and SCS0009 values) |
| `o6_hand_control.py` | window with sliders / poses for the two O6 hands |
| `ready_cache.json` | saved "rise with the least movement" result |
| `Meshari2arm_O6_holding.usd`, `tools/build_holding_scene.py` | a scene where the hand already holds the egg (on top of `Meshari2arm_O6.usd`) |
| `eggs.yaml` (not in git) | the eggs the camera sees, in robot coordinates - written by the robot by itself while it runs (settings `SAVE_*` in `meshari2arm_brain.py`), or once with `/usr/bin/python3 tools/record_eggs.py` |
| `tools/eggs_to_ik.py` | `~/isaacsim/python.sh tools/eggs_to_ik.py pinch` (or `tip`): eggs.yaml -> 7 joint angles per egg in `eggs_ik.yaml`; end point = pinch centre between thumb and index, or the index fingertip |
| `Read_acuator/` | C++ ROS 2 Humble node that reads the RobStride motors over CAN (read only) - see its README |
| `STM32_CAN_Bridge/` | NUCLEO-L432KC firmware: the PC's CAN interface (slcan over USB) - see its README; `build/` = ready to flash |
| `DOCUMENTATION.md` | the full project log |
