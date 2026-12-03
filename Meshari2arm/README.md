# Meshari2arm - the arms with the Linker Hand O6 (Isaac Sim) + the real-motor code

The robot side of the project: Meshari2arm with two Linker Hand O6 hands in NVIDIA Isaac Sim 5.1 picks up the egg
that the real D455 sees (camera side: the rest of this repository) between thumb and index, lifts it, holds it and
puts it back. Plus the code for the real motors (RobStride over CAN through an STM32).
Full description, changes and test results: `DOCUMENTATION.md`.

## Run

```bash
./run_robot.sh        # Isaac Sim + ROS 2 bridge, opens Meshari2arm_O6.usd; allow its scripts (Yes), press Play
```

On Play the scene starts the camera + egg detection (`../scripts/start_all.sh detect`), the egg twin and the arm.

## Not in the repository

| File | Why | Where |
|---|---|---|
| `Meshari2arm_O6.usd` (robot scene, ~279 MB) | over GitHub's 100 MB limit | copy it next to `run_robot.sh` from the project share |
| `LinkerO6/` (Linker Hand O6 left / right models) | the hand manufacturer's models | copy it next to `run_robot.sh` |

The scene runs its two scripts (`meshari2arm_brain.py`, `o6_hand_control.py`) from the folder its file sets
(`/World` attribute `omni:scripting:scripts`, today `~/Desktop/Mesharimovmentarm/`).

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
| `Read_acuator/` | C++ ROS 2 Humble node that reads the RobStride motors over CAN (read only) - see its README |
| `STM32_CAN_Bridge/` | NUCLEO-L432KC firmware: the PC's CAN interface (slcan over USB) - see its README; `build/` = ready to flash |
| `DOCUMENTATION.md` | the full project log |
