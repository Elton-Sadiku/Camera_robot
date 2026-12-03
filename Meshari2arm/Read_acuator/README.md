# read_acuator - reading the RobStride arm motors (C++, ROS 2 Humble)

Reads the Meshari arm's RobStride motors over CAN and publishes what they report. **Read only:** it never sends a
motion command (it only asks the motors to report themselves, communication type 24, and reads the bus voltage,
type 17).

```
Read_acuator/
  include/read_acuator/
    robstride_protocol.hpp    RobStride private CAN protocol (feedback, parameter read, faults, active reporting)
    socketcan.hpp             Linux SocketCAN raw socket
    actuator_reader_node.hpp  the ROS 2 node
  src/                        the matching .cpp files + main.cpp
  config/actuators.yaml       joint -> CAN ID -> motor model table (SET THE REAL CAN IDs)
  launch/read_actuators.launch.py
```

## What it publishes
| topic | type | content |
|---|---|---|
| `actuators/joint_states` | `sensor_msgs/JointState` | position (rad), velocity (rad/s), effort (N m) of every motor heard from in the last `stale_timeout_s`; joint = `sign` x motor + `offset` |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | per motor: OK / STALE / ERROR, temperature, mode (reset / calibration / run), fault bits, bus voltage, frame count |

Motor faults (undervoltage, overcurrent, overtemperature, encoder, stall overload, uncalibrated; and the type-21 fault
report) are also logged as errors when they appear.

## Protocol (RobStride user manuals RS02 / RS03)
* CAN 2.0, **1 Mbit/s**, 29-bit extended ID: `type (28..24) | data area 2 (23..8) | destination (7..0)`.
* **Feedback, type 2**: ID bits 15..8 = motor CAN ID, 21..16 = faults, 23..22 = mode; data (high byte first) angle,
  velocity, torque (0..65535 over the model's range), temperature x 10.
* Ranges: RS02 +-4 pi rad, +-44 rad/s, +-17 N m; RS03 +-4 pi rad, +-20 rad/s, +-60 N m (manuals);
  RS00 +-4 pi rad, +-33 rad/s, +-14 N m (from its specification - check with the RS00 manual,
  `limits_for_model()` in `src/robstride_protocol.cpp`).
* **Active reporting, type 24**: `01 02 03 04 05 06 01` switches it on - the motor then sends a type-2 frame every 10 ms.
  The node switches it on for every motor (again every second for a motor that is silent, e.g. powered later) and off
  when it exits.

## Connecting the PC to the CAN bus (through the STM32)
The PC reaches the motors through the **NUCLEO-L432KC** running the bridge firmware in `../STM32_CAN_Bridge`
(slcan over the Nucleo's USB, CAN1 at 1 Mbit/s + a 3.3 V CAN transceiver - see its README). Linux then makes it a
normal SocketCAN interface:
```bash
sudo apt install can-utils
scripts/start_can_bridge.sh            # = sudo slcand -o -c -s8 -S 921600 /dev/ttyACM0 can0 && sudo ip link set can0 up
candump can0                           # the motors' frames
```
(A USB-CAN adapter would work the same way: `sudo ip link set can0 up type can bitrate 1000000`.)

## Build and run
```bash
cd ~/ros2_ws/src && ln -s ~/Desktop/Mesharimovmentarm/Read_acuator .
cd ~/ros2_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select read_acuator
source install/setup.bash
ros2 launch read_acuator read_actuators.launch.py            # can_interface:=can1 config:=/path/to/my.yaml
ros2 topic echo /actuators/joint_states
ros2 run rqt_robot_monitor rqt_robot_monitor                 # the diagnostics, if installed
```
Without hardware, a virtual bus works for trying it out:
```bash
sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 up
ros2 launch read_acuator read_actuators.launch.py can_interface:=vcan0
cansend vcan0 028001FD#8000800080000177     # (can-utils) feedback from motor 1, run mode: 0 rad, 0 rad/s, 0 N m, 37.5 C
```
