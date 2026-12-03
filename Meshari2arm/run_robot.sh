#!/usr/bin/env bash
# Starts Isaac Sim 5.1 with its ROS 2 Humble bridge and opens the robot scene Meshari2arm_O6.usd.
# Then: allow the file's scripts (Yes) and press Play - camera + detection, the egg twin and the arm start by themselves.
#   ./run_robot.sh                       (MESHARI2ARM_DETECTION=0 ./run_robot.sh = without the real camera)
# Same ROS 2 / DDS environment as ../isaac/isaac_ros2.sh, so ROS 2 terminals see the topics.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACSIM="${ISAACSIM:-$HOME/isaacsim}"
TASK2="${TASK2:-$(cd "$HERE/.." && pwd)}"                 # the camera side = this repository (one level up)

# Isaac Sim (Python 3.11) must not see the system ROS (Python 3.10) or conda
strip() { echo "$1" | tr ':' '\n' | grep -v -E '^/opt/ros/|/(mini|ana)conda[^/]*/' | grep -v '^$' | paste -sd: ; }
PATH="$(strip "$PATH")"; export PATH
LD_LIBRARY_PATH="$(strip "${LD_LIBRARY_PATH:-}")"
unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH ROS_PYTHON_VERSION \
      CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PYTHON_EXE CONDA_EXE _CE_CONDA _CE_M
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$ISAACSIM/exts/isaacsim.ros2.bridge/humble/lib"
[ -f "$TASK2/config/fastdds_shm.xml" ] && export FASTRTPS_DEFAULT_PROFILES_FILE="$TASK2/config/fastdds_shm.xml"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

if pgrep -f "kit/kit .*isaacsim" >/dev/null; then
  echo "Isaac Sim is already running - close it first (two at once slow everything down and doubles the eggs)"
  exit 1
fi
cd "$TASK2" 2>/dev/null || cd "$HERE"
exec "$ISAACSIM/isaac-sim.sh" --exec "$HERE/open_in_isaac.py $HERE/Meshari2arm_O6.usd"
