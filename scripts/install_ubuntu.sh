#!/usr/bin/env bash
# One-time setup for this project on Ubuntu 22.04 (safe to re-run).
#   ROS 2 Humble (desktop: rclpy, rviz2, tf2) + realsense2_camera
#   RealSense udev rule (camera access without root)
#   egg detection: torch (CUDA 13.0 build with an NVIDIA GPU, else CPU) + ultralytics 8.4.220 for the system
#   Python 3.10 that ROS uses,
#   yolo_ros (mgonzs13, tag 4.7.1) built in ~/ros2_ws
#   license-free detector: onnxruntime (MIT) for the system Python in ~/egg_free_pkgs
# Usage: bash scripts/install_ubuntu.sh
set -euo pipefail

# never let conda's Python leak into the ROS install
while [ -n "${CONDA_PREFIX:-}" ]; do conda deactivate 2>/dev/null || break; done
PY=/usr/bin/python3

echo "== 1/6 ROS 2 apt repository"
if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y software-properties-common curl
  sudo add-apt-repository -y universe
  V=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  curl -fsSL -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${V}/ros2-apt-source_${V}.$(. /etc/os-release && echo "$VERSION_CODENAME")_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
fi

echo "== 2/6 ROS 2 Humble + realsense2_camera + Python tools"
sudo apt-get update
sudo apt-get install -y ros-humble-desktop ros-humble-realsense2-camera ros-humble-realsense2-description \
  python3-pip python3-numpy python3-colcon-common-extensions

echo "== 3/6 RealSense udev rule"
sudo curl -fsSL https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules \
  -o /etc/udev/rules.d/99-realsense-libusb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

echo "== 4/6 Python packages for system Python 3.10 (user site, no sudo)"
# numpy must stay 1.x (ROS Humble); packaging>=24.2 is needed by the newer setuptools that builds yolo_ros
# torch: CUDA 13.0 build when an NVIDIA GPU is present (yolo on the GPU, DEVICE = "cuda:0" in ros2/egg_yolo.launch.py,
# ~2.5 GB download), else the CPU build (then set DEVICE = "cpu"). torch and torchvision must come from the SAME index.
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  TORCH_INDEX=https://download.pytorch.org/whl/cu130; TORCH_PIN=("torch==2.14.1+cu130" "torchvision==0.29.1+cu130")
  echo "   NVIDIA GPU found -> CUDA torch"
else
  TORCH_INDEX=https://download.pytorch.org/whl/cpu; TORCH_PIN=("torch==2.14.1+cpu" "torchvision==0.29.2+cpu")
  echo "   no NVIDIA GPU -> CPU torch; set DEVICE = \"cpu\" in ros2/egg_yolo.launch.py"
fi
$PY -m pip install --user "${TORCH_PIN[@]}" --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple
$PY -m pip install --user "ultralytics==8.4.220" "lap>=0.5.12" "numpy<2" "packaging>=24.2" ftfy regex tqdm
# ultralytics may replace torchvision -> put the matching build back
$PY -m pip install --user --no-deps --force-reinstall "${TORCH_PIN[1]}" --index-url "$TORCH_INDEX"

echo "== 5/6 yolo_ros 4.7.1 (the last Python/ultralytics release; it has use_3d) in ~/ros2_ws"
mkdir -p "$HOME/ros2_ws/src"
[ -d "$HOME/ros2_ws/src/yolo_ros" ] || git clone --depth 1 --branch 4.7.1 https://github.com/mgonzs13/yolo_ros.git "$HOME/ros2_ws/src/yolo_ros"
(cd "$HOME/ros2_ws" && env -i HOME="$HOME" PATH=/usr/bin:/bin bash -c 'source /opt/ros/humble/setup.bash && colcon build --symlink-install')

echo "== 6/6 onnxruntime for the license-free detector (free_detector/) in ~/egg_free_pkgs"
$PY -m pip install --target "$HOME/egg_free_pkgs" --no-deps --upgrade onnxruntime==1.20.1

echo
echo "Done. Replug the camera, then in a NEW terminal:  source $(cd "$(dirname "$0")/.." && pwd)/env.sh"
