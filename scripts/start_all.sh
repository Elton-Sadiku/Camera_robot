#!/usr/bin/env bash
# The camera side of the robot: real D455 + license-free D-FINE egg detection + egg X, Y, Z + image window.
# Ctrl+C (or closing this window) stops everything.
#
#   scripts/start_all.sh detect     # what the robot scene (meshari2arm_brain.py) starts on Play
#   scripts/start_all.sh            # the same ("detect" is the only mode)
#
# Detector: free_detector/egg_detect_node.py (D-FINE model run with onnxruntime - Apache-2.0 / MIT, no YOLO).
#   MODEL=<model.onnx> scripts/start_all.sh   picks another D-FINE model
# Logs: /tmp/meshari_egg/*.log
set -u
# ======================== SETTINGS - change values here ==================================================================
# where the camera is:  RIG=desk (test rig, default)  or  RIG=robot (camera in the robot's slot)
#   RIG=robot: measure the camera tilt on the robot first and put it into
#   shared/d455_model.py MOUNT_RPY (and MOUNT_XYZ)
RIG="${RIG:-desk}"
if [ "$RIG" = robot ]; then
    MOUNT_ARGS=""                                           # robot: shared/d455_model.py MOUNT_XYZ / MOUNT_RPY
else
    MOUNT_ARGS="mount_pitch:=0.2051 mount_roll:=-0.0009"    # desk rig, measured 30.11.2026 12:29: 11.75 deg down, -0.05 deg roll, 14.2 cm above the table
fi
LOG=/tmp/meshari_egg                                        # log files of every part
# =========================================================================================================================
MODE="${1:-detect}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_ARG=""
[ -n "${MODEL:-}" ] && MODEL_ARG="-p model:=$(realpath "${MODEL}")"
mkdir -p "$LOG"
PIDS=()

ros() {  # ros <name> <command...>: run in the ROS environment, in the background, logged
    local name=$1; shift
    (cd "$ROOT" && env -i HOME="$HOME" PATH=/usr/bin:/bin DISPLAY="${DISPLAY:-:0}" XAUTHORITY="${XAUTHORITY:-}" \
        bash -c "source ./env.sh >/dev/null && exec $*") >"$LOG/$name.log" 2>&1 &
    PIDS+=($!)
    echo "  started $name  (log: $LOG/$name.log)"
}

stop_all() {
    echo; echo "stopping everything ..."
    for p in "${PIDS[@]}"; do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
    sleep 2
    for p in "${PIDS[@]}"; do pkill -KILL -P "$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; done
    echo "done."
}
trap stop_all EXIT INT TERM HUP

if [ "$MODE" != detect ]; then
    echo "unknown mode '$MODE' - only 'detect' (the robot's camera mode) is in this folder"; exit 1
fi
echo "== meshari egg detection: rig '$RIG', detector D-FINE (license-free)${MODEL_ARG:+  ($MODEL_ARG)}"
ros camera "ros2 launch ros2/d455.launch.py rviz:=false $MOUNT_ARGS"
sleep 6
# egg detection + egg X, Y, Z: egg/point, egg/points, egg/scores (log name egg_xyz.log - read by show_status.py)
ros egg_xyz "python3 free_detector/egg_detect_node.py --ros-args -p source:=real $MODEL_ARG"
sleep 4
ros image "ros2 run rqt_image_view rqt_image_view /free/dbg_image"

echo
echo "Running. Live view below (Ctrl+C or close this window to stop everything):"
echo
# one status line for the eggs (rewritten in place) + the arm's messages - instead of ~30 log lines per second;
# the full logs stay in $LOG
python3 "$ROOT/scripts/show_status.py" "$LOG" &
PIDS+=($!)
wait
