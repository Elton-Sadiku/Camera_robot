#!/usr/bin/env bash
# One command for the whole project: real D455 + yolo_ros egg detection + egg X, Y, Z + image window
# (+ Isaac Sim with the egg twin). Ctrl+C (or closing this window) stops everything.
#
#   scripts/start_all.sh            # real camera + Isaac Sim twin (default)
#   scripts/start_all.sh real       # real camera only (with RViz)
#   scripts/start_all.sh sim        # Isaac Sim only (test egg, its own D455, yolo on /sim)
#   scripts/start_all.sh detect     # real camera + detection only (no RViz, no Isaac Sim) - what Meshari2arm.usd
#                                   # starts on Play when Isaac Sim is already open
#
# Settings below: the desk test rig values. When the camera is on the robot, set MOUNT_ARGS="" (MOUNT_RPY is used)
# and TWIN_ARGS="--twin-real-z".
# Logs: /tmp/meshari_egg/*.log
set -u
# ======================== SETTINGS - change values here ==================================================================
# camera tilt of the DESK TEST RIG in radians (1 deg = 0.0174533); measure with scripts/measure_mount.py.
#   On the robot: MOUNT_ARGS=""  (then shared/d455_model.py MOUNT_RPY is used)
# one switch for where the camera is:  RIG=desk (test rig, default)  or  RIG=robot (camera in the robot's slot)
#   RIG=robot scripts/start_all.sh detect     - re-measure the tilt on the robot (scripts/measure_mount.py) and put it
#   into shared/d455_model.py MOUNT_RPY first
RIG="${RIG:-desk}"
if [ "$RIG" = robot ]; then
    MOUNT_ARGS=""                                           # robot: shared/d455_model.py MOUNT_XYZ / MOUNT_RPY
    TWIN_ARGS="--twin-real-z"                               # robot: same table as the sim
else
    MOUNT_ARGS="mount_pitch:=0.2051 mount_roll:=-0.0009"    # desk rig, measured 30.11.2026 12:29: 11.75 deg down, -0.05 deg roll, 14.2 cm above the table
    TWIN_ARGS="--twin-real-table 1.011"                     # desk rig: 1.153 m camera - 0.142 m above the table
fi
# the arm script started inside Isaac Sim (twin / sim mode): the index fingertip touches the eggs.
#   TOUCH=0 scripts/start_all.sh   -> camera + twin only, no arm
TOUCH_SCRIPT="${TOUCH_SCRIPT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/Meshari2arm/touch_egg.py}"
LOG=/tmp/meshari_egg                                        # log files of every part
# =========================================================================================================================
MODE="${1:-twin}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# other model: MODEL=detection/yolo/egg_ball_ls2_yolov8s.pt scripts/start_all.sh real
# license-free detector (D-FINE + onnxruntime, no ultralytics / yolo_ros): DETECTOR=free scripts/start_all.sh real
#   (MODEL=<model.onnx> picks another free model)
DETECTOR="${DETECTOR:-free}"   # license-free D-FINE detector (Apache-2.0 / MIT) by default; DETECTOR=yolo = the YOLO one (AGPL)
TOUCH_ARGS=""
if [ "${TOUCH:-1}" != 0 ] && [ -f "$TOUCH_SCRIPT" ]; then TOUCH_ARGS="--touch $TOUCH_SCRIPT"; fi
MODEL_ARG=""
if [ -n "${MODEL:-}" ]; then
    [ "$DETECTOR" = free ] && MODEL_ARG="-p model:=$(realpath "${MODEL}")" || MODEL_ARG="model:=$(realpath "${MODEL}")"
fi
detector() {  # detector real|sim: egg detection + egg X, Y, Z (egg/point, egg/points) + image window
    if [ "$DETECTOR" = free ]; then
        ros egg_xyz "python3 free_detector/egg_detect_node.py --ros-args -p source:=$1 $MODEL_ARG"
        IMG=/free/dbg_image
    elif [ "$1" = real ]; then
        ros yolo "ros2 launch ros2/egg_yolo.launch.py $MODEL_ARG"
        ros egg_xyz "python3 ros2/egg_xyz.py"
        IMG=/yolo/dbg_image
    else
        ros yolo "ros2 launch ros2/egg_yolo.launch.py source:=sim $MODEL_ARG"
        ros egg_xyz "python3 ros2/egg_xyz.py --ros-args -r __ns:=/sim -p detections:=/sim/yolo/detections_3d"
        IMG=/sim/yolo/dbg_image
    fi
    [ "$1" = sim ] && [ "$DETECTOR" = free ] && IMG=/sim/free/dbg_image
    sleep 4
    ros image "ros2 run rqt_image_view rqt_image_view $IMG"
}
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
    pkill -f "[k]it/python/bin/python3 isaac/meshari_d455.py" 2>/dev/null
    sleep 2
    for p in "${PIDS[@]}"; do pkill -KILL -P "$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; done
    echo "done."
}
trap stop_all EXIT INT TERM HUP

echo "== meshari egg detection: mode '$MODE', rig '$RIG', detector '$DETECTOR'${MODEL_ARG:+  ($MODEL_ARG)}"
case "$MODE" in
  real|twin)
    RVIZ=false; [ "$MODE" = real ] && RVIZ=true
    ros camera "ros2 launch ros2/d455.launch.py rviz:=$RVIZ $MOUNT_ARGS"
    sleep 6
    detector real
    if [ "$MODE" = twin ]; then
        (cd "$ROOT" && isaac/isaac_ros2.sh isaac/meshari_d455.py --run --twin $TWIN_ARGS $TOUCH_ARGS) >"$LOG/isaac.log" 2>&1 &
        PIDS+=($!)
        echo "  started isaac twin  (log: $LOG/isaac.log) - the Isaac Sim window opens in ~30 s"
    fi
    ;;
  detect)
    ros camera "ros2 launch ros2/d455.launch.py rviz:=false $MOUNT_ARGS"
    sleep 6
    detector real
    ;;
  sim)
    (cd "$ROOT" && isaac/isaac_ros2.sh isaac/meshari_d455.py --run --test-egg $TOUCH_ARGS) >"$LOG/isaac.log" 2>&1 &
    PIDS+=($!)
    echo "  started isaac sim  (log: $LOG/isaac.log)"
    ros tf "ros2 launch ros2/d455.launch.py camera:=false"
    detector sim
    ;;
  *) echo "unknown mode '$MODE' (real | twin | sim | detect)"; exit 1 ;;
esac

echo
echo "Running. Live view below (Ctrl+C or close this window to stop everything):"
[ -n "$TOUCH_ARGS" ] && [ "$MODE" = twin -o "$MODE" = sim ] && echo "  the arm starts by itself in Isaac Sim ($TOUCH_SCRIPT)"
echo
# one status line for the eggs (rewritten in place) + the arm's messages - instead of ~30 log lines per second;
# the full logs stay in $LOG
python3 "$ROOT/scripts/show_status.py" "$LOG" &
PIDS+=($!)
wait
