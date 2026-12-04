"""Saves the eggs the real camera sees into eggs.yaml - one entry per egg, in robot coordinates.

  source /opt/ros/humble/setup.bash
  /usr/bin/python3 tools/record_eggs.py              (listens 2 s, then writes eggs.yaml in this project)
  /usr/bin/python3 tools/record_eggs.py 5 my.yaml    (listen 5 s, write my.yaml)
(/usr/bin/python3 = the system Python 3.10 that ROS 2 Humble needs, not conda's python)

Needs the camera + detection running (Task2 scripts/start_all.sh detect): it reads /egg/points + /egg/scores.
Over the listening time every egg is averaged (less noise); an egg seen in less than MIN_SEEN of the frames is
dropped (flicker / false detection).

Two coordinates are written per egg:
  camera: what the detection publishes (real base_link, m)
  x y z : the same point in the robot model's frame (the frame the IK works in) - the same conversion the egg twin
          in meshari2arm_brain.py uses (keep the constants below equal to the ones there)
"""
import math
import os
import sys
import time

import rclpy
import yaml
from geometry_msgs.msg import PoseArray
from std_msgs.msg import Float32MultiArray

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD_S = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "eggs.yaml")

# --- the same as in meshari2arm_brain.py (real camera -> robot model) ---
CAMERA_SLOT_XY = (0.1306, -0.043)
REAL_CAMERA_XY = (0.0, 0.0)
TWIN_REAL_TABLE_Z = 1.011      # None = use the real z as it is
TABLE_TOP, EGG_WIDTH = 0.953, 0.044

SAME_EGG_M = 0.03              # detections closer than this = the same egg
MIN_SEEN = 0.5                 # an egg must be in at least this share of the frames


def to_robot(x, y, z):
    dx, dy = CAMERA_SLOT_XY[0] - REAL_CAMERA_XY[0], CAMERA_SLOT_XY[1] - REAL_CAMERA_XY[1]
    if TWIN_REAL_TABLE_Z is not None:
        z = max(TABLE_TOP + EGG_WIDTH / 2, TABLE_TOP + (z - TWIN_REAL_TABLE_Z))
    return x + dx, y + dy, z


def main():
    rclpy.init()
    node = rclpy.create_node("record_eggs")
    eggs, frames, last_scores = [], [0], []      # eggs: {"pts": [(x,y,z)], "scores": []}

    def on_scores(m):
        last_scores[:] = list(m.data)

    def on_points(m):
        frames[0] += 1
        for i, p in enumerate(m.poses):
            pt = (p.position.x, p.position.y, p.position.z)
            sc = last_scores[i] if i < len(last_scores) else None
            near = min(eggs, key=lambda e: math.dist(e["pts"][-1], pt), default=None)
            if near is not None and math.dist(near["pts"][-1], pt) < SAME_EGG_M:
                near["pts"].append(pt)
                near["scores"].append(sc)
            else:
                eggs.append({"pts": [pt], "scores": [sc]})

    node.create_subscription(Float32MultiArray, "/egg/scores", on_scores, 1)
    node.create_subscription(PoseArray, "/egg/points", on_points, 1)
    print(f"listening to /egg/points for {RECORD_S:.1f} s ...", flush=True)
    end = time.time() + RECORD_S
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.shutdown()

    if frames[0] == 0:
        sys.exit("no message on /egg/points - is the camera + detection running?")
    out = []
    for e in sorted(eggs, key=lambda e: -len(e["pts"])):
        if len(e["pts"]) < MIN_SEEN * frames[0]:
            continue
        cx, cy, cz = (sum(c) / len(e["pts"]) for c in zip(*e["pts"]))
        x, y, z = to_robot(cx, cy, cz)
        sc = [s for s in e["scores"] if s is not None]
        out.append({"id": len(out) + 1,
                    "x": round(x, 4), "y": round(y, 4), "z": round(z, 4),
                    "camera": {"x": round(cx, 4), "y": round(cy, 4), "z": round(cz, 4)},
                    "score": round(sum(sc) / len(sc), 3) if sc else None,
                    "seen": round(len(e["pts"]) / frames[0], 2)})
    doc = {"frame": "robot model base_link (m): x left, y forward = minus, z up",
           "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
           "eggs": out}
    with open(OUT, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    print(f"{len(out)} egg(s) written to {OUT}")
    for e in out:
        print(f"  egg {e['id']}: x={e['x']} y={e['y']} z={e['z']}  (score {e['score']})")


if __name__ == "__main__":
    main()
