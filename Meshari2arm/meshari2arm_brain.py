"""The "brain" of Meshari2arm.usd - an Isaac Sim behaviour script attached to /World in that file.

Open Meshari2arm.usd in Isaac Sim (started with Task2's isaac/isaac_ros2.sh), allow its script when asked, press
PLAY - and everything starts by itself:
  1. the REAL camera + egg detection (Task2 scripts/start_all.sh detect, in its own terminal window with the live
     view) - unless it is already running;
  2. the egg TWIN: the sim egg goes where the real camera sees the egg (up to 6 eggs). Without the camera (no
     detections at all) the test egg on the table stays where it is;
  3. the ARM (touch_egg.py): it touches the egg, comes back, looks again, ...
STOP pauses everything (the arm continues where it was on the next Play). Closing the stage stops the arm.
The camera window keeps running until you close it (or Ctrl+C in it).

Settings below. The twin values are the same as Task2's isaac/meshari_d455.py / scripts/start_all.sh.
"""
import builtins
import math
import os
import runpy
import shutil
import subprocess
import time

import numpy as np
import omni.kit.app
from omni.kit.scripting import BehaviorScript
from pxr import Gf, Sdf, Usd, UsdGeom

HERE = os.path.dirname(os.path.abspath(__file__))
# ============================== SETTINGS ==============================
TOUCH_SCRIPT = os.path.join(HERE, "touch_egg.py")             # the arm
TASK2 = os.path.dirname(HERE)                                  # the camera project: this repository (one level up)
START_DETECTION = os.environ.get("MESHARI2ARM_DETECTION", "1") != "0"   # on Play: start the real camera +
                              # detection if it is not running yet (MESHARI2ARM_DETECTION=0: never)
START_ARM = True              # on Play: start the arm
# egg twin (as isaac/meshari_d455.py --twin --twin-real-table 1.011)
TWIN_TOPIC = "/egg/points"
TWIN_MAX_EGGS = 6
TWIN_HIDE_AFTER_S = 1.0       # real egg not seen this long -> its sim egg is hidden
TWIN_MATCH_M = 0.10           # a detection within 10 cm of a tracked egg = the same egg
TWIN_SMOOTH = 0.4             # share of each new measurement (lower = smoother, slower)
TWIN_REAL_TABLE_Z = 1.011     # z of the REAL table in base_link (desk rig); None = use the real Z as it is (on the robot)
CAMERA_SLOT_XY = (0.1306, -0.043)   # sim camera slot (x, y)
REAL_CAMERA_XY = (0.0, 0.0)         # the real camera's middle in the real base_link
TABLE_TOP, EGG_WIDTH = 0.953, 0.044
# ======================================================================

EGG_PATH = "/World/TestEgg"


def log(msg):
    print(f"[meshari2arm] {msg}", flush=True)


class EggTwin:
    """Every egg the real camera sees (/egg/points) gets a sim egg at the same place. All changes go to the session
    layer, so the file itself is never modified."""

    def __init__(self, stage):
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
        import rclpy
        from geometry_msgs.msg import PoseArray

        self.stage, self.rclpy = stage, rclpy
        self.session = stage.GetSessionLayer()
        root = stage.GetRootLayer()
        paths = [EGG_PATH] + [f"/World/TwinEgg{k}" for k in range(1, TWIN_MAX_EGGS)]
        with Usd.EditContext(stage, self.session):
            for p in paths[1:]:                            # copies of the test egg (same mesh, size, material)
                if not stage.GetPrimAtPath(p).IsValid():
                    Sdf.CreatePrimInLayer(self.session, Sdf.Path(p))
                    Sdf.CopySpec(root, Sdf.Path(EGG_PATH), self.session, Sdf.Path(p))
                    UsdGeom.Imageable(stage.GetPrimAtPath(p)).MakeInvisible()
        self.slots = []
        for p in paths:
            prim = stage.GetPrimAtPath(p)
            op = next(o for o in UsdGeom.Xformable(prim).GetOrderedXformOps()
                      if o.GetOpType() == UsdGeom.XformOp.TypeTranslate)
            self.slots.append({"prim": prim, "op": op, "pos": None, "last": 0.0, "visible": p == EGG_PATH})
        self.active = False                               # becomes True with the first camera message
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("meshari2arm_twin")
        self.node.create_subscription(PoseArray, TWIN_TOPIC, self._on_points, 1)
        log(f"egg twin: following {TWIN_TOPIC} (until the camera sends something, the test egg stays on the table)")

    def _z(self, z):
        if TWIN_REAL_TABLE_Z is None:
            return z
        return max(TABLE_TOP + EGG_WIDTH / 2, TABLE_TOP + (z - TWIN_REAL_TABLE_Z))

    def _on_points(self, m):
        now = time.time()
        if not self.active:
            self.active = True
            log("the real camera is sending eggs - the sim eggs now follow it")
        dx, dy = CAMERA_SLOT_XY[0] - REAL_CAMERA_XY[0], CAMERA_SLOT_XY[1] - REAL_CAMERA_XY[1]
        dets = [(q.position.x + dx, q.position.y + dy, self._z(q.position.z)) for q in m.poses]
        pairs = sorted(((math.dist(d[:2], s["pos"][:2]), i, j) for i, d in enumerate(dets)
                        for j, s in enumerate(self.slots) if s["pos"] is not None and now - s["last"] < TWIN_HIDE_AFTER_S),
                       key=lambda t: t[0])
        used_d, used_s = set(), set()
        for dist, i, j in pairs:
            if dist > TWIN_MATCH_M or i in used_d or j in used_s:
                continue
            s = self.slots[j]
            s["pos"] = tuple(o + TWIN_SMOOTH * (n - o) for o, n in zip(s["pos"], dets[i]))
            s["last"] = now
            used_d.add(i)
            used_s.add(j)
        for i, d in enumerate(dets):
            if i in used_d:
                continue
            free = [j for j, s in enumerate(self.slots) if j not in used_s and now - s["last"] >= TWIN_HIDE_AFTER_S]
            if not free:
                break
            self.slots[free[0]].update(pos=d, last=now)
            used_s.add(free[0])

    def update(self):
        for _ in range(5):
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
        if not self.active:
            return
        now = time.time()
        with Usd.EditContext(self.stage, self.session):
            for s in self.slots:
                seen = s["pos"] is not None and now - s["last"] < TWIN_HIDE_AFTER_S
                if seen:
                    s["op"].Set(Gf.Vec3d(*s["pos"]))
                if seen != s["visible"]:
                    (UsdGeom.Imageable(s["prim"]).MakeVisible if seen else UsdGeom.Imageable(s["prim"]).MakeInvisible)()
                    s["visible"] = seen

    def close(self):
        try:
            self.node.destroy_node()
        except Exception:
            pass


class Meshari2ArmBrain(BehaviorScript):
    def on_init(self):
        self.twin = None
        log("ready - press Play: camera + detection, egg twin and the arm start by themselves")

    def on_play(self):
        if START_DETECTION:
            self._start_detection()
        if self.twin is None:
            try:
                self.twin = EggTwin(self.stage)
            except Exception as e:                       # no ROS 2 (Isaac not started with isaac_ros2.sh)
                log(f"egg twin not started ({e}) - start Isaac Sim with {TASK2}/isaac/isaac_ros2.sh for the camera")
        if START_ARM and getattr(builtins, "_meshari_touch_egg", None) is None:
            log(f"starting the arm: {TOUCH_SCRIPT}")
            runpy.run_path(TOUCH_SCRIPT, run_name="__main__")

    def on_update(self, current_time, delta_time):
        if self.twin is not None:
            self.twin.update()

    def on_destroy(self):                                 # stage closed / script removed: stop the arm and the twin
        run = getattr(builtins, "_meshari_touch_egg", None)
        if run is not None:
            run["stop"]()
        if self.twin is not None:
            self.twin.close()
            self.twin = None

    def _start_detection(self):
        if subprocess.run(["pgrep", "-f", "ros2/egg_xyz.py|free_detector/egg_detect_node.py"],
                          capture_output=True).returncode == 0:
            log("the camera + detection are already running")
            return
        script = os.path.join(TASK2, "scripts", "start_all.sh")
        term = shutil.which("gnome-terminal")
        if not os.path.exists(script) or term is None:
            log(f"cannot start the camera ({script} or gnome-terminal missing) - start it yourself: {script} detect")
            return
        env = {k: v for k, v in os.environ.items() if k in ("HOME", "DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS",
                                                             "XDG_RUNTIME_DIR", "USER", "LANG", "WAYLAND_DISPLAY")}
        env["PATH"] = "/usr/bin:/bin"
        subprocess.Popen([term, "--title=Meshari2arm camera", "--", script, "detect"], cwd=TASK2, env=env,
                         start_new_session=True)
        log("started the real camera + detection in a new terminal window (close it to stop the camera)")
