"""The "brain" of Meshari2arm.usd - an Isaac Sim behaviour script attached to /World in that file.

Open Meshari2arm_O6.usd in Isaac Sim (run_robot.sh does it), allow its scripts when asked, press
PLAY - and everything starts by itself:
  1. the REAL camera + egg detection (Task2 scripts/start_all.sh detect, in its own terminal window with the live
     view) - unless it is already running;
  2. the egg TWIN: the sim egg goes where the real camera sees the egg (up to 6 eggs). Without the camera (no
     detections at all) the test egg on the table stays where it is;
  3. the ARM (touch_egg.py): it touches the egg, comes back, looks again, ...
STOP pauses everything (the arm continues where it was on the next Play). Closing the stage stops the arm.
The camera window keeps running until you close it (or Ctrl+C in it).

Settings below (the twin values match the desk test rig in ../scripts/start_all.sh).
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
# egg twin (the sim egg follows the real one)
TWIN_TOPIC = "/egg/points"
TWIN_MAX_EGGS = 6
TWIN_HIDE_AFTER_S = 1.0       # real egg not seen this long -> its sim egg is hidden
TWIN_MATCH_M = 0.10           # a detection within 10 cm of a tracked egg = the same egg
TWIN_SMOOTH = 0.4             # share of each new measurement (lower = smoother, slower)
TWIN_REAL_TABLE_Z = 1.011     # z of the REAL table in base_link (desk rig); None = use the real Z as it is (on the robot)
CAMERA_SLOT_XY = (0.1306, -0.043)   # sim camera slot (x, y)
REAL_CAMERA_XY = (0.0, 0.0)         # the real camera's middle in the real base_link
TABLE_TOP, EGG_WIDTH = 0.953, 0.044
# eggs.yaml: the eggs the camera sees, saved by themselves while the robot runs (tools/eggs_to_ik.py reads it)
SAVE_EGGS_YAML = os.path.join(HERE, "eggs.yaml")   # None = do not save
SAVE_EVERY_S = 1.0            # check at most this often
SAVE_MOVE_M = 0.005           # rewrite only when an egg moved more than this, or an egg came / went
SAVE_STEADY_S = 0.5           # an egg must be seen this long before it is saved (no flicker)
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
            self.slots.append({"prim": prim, "op": op, "pos": None, "last": 0.0, "visible": p == EGG_PATH,
                               "raw": None, "since": 0.0})
        self.saved, self.next_save = None, 0.0           # eggs last written to eggs.yaml, when to check again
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
        raws = [(q.position.x, q.position.y, q.position.z) for q in m.poses]
        pairs = sorted(((math.dist(d[:2], s["pos"][:2]), i, j) for i, d in enumerate(dets)
                        for j, s in enumerate(self.slots) if s["pos"] is not None and now - s["last"] < TWIN_HIDE_AFTER_S),
                       key=lambda t: t[0])
        used_d, used_s = set(), set()
        for dist, i, j in pairs:
            if dist > TWIN_MATCH_M or i in used_d or j in used_s:
                continue
            s = self.slots[j]
            s["pos"] = tuple(o + TWIN_SMOOTH * (n - o) for o, n in zip(s["pos"], dets[i]))
            s["raw"] = raws[i]
            s["last"] = now
            used_d.add(i)
            used_s.add(j)
        for i, d in enumerate(dets):
            if i in used_d:
                continue
            free = [j for j, s in enumerate(self.slots) if j not in used_s and now - s["last"] >= TWIN_HIDE_AFTER_S]
            if not free:
                break
            self.slots[free[0]].update(pos=d, last=now, raw=raws[i], since=now)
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
        self._save(now)

    def _save(self, now):
        """Writes the eggs seen now to eggs.yaml when they changed. With no egg in view the file is kept as it was
        (the hand hides the egg while picking it - the last place it was seen stays in the file)."""
        if SAVE_EGGS_YAML is None or now < self.next_save:
            return
        self.next_save = now + SAVE_EVERY_S
        eggs = [s for s in self.slots if s["pos"] is not None and s["raw"] is not None
                and now - s["last"] < TWIN_HIDE_AFTER_S and now - s["since"] >= SAVE_STEADY_S]
        if not eggs:
            return
        eggs.sort(key=lambda s: (s["pos"][0], s["pos"][1]))   # a fixed order: left to right
        pts = [s["pos"] for s in eggs]
        if self.saved is not None and len(pts) == len(self.saved) and \
                all(math.dist(a, b) <= SAVE_MOVE_M for a, b in zip(pts, self.saved)):
            return
        try:
            import yaml
            doc = {"frame": "robot model base_link (m): x left, y forward = minus, z up",
                   "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "eggs": [{"id": k + 1,
                             "x": round(s["pos"][0], 4), "y": round(s["pos"][1], 4), "z": round(s["pos"][2], 4),
                             "camera": {"x": round(s["raw"][0], 4), "y": round(s["raw"][1], 4),
                                        "z": round(s["raw"][2], 4)}}
                            for k, s in enumerate(eggs)]}
            tmp = SAVE_EGGS_YAML + ".tmp"
            with open(tmp, "w") as f:
                yaml.safe_dump(doc, f, sort_keys=False)
            os.replace(tmp, SAVE_EGGS_YAML)               # a reader never sees a half-written file
            self.saved = pts
            log(f"saved {len(pts)} egg(s) to {SAVE_EGGS_YAML}")
        except Exception as e:
            log(f"could not save {SAVE_EGGS_YAML}: {e}")
            self.next_save = now + 10.0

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
                log(f"egg twin not started ({e}) - start Isaac Sim with run_robot.sh for the camera")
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
        if subprocess.run(["pgrep", "-f", "free_detector/egg_detect_node.py"],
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
