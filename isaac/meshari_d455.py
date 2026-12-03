"""Isaac Sim 5.1: the meshari robot with its D455, a test table + egg and the egg digital twin.

ONE file (earlier: meshari_d455.py + add_test_egg.py + egg_twin.py).
All values you may want to change (camera tilt, table, egg size, twin) are in SETTINGS just below.

What it does
  1. opens  "Isaac SIm/meshari 1.usd"   (your robot file; it is NOT modified)
  2. puts a D455 in the torso's camera slot (child of base_link, looks forward -Y, tilt = CAMERA_PITCH_DEG)
  3. depth camera with the REAL D455 depth calibration, colour camera with the REAL colour calibration
  4. OmniGraph that, on Play, publishes the same topics / frame ids as the real camera under /sim:
        /sim/camera/camera/depth/image_rect_raw, depth/camera_info, depth/color/points
        /sim/camera/camera/color/image_raw, color/camera_info
        /sim/camera/camera/aligned_depth_to_color/image_raw + camera_info   (depth rendered by the colour camera)
  5. saves "Isaac SIm/meshari_d455.usd" and writes config/sim_color_extrinsics.json
  6. with --run, optionally:
        --test-egg   test table + real-size egg in front of the robot (not saved)
        --twin       every egg the REAL camera sees (/egg/points) gets a sim egg at the same place
                     (publishes /twin/egg_poses for scripts/measure_sync.py)

Run (from the project folder):
  isaac/isaac_ros2.sh isaac/meshari_d455.py                            # build + save, then exit
  isaac/isaac_ros2.sh isaac/meshari_d455.py --run                      # build, save, publish (GUI)
  isaac/isaac_ros2.sh isaac/meshari_d455.py --run --test-egg           # + table and egg
  isaac/isaac_ros2.sh isaac/meshari_d455.py --run --twin --twin-real-table 1.028   # + digital twin (desk rig)
  ... --touch ~/Desktop/Mesharimovmentarm/touch_egg.py     # + the arm touches the eggs (no Script Editor needed)
Command-line options (--pitch-deg, --roll-deg, --twin-real-table, --ns) override the SETTINGS for one run.
"""

# =====================================================================================================================
# SETTINGS - change values here. Units: metres, degrees, kg, seconds. World = base_link: X left, -Y forward, Z up.
# =====================================================================================================================

# ---- camera mount (keep equal to shared/d455_model.py MOUNT_RPY, measure with scripts/measure_mount.py)
CAMERA_PITCH_DEG = 11.55          # tilt down (+ = looking down)
CAMERA_ROLL_DEG = 0.0             # 0 = straight in the torso slot
CAMERA_SLOT_XYZ = (0.1306, -0.043, 1.153)   # front-glass centre of the D455 in the torso slot (from the CAD)

# ---- test table (as on the real robot: 20 cm below and 20 cm in front of the camera)
TABLE_BELOW_CAMERA = 0.20         # table top this far below the camera
TABLE_AHEAD_OF_CAMERA = 0.20      # near edge this far in front of the camera
TABLE_WIDTH = 1.10                # along X (left-right)
TABLE_DEPTH = 0.60                # along -Y (away from the robot)
TABLE_THICKNESS = 0.03
TABLE_CENTER_X = 0.13             # robot centre is x = 0.13
TABLE_COLOR = (0.06, 0.07, 0.07)  # dark mat, like the real test scene (RGB 0..1)

# ---- egg (a hen egg)
EGG_LENGTH = 0.057                # 57 mm
EGG_WIDTH = 0.044                 # 44 mm
EGG_X, EGG_Y = 0.13, -0.36        # where the test egg lies (keep EGG_Y -0.25..-0.43 = arm reach)
EGG_YAW_DEG = 75.0                # heading of the lying egg (90 = side-on to the camera, 0 = end-on)
EGG_COLOR = (0.62, 0.36, 0.22)    # brown (RGB 0..1)

# ---- digital twin (--twin)
TWIN_TOPIC = "/egg/points"        # real eggs (PoseArray in base_link) from ros2/egg_xyz.py or free_detector
TWIN_MAX_EGGS = 6                 # sim eggs available
TWIN_HIDE_AFTER_S = 1.0           # real egg not seen this long -> its sim egg is hidden
TWIN_MATCH_M = 0.10               # a detection within 10 cm of a tracked egg = the same egg
TWIN_SMOOTH = 0.4                 # 0..1 share of each new measurement (lower = smoother, slower)
TWIN_REAL_TABLE_Z = 0.992         # real table height in base_link (desk rig; start_all.sh passes it)
REAL_CAMERA_XY = (0.0, 0.0)       # the camera's middle in the REAL robot's base_link (shared/d455_model.py: right
                                  # above the robot's centre). The twin shifts the real eggs by CAMERA_SLOT - this,
                                  # so they sit in front of the sim camera exactly as the real eggs in front of the real one

# ---- ROS 2
ROS_NAMESPACE = "sim/camera/camera"   # the real D455 uses camera/camera

# =====================================================================================================================

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent  # project folder
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "Isaac SIm" / "meshari 1.usd"))
ap.add_argument("--out", default=str(ROOT / "Isaac SIm" / "meshari_d455.usd"))
ap.add_argument("--run", action="store_true", help="after saving, press Play and keep publishing")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--test-egg", action="store_true", help="with --run: test table + egg (not saved)")
ap.add_argument("--twin", action="store_true", help="with --run: sim eggs follow the real camera's eggs")
ap.add_argument("--twin-real-table", type=float, default=TWIN_REAL_TABLE_Z,
                help="twin: z of the REAL table in base_link; the sim egg keeps its height above it")
ap.add_argument("--twin-real-z", action="store_true", help="twin: use the real Z as is (camera on the robot, same table)")
ap.add_argument("--pitch-deg", type=float, default=CAMERA_PITCH_DEG, help="camera tilt, + = down")
ap.add_argument("--roll-deg", type=float, default=CAMERA_ROLL_DEG)
ap.add_argument("--ns", default=ROS_NAMESPACE, help="ROS 2 namespace of the sim camera")
ap.add_argument("--touch", default="", help="with --run: a script to start inside Isaac Sim once the scene plays "
                "(the arm: touch_egg.py) - instead of pasting it into the Script Editor")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless or not args.run})

import omni.kit.app  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
app.update()

import omni.graph.core as og  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

# ---- derived values (not settings)
ROBOT = "/World/Sim"
PARENT_LINK = ROBOT + "/base_link"         # torso is fixed to base_link
FORWARD_YAW_DEG = -90.0                    # D455 asset looks along +X; rotate it to look along -Y
MOUNT = PARENT_LINK + "/camera_link"       # = ROS camera_link (x fwd, y left, z up)
D455_ASSET = "/Isaac/Sensors/Intel/RealSense/rsd455.usd"
DEPTH_ORIGIN_IN_LINK = (0.0, 0.0475, 0.0)  # left imager: the real D455's depth origin
COLOR_CAL = json.loads((ROOT / "config" / "d455_color_intrinsics.json").read_text())
COLOR_RES = (COLOR_CAL["width"], COLOR_CAL["height"])
NS = args.ns.strip("/")
DEPTH_FRAME, COLOR_FRAME = "camera_depth_optical_frame", "camera_color_optical_frame"
GRAPH = "/World/D455_ROS2"
CAMERA_Z = CAMERA_SLOT_XYZ[2]
TABLE_TOP = CAMERA_Z - TABLE_BELOW_CAMERA                 # 0.953 m with the defaults
TABLE_NEAR_Y = CAMERA_SLOT_XYZ[1] - TABLE_AHEAD_OF_CAMERA  # -0.243 m (forward is -Y)


# =====================================================================================================================
# 1. robot + D455 + ROS 2 graph
# =====================================================================================================================
def set_rt(prim, pos, rpy_deg):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*rpy_deg))


def to_parent(stage, parent_path, world_pos):
    """World point -> parent-local point (base_link is at the origin here, but stay general)."""
    m = UsdGeom.Xformable(stage.GetPrimAtPath(parent_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return m.GetInverse().Transform(Gf.Vec3d(*world_pos))


def mount_camera(stage):
    link = UsdGeom.Xform.Define(stage, MOUNT).GetPrim()
    set_rt(link, to_parent(stage, PARENT_LINK, CAMERA_SLOT_XYZ), (args.roll_deg, args.pitch_deg, FORWARD_YAW_DEG))

    # visual D455 (official NVIDIA model, real size 124 x 29 x 26 mm, origin = front glass)
    body = stage.DefinePrim(MOUNT + "/D455", "Xform")
    body.GetReferences().ClearReferences()
    body.GetReferences().AddReference(get_assets_root_path() + D455_ASSET)
    # The asset ships its own rigid body + colliders; nested in the base_link rigid body that is an error, so the
    # physics schemas are removed here (the NVIDIA asset itself is untouched). The camera moves with base_link.
    for p in Usd.PrimRange(body):
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI, PhysxSchema.PhysxRigidBodyAPI,
                    UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI, PhysxSchema.PhysxCollisionAPI):
            if p.HasAPI(api):
                p.RemoveAPI(api)
    for p in list(Usd.PrimRange(body)):       # its IMU needs that rigid body and is not used
        if p.GetTypeName() == "IsaacImuSensor":
            p.SetActive(False)
    color = next((p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Camera) and "color" in p.GetName().lower()), None)
    if color:   # near clip 5 cm (eggs from ~15 cm); REAL colour intrinsics (the asset's camera is ~90 deg wide)
        cc = UsdGeom.Camera(color)
        cc.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 20.0))
        f = cc.GetFocalLengthAttr().Get() or 1.93
        cc.GetHorizontalApertureAttr().Set(COLOR_RES[0] * f / COLOR_CAL["fx"])
        cc.GetVerticalApertureAttr().Set(COLOR_RES[1] * f / COLOR_CAL["fy"])
        print(f"[d455] colour camera {COLOR_RES[0]}x{COLOR_RES[1]}, fx={COLOR_CAL['fx']:.1f} px (real D455 calibration)")

    # depth camera with the real calibration (cx, cy = image centre; the real ones are 1.5 px off: negligible)
    cal = json.loads((ROOT / "config" / "d455_intrinsics.json").read_text())
    w, h, fx = cal["width"], cal["height"], cal["fx"]
    pix = 1.93 / fx                               # mm per pixel, keeps the asset's 1.93 mm focal length
    cam = UsdGeom.Camera.Define(stage, MOUNT + "/" + DEPTH_FRAME)
    cam.CreateFocalLengthAttr(fx * pix)
    cam.CreateHorizontalApertureAttr(w * pix)
    cam.CreateVerticalApertureAttr(h * pix)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 20.0))
    # camera_link (x fwd, y left, z up) -> USD camera (looks -Z, +Y up)
    rot = Gf.Matrix4d(0, -1, 0, 0,   0, 0, 1, 0,   -1, 0, 0, 0,   *DEPTH_ORIGIN_IN_LINK, 1)
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(rot)
    hfov = math.degrees(2 * math.atan(w / 2 / fx))
    print(f"[d455] depth camera {w}x{h}, fx={fx:.2f} px, HFOV {hfov:.1f} deg -> {cam.GetPath()}")
    return cam.GetPath().pathString, (color.GetPath().pathString if color else None), (w, h)


def build_graph(depth_cam, color_cam, depth_res):
    keys = og.Controller.Keys
    nodes = [("Tick", "omni.graph.action.OnPlaybackTick"),
             ("Context", "isaacsim.ros2.bridge.ROS2Context"),
             ("DepthRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
             ("Depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
             ("Points", "isaacsim.ros2.bridge.ROS2CameraHelper"),
             ("DepthInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper")]
    values = [("DepthRP.inputs:cameraPrim", [Sdf.Path(depth_cam)]),
              ("DepthRP.inputs:width", depth_res[0]), ("DepthRP.inputs:height", depth_res[1]),
              ("Depth.inputs:type", "depth"), ("Depth.inputs:topicName", "depth/image_rect_raw"),
              ("Points.inputs:type", "depth_pcl"), ("Points.inputs:topicName", "depth/color/points"),
              ("DepthInfo.inputs:topicName", "depth/camera_info")]
    edges = [("Tick.outputs:tick", "DepthRP.inputs:execIn")]
    for n in ("Depth", "Points", "DepthInfo"):
        values += [(f"{n}.inputs:nodeNamespace", NS), (f"{n}.inputs:frameId", DEPTH_FRAME), (f"{n}.inputs:queueSize", 1)]
        edges += [("DepthRP.outputs:execOut", f"{n}.inputs:execIn"),
                  ("DepthRP.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
                  ("Context.outputs:context", f"{n}.inputs:context")]
    if color_cam:
        nodes += [("ColorRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"), ("Color", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                  ("ColorInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                  ("AlignedDepth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                  ("AlignedInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper")]
        # depth rendered from the colour camera itself = depth aligned to colour, pixel for pixel
        values += [("ColorRP.inputs:cameraPrim", [Sdf.Path(color_cam)]),
                   ("ColorRP.inputs:width", COLOR_RES[0]), ("ColorRP.inputs:height", COLOR_RES[1]),
                   ("Color.inputs:type", "rgb"), ("Color.inputs:topicName", "color/image_raw"),
                   ("ColorInfo.inputs:topicName", "color/camera_info"),
                   ("AlignedDepth.inputs:type", "depth"), ("AlignedDepth.inputs:topicName", "aligned_depth_to_color/image_raw"),
                   ("AlignedInfo.inputs:topicName", "aligned_depth_to_color/camera_info")]
        edges += [("Tick.outputs:tick", "ColorRP.inputs:execIn")]
        for n in ("Color", "ColorInfo", "AlignedDepth", "AlignedInfo"):
            values += [(f"{n}.inputs:nodeNamespace", NS), (f"{n}.inputs:frameId", COLOR_FRAME), (f"{n}.inputs:queueSize", 1)]
            edges += [("ColorRP.outputs:execOut", f"{n}.inputs:execIn"),
                      ("ColorRP.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
                      ("Context.outputs:context", f"{n}.inputs:context")]
    og.Controller.edit({"graph_path": GRAPH, "evaluator_name": "execution"},
                       {keys.CREATE_NODES: nodes, keys.SET_VALUES: values, keys.CONNECT: edges})


def report_mount(stage, depth_cam):
    """ROS camera_link pose in base_link = shared/d455_model.py MOUNT_XYZ / MOUNT_RPY (depth origin, not glass)."""
    cam_m = UsdGeom.Xformable(stage.GetPrimAtPath(depth_cam)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    base_m = UsdGeom.Xformable(stage.GetPrimAtPath(PARENT_LINK)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = (cam_m * base_m.GetInverse()).ExtractTranslation()
    print(f"[d455] ROS camera_link (depth origin) in base_link: xyz=({t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}) m, "
          f"rpy=({math.radians(args.roll_deg):.4f}, {math.radians(args.pitch_deg):.4f}, {math.radians(FORWARD_YAW_DEG):.4f}) rad")


def save_color_extrinsics(stage, color_cam):
    """camera_link -> camera_color_optical_frame of the SIM colour camera -> config/sim_color_extrinsics.json
    (ros2/d455.launch.py publishes it as a static TF when the real driver is not running)."""
    if not color_cam:
        return
    t0 = Usd.TimeCode.Default()
    mount_m = UsdGeom.Xformable(stage.GetPrimAtPath(MOUNT)).ComputeLocalToWorldTransform(t0)
    m = (UsdGeom.Xformable(stage.GetPrimAtPath(color_cam)).ComputeLocalToWorldTransform(t0) * mount_m.GetInverse()).RemoveScaleShear()
    r = m.ExtractRotationMatrix()
    opt = Gf.Matrix3d(*r.GetRow(0), *(-r.GetRow(1)), *(-r.GetRow(2)))   # optical: x right, y down, z forward
    q = opt.ExtractRotation().GetQuat()
    t = m.ExtractTranslation() - Gf.Vec3d(*DEPTH_ORIGIN_IN_LINK)
    ext = {"xyz": [round(v, 5) for v in t], "quat_xyzw": [round(v, 6) for v in (*q.GetImaginary(), q.GetReal())]}
    (ROOT / "config" / "sim_color_extrinsics.json").write_text(json.dumps(ext, indent=2) + "\n")
    print(f"[d455] camera_link -> {COLOR_FRAME}: {ext} -> config/sim_color_extrinsics.json")


def ensure_floor_and_light(stage):
    """The source file has no floor and only a distant light: add a floor at z = 0 and a dome light if missing."""
    from pxr import UsdLux

    if not stage.GetPrimAtPath("/World/GroundPlane").IsValid():
        from isaacsim.core.api.objects import GroundPlane

        GroundPlane("/World/GroundPlane", z_position=0.0)
    if not any(p.IsA(UsdLux.DomeLight) for p in stage.Traverse()):
        UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)


# =====================================================================================================================
# 2. test table + egg (--test-egg, also used by --twin)
# =====================================================================================================================
def material(stage, name, rgb, roughness):
    """UsdPreviewSurface (displayColor alone renders washed-out white under the dome light)."""
    mat = UsdShade.Material.Define(stage, f"/World/TestLooks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/TestLooks/{name}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def xform(prim, pos, rpy=(0, 0, 0), scale=(1, 1, 1)):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*rpy))
    xf.AddScaleOp().Set(Gf.Vec3f(*scale))


def egg_mesh_points(rings=24, segs=32, asym=0.12):
    """Egg shape (blunt end +Z), exactly EGG_LENGTH long and EGG_WIDTH wide."""
    pts = []
    for i in range(rings + 1):
        t = math.pi * i / rings
        z = 0.5 * EGG_LENGTH * math.cos(t)
        r = 0.5 * EGG_WIDTH * math.sin(t) * (1 + asym * math.cos(t)) / (1 + asym * 0.35)
        pts += [Gf.Vec3f(r * math.cos(2 * math.pi * j / segs), r * math.sin(2 * math.pi * j / segs), z) for j in range(segs)]
    k = EGG_WIDTH / (2 * max(math.hypot(p[0], p[1]) for p in pts))     # the profile peaks below D/2: rescale
    pts = [Gf.Vec3f(p[0] * k, p[1] * k, p[2]) for p in pts]
    idx, cnt = [], []
    for i in range(rings):
        for j in range(segs):
            a, b = i * segs + j, i * segs + (j + 1) % segs
            idx += [a, a + segs, b + segs, b]
            cnt.append(4)
    return pts, idx, cnt


def add_test_scene(stage):
    UsdGeom.Xform.Define(stage, "/World/TestTable")
    top = UsdGeom.Cube.Define(stage, "/World/TestTable/Top")
    top.CreateSizeAttr(1.0)
    top.CreateDisplayColorAttr([Gf.Vec3f(*TABLE_COLOR)])
    xform(top.GetPrim(), (TABLE_CENTER_X, TABLE_NEAR_Y - TABLE_DEPTH / 2, TABLE_TOP - TABLE_THICKNESS / 2),
          scale=(TABLE_WIDTH, TABLE_DEPTH, TABLE_THICKNESS))
    UsdShade.MaterialBindingAPI.Apply(top.GetPrim()).Bind(material(stage, "DarkMat", TABLE_COLOR, 0.8))
    leg = UsdGeom.Cube.Define(stage, "/World/TestTable/Leg")
    leg.CreateSizeAttr(1.0)
    leg_h = TABLE_TOP - TABLE_THICKNESS
    xform(leg.GetPrim(), (TABLE_CENTER_X, TABLE_NEAR_Y - TABLE_DEPTH / 2, leg_h / 2), scale=(0.06, 0.06, leg_h))

    pts, idx, cnt = egg_mesh_points()
    egg = UsdGeom.Mesh.Define(stage, "/World/TestEgg")
    egg.CreatePointsAttr(pts)
    egg.CreateFaceVertexCountsAttr(cnt)
    egg.CreateFaceVertexIndicesAttr(idx)
    egg.CreateSubdivisionSchemeAttr("none")
    egg.CreateDisplayColorAttr([Gf.Vec3f(*EGG_COLOR)])
    UsdShade.MaterialBindingAPI.Apply(egg.GetPrim()).Bind(material(stage, "BrownEgg", EGG_COLOR, 0.55))
    xform(egg.GetPrim(), (EGG_X, EGG_Y, TABLE_TOP + EGG_WIDTH / 2), (90.0, 0.0, EGG_YAW_DEG))
    print(f"[test egg] table top {TABLE_TOP:.3f} m, near edge y={TABLE_NEAR_Y:.3f}, "
          f"egg {1000 * EGG_LENGTH:.0f} x {1000 * EGG_WIDTH:.0f} mm at x={EGG_X}, y={EGG_Y}")


# =====================================================================================================================
# 3. digital twin (--twin): one sim egg per real egg from /egg/points
# =====================================================================================================================
class EggTwin:
    def __init__(self, stage, real_table_z):
        import rclpy
        from geometry_msgs.msg import Pose, PoseArray

        self.rclpy, self.Pose, self.PoseArray = rclpy, Pose, PoseArray
        egg_path = "/World/TestEgg"
        if not stage.GetPrimAtPath(egg_path).IsValid():
            raise RuntimeError(f"{egg_path} missing")
        layer = stage.GetEditTarget().GetLayer()
        paths = [egg_path] + [f"/World/TwinEgg{k}" for k in range(1, TWIN_MAX_EGGS)]
        for p in paths[1:]:                                   # copies of the test egg (same mesh, size, material)
            if not stage.GetPrimAtPath(p).IsValid():
                Sdf.CopySpec(layer, Sdf.Path(egg_path), layer, Sdf.Path(p))
        self.slots = []
        for p in paths:
            prim = stage.GetPrimAtPath(p)
            op = next(o for o in UsdGeom.Xformable(prim).GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate)
            UsdGeom.Imageable(prim).MakeInvisible()
            self.slots.append({"prim": prim, "op": op, "pos": None, "last": 0.0, "visible": False})
        self.real_table_z, self.z_lying = real_table_z, TABLE_TOP + EGG_WIDTH / 2
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("egg_twin")
        # queue of 1: only the newest egg positions count (at 30 detections/s an older backlog would delay the twin)
        self.node.create_subscription(PoseArray, TWIN_TOPIC, self._on_points, 1)
        self.pub = self.node.create_publisher(PoseArray, "/twin/egg_poses", 10)
        self.src_stamp = None
        mode = f"height above the real table (z {real_table_z:.3f} m)" if real_table_z is not None else "real X, Y, Z"
        print(f"[egg twin] following {TWIN_TOPIC} -> up to {TWIN_MAX_EGGS} sim eggs ({mode})", flush=True)

    def _z(self, z):
        if self.real_table_z is None:
            return z
        return max(self.z_lying, TABLE_TOP + (z - self.real_table_z))   # height above the table, never below a lying egg

    def _on_points(self, m):
        now = time.time()
        if m.poses:
            self.src_stamp = m.header.stamp
        dx, dy = CAMERA_SLOT_XYZ[0] - REAL_CAMERA_XY[0], CAMERA_SLOT_XYZ[1] - REAL_CAMERA_XY[1]   # real -> sim
        dets = [(q.position.x + dx, q.position.y + dy, self._z(q.position.z)) for q in m.poses]
        # pair each detection with the nearest tracked egg (closest pairs first), within TWIN_MATCH_M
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
            used_d.add(i), used_s.add(j)
        for i, d in enumerate(dets):                            # new eggs -> free slots
            if i in used_d:
                continue
            free = [j for j, s in enumerate(self.slots) if j not in used_s and now - s["last"] >= TWIN_HIDE_AFTER_S]
            if not free:
                break
            self.slots[free[0]].update(pos=d, last=now)
            used_s.add(free[0])

    def update(self):
        """Once per Isaac frame: read pending ROS messages, move / show / hide the sim eggs, publish them."""
        for _ in range(5):                          # take everything waiting, not one message per Isaac frame
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
        now = time.time()
        for k, s in enumerate(self.slots):
            seen = s["pos"] is not None and now - s["last"] < TWIN_HIDE_AFTER_S
            if seen:
                s["op"].Set(Gf.Vec3d(*s["pos"]))
            if seen != s["visible"]:
                UsdGeom.Imageable(s["prim"]).MakeVisible() if seen else UsdGeom.Imageable(s["prim"]).MakeInvisible()
                s["visible"] = seen
                n = sum(x["visible"] for x in self.slots)
                print(f"[egg twin] egg {k + 1} " + (f"seen at x={s['pos'][0]:.3f} y={s['pos'][1]:.3f} z={s['pos'][2]:.3f}"
                                                    if seen else "gone - hidden") + f"  ({n} egg(s) in view)", flush=True)
        if self.src_stamp is not None:          # the sim eggs as they are now, with the camera image time stamp
            out = self.PoseArray()
            out.header.stamp, out.header.frame_id = self.src_stamp, "base_link"
            for s in self.slots:
                if s["visible"]:
                    q = self.Pose()
                    q.position.x = s["pos"][0] - (CAMERA_SLOT_XYZ[0] - REAL_CAMERA_XY[0])   # back to the real frame
                    q.position.y = s["pos"][1] - (CAMERA_SLOT_XYZ[1] - REAL_CAMERA_XY[1])
                    q.position.z = s["pos"][2]
                    q.orientation.w = 1.0
                    out.poses.append(q)
            self.pub.publish(out)


# =====================================================================================================================
# main
# =====================================================================================================================
omni.usd.get_context().open_stage(args.src)
for _ in range(5):
    app.update()
stage = omni.usd.get_context().get_stage()
if not stage.GetPrimAtPath(PARENT_LINK).IsValid():
    raise SystemExit(f"{PARENT_LINK} not found in {args.src}")
for old in (MOUNT, GRAPH):  # re-running replaces the previous camera / graph
    if stage.GetPrimAtPath(old).IsValid():
        stage.RemovePrim(old)
ensure_floor_and_light(stage)
depth_cam, color_cam, depth_res = mount_camera(stage)
build_graph(depth_cam, color_cam, depth_res)
report_mount(stage, depth_cam)
save_color_extrinsics(stage, color_cam)
omni.usd.get_context().save_as_stage(args.out)
print(f"[d455] saved {args.out}  (source file untouched: {args.src})")

if args.run:
    import omni.timeline

    stage = omni.usd.get_context().get_stage()      # the saved stage (the old handle is stale after save_as)
    if args.test_egg or args.twin:
        add_test_scene(stage)
    twin = EggTwin(stage, None if args.twin_real_z else args.twin_real_table) if args.twin else None
    omni.timeline.get_timeline_interface().play()
    print(f"[d455] publishing on /{NS}/... - Ctrl+C or close the window to stop")
    if args.touch:                                  # the arm script, as if Run in the Script Editor
        import runpy

        for _ in range(30):                         # let the scene settle a moment first
            if twin:
                twin.update()
            app.update()
        try:
            print(f"[d455] starting the arm script {args.touch}", flush=True)
            runpy.run_path(args.touch, run_name="__main__")
        except Exception as e:                      # a broken arm script must not take the camera twin down
            print(f"[d455] the arm script failed to start: {e}", flush=True)
    while app.is_running():
        if twin:
            twin.update()
        app.update()
app.close()
