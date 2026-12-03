"""
Meshari: the index fingertip touches the egg, then the arm returns to where it was.

Normally started by the scene: ./run_robot.sh -> Meshari2arm_O6.usd -> Play (meshari2arm_brain.py runs this file).
The program is split into (all next to this file):
    touch_settings.py   every setting (speeds, table, egg, motors, hand, safe elbow range ...) - change values there
    arm_model.py        the arm + O6 hand read from the USD (kinematics, hand shapes)
    motion_planner.py   rise, path, minimum-jerk timing, finger events, table / egg checks
    egg_tracking.py     which egg is the real one, is it lying still
    touch_egg.py        this file: running it inside Isaac Sim (and the offline check)

IN ISAAC SIM (Window > Script Editor > paste > Run), with the egg scene open:
    REAL CAMERA:  cd .. && scripts/start_all.sh detect    (the repository's camera side)
                  (real D455 + egg detection + Isaac Sim with a twin egg that follows the real egg)
    test egg:     isaac/isaac_ros2.sh isaac/meshari_d455.py --run --test-egg
  1. Press Play (start_all.sh already plays).
  2. Run this script ONCE -> it keeps watching: whenever an egg has stayed still for STEADY_S seconds,
     the arm closer to the egg lifts, moves above the egg, pokes it with the index fingertip, waits HOLD_S
     seconds and returns to its start pose; RETOUCH_DELAY_S (5 s) later it looks where the egg is NOW and
     touches it again, and so on. An egg it cannot reach safely is skipped until it is moved; other eggs are
     still handled. If the egg DISAPPEARS while the arm is on its way to it, the arm stops and holds that
     pose; the next egg it sees is reached from there (if the other arm has to take it, the held arm first
     goes down to arms-down through READY).
     (CONTINUOUS = False: one egg, then the script stops.)
  3. Run again = STOP (during a motion the arm goes straight back to its start pose).
  The script does NOT block Isaac Sim (it does one step per frame).

CHECK WITHOUT ISAAC SIM (calculation only, no motion):
    python3 touch_egg.py "<robot>.usd" [x y z]

How it works:
  - The arm geometry (joints, axes, limits) is read from the USD.
  - Inverse kinematics (damped least squares) on the arm's 7 joints (Blade, Shoulder, Biceps,
    Elbow, Forearm, Wrist_lr, Wrist) puts the index fingertip on the target point; among the
    solutions, the one with the finger pointing most downward is chosen. The fingers do NOT move.
  - From arms-down (all joints 0) the arm ALWAYS rises the same way to a fixed READY pose (whole hand
    above the table at its near edge) - this part never depends on the egg. READY_MIN_MOTION: the rise
    with the least movement inside the joint limits (optimised once per arm, saved in ready_cache.json).
    Only then: READY -> above the egg -> down onto the egg -> up -> READY -> the same fixed path down.
    The fingertip moves in straight lines and pokes in ALONG the finger. The whole hand (palm and every
    finger, from the USD meshes) is checked: only the last 2 cm of the index finger may touch the egg, and
    nothing may come closer than TABLE_CLEARANCE to the table. If the closer arm cannot do that, the other
    arm is tried; if neither can, the arm does not move and the console says why.
  - The angles are sent as joint drive targets (UsdPhysics.DriveAPI, in degrees).
"""
import importlib
import os
import sys
import math
import numpy as np
import time

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

# the parts of this program live next to this file: make them importable (also when Isaac runs it with runpy or it
# is pasted into the Script Editor), and reload them so a changed file is used on the next Run / Play
_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else \
    os.path.expanduser("~/Desktop/camera/Camera1/Task2/Meshari2arm")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import touch_settings  # noqa: E402
import arm_model  # noqa: E402
import motion_planner  # noqa: E402
import egg_tracking  # noqa: E402
import pick_planner  # noqa: E402
for _m in (touch_settings, arm_model, motion_planner, egg_tracking, pick_planner):
    importlib.reload(_m)
from touch_settings import *  # noqa: E402,F401,F403
from arm_model import ArmModel  # noqa: E402
from motion_planner import choose_side, home_path, plan, sample  # noqa: E402
from egg_tracking import EggTracker, SteadyEgg  # noqa: E402
from pick_planner import plan_pick, plan_pick_centred, plan_pick_new  # noqa: E402

GRASP_EGG = "/World/GraspEgg"   # ARM_TASK "pick": the virtual, physical egg the hand picks up


# ===================================================== offline check =====================================================
def offline(usd, egg):
    stage = Usd.Stage.Open(usd)
    side = choose_side(stage, egg)
    m = ArmModel(stage, side)
    q0 = np.zeros(len(ARM_JOINTS))
    tip0, d0 = m.tip(q0)
    print(f"{side} arm; kinematics check (should be ~0): {1000 * m.rest_error:.2f} mm")
    print(f"fingertip at start: {np.round(tip0, 3)}, direction {np.round(d0, 2)}")
    path, worst = plan(m, q0, egg)
    q_touch = max(path, key=lambda tq: -np.linalg.norm(m.tip(tq[1])[0] - (np.array(egg) + [0, 0, TOUCH_ABOVE_CENTER])))[1]
    tip, d = m.tip(q_touch)
    print(f"egg {egg} -> fingertip at touch {np.round(tip, 4)}, direction {np.round(d, 2)}")
    print("angles at touch (degrees):", {n: round(math.degrees(a), 1) for n, a in zip(m.names, q_touch)})
    print(f"largest path error {1000 * worst:.1f} mm, duration {path[-1][0]:.1f} s, {len(path)} points")


# ===================================================== Isaac Sim =====================================================
def isaac_main():
    import builtins

    import omni.kit.app
    import omni.timeline
    import omni.usd

    import functools
    print = functools.partial(builtins.print, flush=True)   # noqa: A001 - messages reach the Isaac log at once

    KEY = "_meshari_touch_egg"
    run = getattr(builtins, KEY, None)
    if run is not None:                      # second Run = stop, arm back to its start pose
        run["stop"]()
        return

    stage = omni.usd.get_context().get_stage()
    timeline = omni.timeline.get_timeline_interface()
    st = {"phase": "egg", "t": 0.0, "egg": None, "node": None, "wait": 0.0, "job": None, "jobs": [], "held": None,
          "lost": 0.0}
    def setup_finger_pads():
        """ARM_TASK "pick": rubber pads on the thumb / index segments of both hands (friction + torsional patch). Done
        once at the start - set later (with the first egg) PhysX was not using them yet for the first grasp."""
        from pxr import UsdShade
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            # rubber pads: thumb and index segments of both hands
            pad = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/FingerPad")
            fm = UsdPhysics.MaterialAPI.Apply(pad.GetPrim())
            fm.CreateStaticFrictionAttr().Set(FINGER_PAD_FRICTION[0])
            fm.CreateDynamicFrictionAttr().Set(FINGER_PAD_FRICTION[1])
            fm.CreateRestitutionAttr().Set(0.0)
            for hp in ("/World/Sim/Right_O6/rh", "/World/Sim/Left_O6/lh"):
                for seg in ("index_distal", "index_proximal", "thumb_distal", "thumb_metacarpals"):
                    fp = stage.GetPrimAtPath(f"{hp}_{seg}")
                    if fp:
                        UsdShade.MaterialBindingAPI.Apply(fp).Bind(pad, UsdShade.Tokens.strongerThanDescendants,
                                                                  "physics")
                        for cp in Usd.PrimRange(fp):
                            if cp.HasAPI(UsdPhysics.CollisionAPI):
                                cp.AddAppliedSchema("PhysxCollisionAPI")
                                cp.CreateAttribute("physxCollision:torsionalPatchRadius",
                                                   Sdf.ValueTypeNames.Float).Set(GRIP_PATCH_RADIUS)

    steady = SteadyEgg()
    print(f"[touch egg] waiting for an egg that stays still for {STEADY_S:.1f} s "
          f"({'scene egg / real-camera twin egg' if EGG_SOURCE != 'topic' else EGG_TOPIC}) ...")

    def eggs_from_prims():
        cache, out = UsdGeom.XformCache(), []
        for p in EGG_PRIMS:
            prim = stage.GetPrimAtPath(p)
            if prim.IsValid() and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                out.append(np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation()))
        return out

    handled = []          # [position, last time seen] of eggs already touched or refused

    tracker = EggTracker()

    def pick_egg(eggs, now):
        """The steadiest egg seen now (detected the largest share of the last STABILITY_WINDOW_S) that was not
        refused yet; eggs seen less than MIN_STABILITY of the time (now detected, now not) are not chosen."""
        for h in handled:
            if any(np.linalg.norm(e - h[0]) < HANDLED_RADIUS for e in eggs):
                h[1] = now
        handled[:] = [h for h in handled if now - h[1] < HANDLED_FORGET_S]   # removed / moved away -> forget
        cands = tracker.candidates()
        for pos, stab, score, tr in cands:          # the egg already touched (remembered) comes first
            if tr["touched"] and stab >= MIN_STABILITY and (score is None or score >= MIN_AVG_SCORE_TOUCHED) \
                    and not any(np.linalg.norm(pos - h[0]) < HANDLED_RADIUS for h in handled):
                st["chosen_stability"], st["chosen_score"], st["chosen_remembered"] = stab, score, True
                return pos
        st["chosen_remembered"] = False
        steady_scores = [(c[2], id(c[3])) for c in cands if c[1] >= MIN_STABILITY and c[2] is not None]
        for pos, stab, score, tr in cands:
            if stab < MIN_STABILITY:
                continue
            if score is not None and score < MIN_AVG_SCORE:
                # not sure enough on its own - but it may be clearly ahead of the other eggs in view
                others = [sc for sc, i in steady_scores if i != id(tr)]
                if not (others and score >= MIN_AVG_SCORE_LEADER and score - max(others) >= LEAD_MARGIN):
                    continue
            if not any(np.linalg.norm(pos - h[0]) < HANDLED_RADIUS for h in handled):
                st["chosen_stability"], st["chosen_score"] = stab, score
                return pos
        return None

    def start_scores():
        """Scene mode with the real camera: listen to egg_xyz.py's eggs + detection scores (if ROS is there)."""
        try:
            import rclpy
            from geometry_msgs.msg import PoseArray
            from std_msgs.msg import Float32MultiArray
        except ImportError:
            return
        if not rclpy.ok():
            rclpy.init()
        st["node"] = rclpy.create_node("touch_egg")
        st["scored"], st["pending"] = [], None

        def on_scores(m):
            st["pending"] = list(m.data)

        def on_points(m):
            sc = st["pending"]
            if sc is not None and len(sc) == len(m.poses):
                st["scored"] = [(np.array([q.position.x + REAL_TO_SIM_XY[0], q.position.y + REAL_TO_SIM_XY[1]]), v)
                                for q, v in zip(m.poses, sc)]
                st["scored_at"] = st.get("clock", 0.0)
        st["node"].create_subscription(Float32MultiArray, SCORES_TOPICS[1], on_scores, 1)
        st["node"].create_subscription(PoseArray, SCORES_TOPICS[0], on_points, 1)

    def spin_ros():
        if st["node"] is not None:
            import rclpy
            for _ in range(5):
                rclpy.spin_once(st["node"], timeout_sec=0.0)

    def scores_for(eggs):
        """Detection score of each sim egg: the real detection at the same place (None if unknown)."""
        if not st.get("scored") or st.get("clock", 0.0) - st.get("scored_at", -9.0) > 1.0:
            return None
        out = []
        for e in eggs:
            d = [(np.linalg.norm(e[:2] - xy), v) for xy, v in st["scored"]]
            near = min(d, key=lambda t: t[0], default=None)
            out.append(near[1] if near is not None and near[0] < SCORE_MATCH_M else None)
        return out

    if EGG_SOURCE != "topic":
        start_scores()
    if EGG_SOURCE == "topic":
        import rclpy
        from geometry_msgs.msg import PointStamped

        if not rclpy.ok():
            rclpy.init()
        st["node"] = rclpy.create_node("touch_egg")

        def on_point(m):
            st["egg"] = (m.point.x, m.point.y, m.point.z)
        st["node"].create_subscription(PointStamped, EGG_TOPIC, on_point, 1)
        print(f"[touch egg] waiting for the egg position on {EGG_TOPIC} ...")

    mass_cache = {}        # side -> {body path: (mass, centre of mass in the body frame)} as PhysX simulates them

    def mass_props(model):
        """the masses PhysX really uses (some parts of the robot file have mass 0 -> PhysX computes them)"""
        if model.side in mass_cache:
            return mass_cache[model.side]
        props = {}
        try:
            from pxr import PhysicsSchemaTools, UsdUtils
            from omni.physx import get_physx_property_query_interface
            from omni.physx.bindings._physx import PhysxPropertyQueryMode
            sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
            for b in list(model.link_bodies()) + list(model.hand_bodies):
                def rb(info, b=b):
                    props[b] = (float(info.mass), np.array(info.center_of_mass, dtype=float))
                get_physx_property_query_interface().query_prim(
                    stage_id=sid, prim_id=PhysicsSchemaTools.sdfPathToInt(b),
                    query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS, timeout_ms=2000, rigid_body_fn=rb)
        except Exception as e:                         # no property query: no gravity feed-forward
            print(f"[touch egg] masses not available ({e}) - no gravity feed-forward")
        mass_cache[model.side] = props
        if props:
            print(f"[touch egg] {model.side} arm: gravity feed-forward on, {sum(m for m, _ in props.values()):.2f} kg moved")
        return props

    def set_q(model, q, qd=None, extra=()):
        """Joint drive targets: angle (deg) and - with FEEDFORWARD_VELOCITY - the speed the joint should have now
        (deg/s), so the drive's damping does not hold the joint back (without it every joint lags by
        speed x DAMPING / STIFFNESS = speed x 0.05 s). qd None = standing still (target speed 0).
        GRAVITY_FEEDFORWARD: the angle gets + gravity torque / kp, which in the motor's PD law is the same as a torque
        feed-forward (MIT mode t_ff) - the arm no longer sags under its own weight (+ a held egg: extra)."""
        off = np.zeros(len(q))
        if GRAVITY_FEEDFORWARD:
            props = mass_props(model)
            if props:
                f = fingers.get(model.side)
                tau = model.gravity_torques(q, props, f["shape"] if f else "open", extra)
                for k, n in enumerate(ARM_JOINTS):
                    mot = ROBSTRIDE.get(JOINT_MOTOR.get(n, ""))
                    if mot:
                        off[k] = -tau[k] / mot["kp"]
        for k, (prim, a) in enumerate(zip(model.drives, q)):
            d = UsdPhysics.DriveAPI(prim, "angular")
            d.GetTargetPositionAttr().Set(float(math.degrees(a + off[k])))
            v = float(math.degrees(qd[k])) if (FEEDFORWARD_VELOCITY and qd is not None) else 0.0
            d.CreateTargetVelocityAttr().Set(v)

    fingers = {}           # side -> {"model", "cur": {motor: deg}, "goal": {motor: deg}, "shape"}

    def finger_goal(model, shape):
        """Send the O6 hand of this arm towards a hand shape; it gets there at FINGER_SPEED_DEG (fingers_step)."""
        if not model.finger_motors:
            return
        f = fingers.setdefault(model.side, {"cur": None})
        f["model"], f["shape"] = model, shape
        if f["cur"] is None:                       # start from where the drives are now
            f["cur"] = {m: float(UsdPhysics.DriveAPI(p, "angular").GetTargetPositionAttr().Get() or 0.0)
                        for m, (p, _) in model.finger_motors.items()}
        f["goal"] = {m: HAND_SHAPES[shape].get(m, 0) / 100.0 * closed for m, (_, closed) in model.finger_motors.items()}
        # all fingers arrive together (timed move, as the SCS0009 can do): the longest move goes at FINGER_SPEED_DEG,
        # the others slower - so the index does not reach the egg first and push it away before the thumb is there.
        # For the squeeze the timing is to the contact pose ("pinch"); past it the servos just press
        to = f["goal"]
        if shape == "squeeze":                     # closing on the egg: both pads must TOUCH it together (at "pinch")
            to = {m: HAND_SHAPES["pinch"].get(m, 0) / 100.0 * closed for m, (_, closed) in model.finger_motors.items()}
        dist = {m: abs(to[m] - f["cur"][m]) for m in f["goal"]}
        far = max(dist.values()) if dist else 0.0
        f["speed"] = {m: FINGER_SPEED_DEG * (dist[m] / far if far > 1e-6 and FINGER_SYNC else 1.0) for m in dist}

    def fingers_step(dt):
        for f in fingers.values():
            for m, (p, _) in f["model"].finger_motors.items():
                step = f.get("speed", {}).get(m, FINGER_SPEED_DEG) * dt
                d = f["goal"][m] - f["cur"][m]
                if abs(d) > 1e-6:
                    f["cur"][m] += max(-step, min(step, d))
                    UsdPhysics.DriveAPI(p, "angular").GetTargetPositionAttr().Set(float(f["cur"][m]))

    def hand_shape(side):
        return fingers.get(side, {}).get("shape", "open")

    def finish(msg):
        st["sub"].unsubscribe()
        if st["node"] is not None:
            st["node"].destroy_node()
        setattr(builtins, KEY, None)
        print(f"[touch egg] {msg}")

    def stop():
        job = st.get("job")
        if job is not None:
            set_q(job["model"], job["q_start"])
            if CONTROL_HAND:
                for m, (p, _) in job["model"].finger_motors.items():
                    UsdPhysics.DriveAPI(p, "angular").GetTargetPositionAttr().Set(0.0)
            finish("stopped - the arm went back to its start pose")
        elif st.get("held") is not None:
            finish("stopped - the arm stays where it was held")
        else:
            finish("stopped")

    def current_eggs():
        if EGG_SOURCE == "topic":
            return [np.array(st["egg"])] if st["egg"] is not None else []
        return eggs_from_prims()

    def drive_angles(model):
        q = [math.radians(UsdPhysics.DriveAPI(prim, "angular").GetTargetPositionAttr().Get() or 0.0)
             for prim in model.drives]
        return np.clip(np.array(q), model.lo, model.hi)

    def make_plan(model, q_start, egg, info, hand_now, quick=False):
        """the touch (ARM_TASK "touch") or the pick-up ("pick"); for the pick the virtual egg lies on the table"""
        if ARM_TASK == "pick":
            egg = np.array([egg[0], egg[1], TABLE_TOP + EGG_REST_CENTRE_Z])
            lying = grasp_egg_lying(egg)
            if lying is not None:                    # the virtual egg already lies there: pick it where and as it lies
                pos, axis = lying
                print(f"[touch egg] the egg lies at x={pos[0]:.3f} y={pos[1]:.3f}, long axis at "
                      f"{math.degrees(math.atan2(axis[1], axis[0])) % 180:.0f} deg - picking it as it lies")
                try:
                    return plan_pick(model, q_start, np.array([pos[0], pos[1], egg[2]]), info=info, hand_now=hand_now,
                                     quick=quick, egg_axis=axis)
                except RuntimeError as e:            # cannot from here: put it where the camera sees it (below)
                    print(f"[touch egg] cannot pick the egg as it lies ({e}) - it is put where the camera sees it")
            if quick:                                # re-plan on the move: fast (no direction probes)
                return plan_pick_new(model, q_start, egg, info=info, hand_now=hand_now)
            return plan_pick_centred(model, q_start, egg, info=info, hand_now=hand_now, quick=quick)
        return plan(model, q_start, egg, info=info, hand_now=hand_now, quick=quick)

    def place_grasp_egg(egg, yaw, egg_at=None):
        """ARM_TASK "pick": a real (physical) egg where the camera sees the egg, lying on the table, its long axis
        across the pinch. The table gets a collider so the egg can lie on it. (Session layer: the file is not changed.)"""
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for tp in ("/World/TestTable/Top", "/World/TestTable/Leg"):
                tprim = stage.GetPrimAtPath(tp)
                if tprim and not tprim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI.Apply(tprim)
            prim = stage.GetPrimAtPath(GRASP_EGG)
            if not prim:
                src = UsdGeom.Mesh(stage.GetPrimAtPath("/World/TestEgg"))
                mesh = UsdGeom.Mesh.Define(stage, GRASP_EGG)
                for a in ("points", "faceVertexCounts", "faceVertexIndices", "subdivisionScheme"):
                    mesh.GetPrim().CreateAttribute(a, src.GetPrim().GetAttribute(a).GetTypeName()).Set(
                        src.GetPrim().GetAttribute(a).Get())
                mesh.CreateDisplayColorAttr([(0.62, 0.36, 0.22)])
                prim = mesh.GetPrim()
                rel = src.GetPrim().GetRelationship("material:binding")
                if rel and rel.GetTargets():
                    from pxr import UsdShade
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath(rel.GetTargets()[0])))
                UsdPhysics.RigidBodyAPI.Apply(prim)
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("convexHull")
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(EGG_MASS)
                from pxr import UsdShade
                mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/EggShell")
                pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                pm.CreateStaticFrictionAttr().Set(EGG_FRICTION[0])
                pm.CreateDynamicFrictionAttr().Set(EGG_FRICTION[1])
                pm.CreateRestitutionAttr().Set(0.05)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
                prim.AddAppliedSchema("PhysxCollisionAPI")   # without it PhysX ignores the patch radius below
                prim.CreateAttribute("physxCollision:torsionalPatchRadius", Sdf.ValueTypeNames.Float).Set(GRIP_PATCH_RADIUS)
                prim.CreateAttribute("physxCollision:minTorsionalPatchRadius", Sdf.ValueTypeNames.Float).Set(
                    GRIP_PATCH_RADIUS)
            if egg_at is not None:
                egg = egg_at                         # planned at the egg as it lies: it must stay exactly there
            # already lying there (e.g. put back by the hand)? then leave it - moving it would look like a jump
            import omni.physx
            tr = omni.physx.get_physx_interface().get_rigidbody_transformation(GRASP_EGG)
            if tr.get("ret_val"):
                p_now = np.array(tr["position"])
                x, y, z, w = tr["rotation"]
                ax_now = np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])   # its local z
                d_yaw = abs(math.atan2(ax_now[1], ax_now[0]) - yaw) % math.pi
                d_yaw = min(d_yaw, math.pi - d_yaw)                    # an egg end-for-end is the same for the pinch
                if np.linalg.norm(p_now[:2] - np.array(egg[:2])) < 0.010 and d_yaw < math.radians(15) and \
                        abs(ax_now[2]) < 0.3:
                    return
            # lying egg: local z (its 57 mm length) along yaw, local y up
            zx, zy = math.cos(yaw), math.sin(yaw)
            from pxr import Gf
            M = Gf.Matrix4d(-zy, zx, 0, 0, 0, 0, 1, 0, zx, zy, 0, 0, egg[0], egg[1], TABLE_TOP + EGG_HALF_HEIGHT + 0.001, 1)
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(M)
            rb = UsdPhysics.RigidBodyAPI(prim)
            rb.CreateVelocityAttr().Set((0.0, 0.0, 0.0))
            rb.CreateAngularVelocityAttr().Set((0.0, 0.0, 0.0))

    def grasp_egg_lying(egg):
        """(position, horizontal long axis) of the virtual egg if it lies on the table within PICK_REUSE_RADIUS of
        `egg`, else None"""
        if not stage.GetPrimAtPath(GRASP_EGG):
            return None
        import omni.physx
        tr = omni.physx.get_physx_interface().get_rigidbody_transformation(GRASP_EGG)
        if not tr.get("ret_val"):
            return None
        p = np.array(tr["position"])
        x, y, z, w = tr["rotation"]
        ax = np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 0.0])          # its long axis (local z), flattened
        if np.linalg.norm(p[:2] - np.array(egg[:2])) > PICK_REUSE_RADIUS or abs(p[2] - egg[2]) > 0.01 or \
                np.linalg.norm(ax) < 0.8:
            return None
        return p, ax / np.linalg.norm(ax)

    def grasp_egg_height():
        import omni.physx
        return float(omni.physx.get_physx_interface().get_rigidbody_transformation(GRASP_EGG)["position"][2]) - \
            (TABLE_TOP + EGG_HALF_HEIGHT)

    def setup_drives(model):
        """RobStride gains on the arm joints, SCS0009 torque / speed on the finger servos"""
        for n, prim in zip(ARM_JOINTS, model.drives):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            mot = ROBSTRIDE.get(JOINT_MOTOR.get(n, ""))
            if mot is None:
                drive.CreateStiffnessAttr().Set(STIFFNESS)
                drive.CreateDampingAttr().Set(DAMPING)
                continue
            deg = math.pi / 180.0                                # USD drives work per degree
            drive.CreateStiffnessAttr().Set(mot["kp"] * deg)
            drive.CreateDampingAttr().Set(mot["kd"] * deg)
            drive.CreateMaxForceAttr().Set(mot["peak"])
            prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(mot["speed"])
        for _, (fprim, _) in model.finger_motors.items():   # the finger servos through their transmission
            UsdPhysics.DriveAPI(fprim, "angular").CreateMaxForceAttr().Set(FINGER_MAX_TORQUE)
            fprim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(
                SCS0009_SPEED_DEG / FINGER_TRANSMISSION)

    def start_job(job):
        setup_drives(job["model"])
        st["no_retarget"] = None
        job["t"] = 0.0
        job["ev_i"] = 0
        st.update(job=job, phase="move", lost=0.0)


    # set the drives and finger pads ONCE at the start: changed later (with the first job) PhysX did not use them
    # yet for the first grasp - the right hand's first pick slipped every time
    for _side in ("Right", "Left"):
        try:
            setup_drives(ArmModel(stage, _side))
        except Exception as e:                       # noqa: BLE001 - a scene with one arm only
            print(f"[touch egg] {_side} arm drives not set at start ({e})")
    if ARM_TASK == "pick":
        setup_finger_pads()

    def start_motion(egg):
        held = st.get("held")                           # an arm stopped mid-way because its egg disappeared
        first = choose_side(stage, egg)                 # the closer arm first; the other one if it cannot do it cleanly
        sides = [first] if ARM in ("Right", "Left") else [first, "Left" if first == "Right" else "Right"]
        if held is not None and ARM not in ("Right", "Left"):
            sides = [held["model"].side] + [s for s in sides if s != held["model"].side]   # held arm: already up
        errors = []
        for side in sides:
            model = ArmModel(stage, side)
            q_start = drive_angles(model)
            info = {}
            try:
                path, worst = make_plan(model, q_start, egg, info, hand_shape(side))
                break
            except RuntimeError as e:
                errors.append(f"{side} arm: {e}")
        else:
            raise RuntimeError(" | ".join(errors))
        if errors:
            print(f"[touch egg] {errors[0]} -> using the {side} arm")
        jobs = []
        if held is not None and held["model"].side != side:      # the other arm goes: the held one goes home first
            hm = held["model"]
            hinfo = {}
            jobs.append({"model": hm, "q_start": held["q"], "egg": None,
                         "path": home_path(hm, held["q"], egg, info=hinfo, hand_now=hand_shape(hm.side)),
                         "hand": hinfo.get("hand", [])})
            print(f"[touch egg] the held {hm.side} arm goes down first")
        jobs.append({"model": model, "q_start": q_start, "path": path, "egg": np.array(egg),
                     "touch_end": info["touch_end"], "t_near": info.get("t_near", info["touch_end"]),
                     "hand": info.get("hand", []), "info": info})
        if ARM_TASK == "pick":
            print(f"[touch egg] the pinch will close along {math.degrees(info['egg_yaw']) % 180:.0f} deg")
            place_grasp_egg(egg, info["egg_yaw"], info.get("egg_at"))
        st["held"] = None
        tracker.remember(np.array(egg))                 # from now on THIS is the egg (followed even if its score dips)
        st["jobs"] = jobs[1:]
        start_job(jobs[0])
        print(f"[touch egg] egg x={egg[0]:.3f} y={egg[1]:.3f} z={egg[2]:.3f} -> {side} arm, "
              f"{path[-1][0]:.1f} s (max path error {1000 * worst:.0f} mm)"
              + (" - starting from the held pose" if held is not None and held["model"].side == side else ""))

    def retarget(job, q_now, new_egg):
        """The egg moved while the arm is on its way: plan from where the arm is now to the new spot and go on at
        once (no stop; the hand keeps its shape - an index that is already out stays out). False if it cannot."""
        model = job["model"]
        info = {}
        t0 = time.perf_counter()
        try:
            path, worst = make_plan(model, np.array(q_now), new_egg, info, hand_shape(model.side), quick=True)
        except RuntimeError as e:
            print(f"[touch egg] the egg moved to x={new_egg[0]:.3f} y={new_egg[1]:.3f} - cannot reach it from here: {e}")
            return False
        new = {"model": model, "q_start": job["q_start"], "path": path, "egg": np.array(new_egg),
               "touch_end": info["touch_end"], "t_near": info.get("t_near", info["touch_end"]),
               "hand": info.get("hand", []), "info": info}
        if ARM_TASK == "pick":
            place_grasp_egg(new_egg, info["egg_yaw"], info.get("egg_at"))
        tracker.remember(np.array(new_egg))
        start_job(new)
        print(f"[touch egg] the egg moved {1000 * np.linalg.norm(new_egg[:2] - job['egg'][:2]):.0f} mm - the arm goes "
              f"to x={new_egg[0]:.3f} y={new_egg[1]:.3f} from where it is ({path[-1][0]:.1f} s; planned in {1000 * (time.perf_counter() - t0):.0f} ms)")
        return True

    def on_update(event):
        try:
            if omni.usd.get_context().get_stage() is not stage:   # the scene was closed / another one opened
                finish("the scene was closed - the arm script stops")
                return
            if not timeline.is_playing():
                return
            dt = event.payload.get("dt", 1.0 / 60.0)
            st["clock"] = st.get("clock", 0.0) + dt
            fingers_step(dt)                                     # the O6 fingers move towards their goal
            spin_ros()
            eggs_now = current_eggs()
            tracker.update(eggs_now, dt, scores_for(eggs_now))   # how steadily / surely every egg is detected
            if st["phase"] == "egg":
                eggs = current_eggs()
                st["wait"] += dt
                locked = steady.update(pick_egg(eggs, st["clock"]), dt)
                if locked is None:
                    if not CONTINUOUS and st["wait"] > WAIT_FOR_EGG_S:
                        finish(f"no steady egg seen by the camera in {WAIT_FOR_EGG_S:.0f} s - stopped")
                    return
                fmt = lambda stab, sc: f"seen {100 * stab:.0f}%" + (f", score {sc:.2f}" if sc is not None else "")
                others = [fmt(c[1], c[2]) for c in tracker.candidates() if np.linalg.norm(c[0] - locked) > TRACK_RADIUS]
                print(f"[touch egg] the camera egg has been still for {STEADY_S:.1f} s - position locked "
                      + ("- the SAME egg as before " if st.get("chosen_remembered") else "")
                      + f"({fmt(st.get('chosen_stability', 1.0), st.get('chosen_score'))} over the last "
                      f"{STABILITY_WINDOW_S:.0f} s" + (f"; other eggs in view: {'; '.join(others)}" if others else "") + ")")
                try:
                    start_motion(locked)
                except RuntimeError as e:          # this egg cannot be touched safely: skip it, keep the others
                    handled.append([np.array(locked), st["clock"]])
                    print(f"[touch egg] NOT touching the egg at x={locked[0]:.3f} y={locked[1]:.3f}: {e}")
                    if not CONTINUOUS:
                        finish("stopped")
                    else:
                        steady.__init__()
                        print("[touch egg] waiting for another egg (or move this one) ...")
                return
            if st["phase"] == "pause":                   # arm is back: wait, then look for the egg again
                st["t"] += dt
                moved = steady.update(pick_egg(current_eggs(), st["clock"]), dt)
                if moved is not None and np.linalg.norm(np.array(moved) - st["last_egg"]) > HANDLED_RADIUS:
                    print("[touch egg] the egg was moved to a new place - going there now")
                    try:
                        start_motion(moved)
                    except RuntimeError as e:
                        handled.append([np.array(moved), st["clock"]])
                        print(f"[touch egg] NOT touching the egg at x={moved[0]:.3f} y={moved[1]:.3f}: {e}")
                        steady.__init__()
                    return
                if st["t"] >= RETOUCH_DELAY_S:
                    st.update(phase="egg", wait=0.0)
                    steady.__init__()
                    print("[touch egg] looking for the egg again ...")
                return
            job = st["job"]
            job["t"] += dt
            q = sample(job["path"], job["t"])
            h = 0.02                                         # planned joint speed now (central difference)
            qd = (sample(job["path"], job["t"] + h) - sample(job["path"], max(0.0, job["t"] - h))) / \
                (job["t"] + h - max(0.0, job["t"] - h))
            inf = job.get("info") or {}
            held_egg = ()
            if inf.get("task") == "pick" and inf["touch_end"] <= job["t"] <= inf["release_t"]:
                held_egg = ((EGG_MASS, pick_planner.pinch_frame(job["model"], "pinch")[0]),)   # the egg in the hand
            set_q(job["model"], q, qd, held_egg)
            ev = job.get("hand", [])
            while job["ev_i"] < len(ev) and job["t"] >= ev[job["ev_i"]][0]:
                finger_goal(job["model"], ev[job["ev_i"]][1])          # fist / index opens / closes / open
                job["ev_i"] += 1
            inf = job.get("info") or {}
            if inf.get("task") == "pick" and not job.get("checked") and job["t"] >= inf["lift_check_t"]:
                job["checked"] = True                        # end of the hold in the air: is the egg really up?
                hz = grasp_egg_height()
                if hz > 0.5 * PICK_LIFT:
                    print(f"[touch egg] the egg is held {1000 * hz:.0f} mm above the table between thumb and index "
                          f"- putting it back")
                    from omni.physx import get_physx_interface   # how the egg sits in the hand (next put-down)
                    tr = get_physx_interface().get_rigidbody_transformation(GRASP_EGG)
                    e_now = np.array(tr["position"])
                    x, y, z, w = tr["rotation"]
                    e_ax = np.array([2 * (x * z + y * w), 2 * (y * z - x * w)])          # the egg's long axis (xy)
                    T = job["model"].palm(q)
                    c, ax, _ = pick_planner.pinch_frame(job["model"], "pinch")
                    p_ax = T[:3, :3] @ ax
                    side = job["model"].side
                    off_now = T[:3, :3].T @ (e_now - (T[:3, :3] @ c + T[:3, 3]))
                    old = pick_planner._IN_HAND.get(side)        # averaged over the lifts (one lift is noisy)
                    pick_planner._IN_HAND[side] = off_now if old is None else 0.5 * (old + off_now)
                    turn = (math.atan2(e_ax[1], e_ax[0]) - math.atan2(p_ax[1], p_ax[0]) + math.pi / 2) % math.pi - \
                        math.pi / 2
                    old = pick_planner._IN_HAND_YAW.get(side)
                    pick_planner._IN_HAND_YAW[side] = turn if old is None else 0.5 * (old + turn)
                    print(f"[touch egg] the egg sits {1000 * np.linalg.norm(e_now - (T[:3, :3] @ c + T[:3, 3])):.0f} mm "
                          f"from the planned pinch centre, turned {math.degrees(turn):+.0f} deg - the put-down "
                          f"corrects for that")
                else:
                    print(f"[touch egg] the egg is NOT in the hand (only {1000 * hz:.0f} mm up) - it slipped")
            # on the way TO the egg: where is it now? moved -> re-plan on the move; gone -> stop and HOLD this pose
            # (only before the hand is above the egg: from there on the hand itself hides the egg from the camera,
            # so "not seen" is expected there and the arm goes on - only an egg clearly seen elsewhere re-targets it)
            if job["egg"] is not None and job["t"] < job["touch_end"] - HOLD_S:
                fresh = st.get("scored") is not None and st.get("clock", 0.0) - st.get("scored_at", -9.0) < 0.5
                where = [np.append(xy, job["egg"][2]) for xy, _ in st["scored"]] if fresh else current_eggs()
                near = [e for e in where if np.linalg.norm(e[:2] - job["egg"][:2]) < LOST_RADIUS]
                if near:
                    st["lost"] = 0.0
                    e = min(near, key=lambda x: np.linalg.norm(x[:2] - job["egg"][:2]))
                    bad = st.get("no_retarget")                  # a spot a re-plan already failed for
                    hidden = ARM_TASK == "pick" and job["t"] >= job.get("t_near", job["touch_end"]) and \
                        np.linalg.norm(e[:2] - job["egg"][:2]) < RETARGET_HIDDEN_RADIUS
                    if hidden or (bad is not None and np.linalg.norm(e[:2] - bad[:2]) < RETARGET_RADIUS):
                        st["moved"] = None                          # (hand over the egg: the camera sees it badly)
                    elif np.linalg.norm(e[:2] - job["egg"][:2]) >= RETARGET_RADIUS:
                        mv = st.get("moved")
                        if mv is None or np.linalg.norm(e[:2] - mv[0][:2]) > STEADY_TOLERANCE:
                            st["moved"] = (np.array(e), 0.0)              # a new spot: start confirming it
                        else:
                            st["moved"] = (0.5 * (mv[0] + e), mv[1] + dt)  # same spot again (averaged: less noise)
                            if st["moved"][1] >= RETARGET_CONFIRM_S:
                                target = np.array(st["moved"][0])          # the averaged new spot
                                st["moved"] = None
                                if retarget(job, q, target):
                                    st["no_retarget"] = None
                                    return
                                st["no_retarget"] = target         # do not try it again every frame: go on
                    else:
                        st["moved"] = None
                elif job["t"] < job.get("t_near", job["touch_end"]):
                    st["lost"] += dt
                if st["lost"] >= LOST_CONFIRM_S:
                    st.update(held={"model": job["model"], "q": np.array(q)}, job=None, jobs=[], phase="egg", wait=0.0)
                    steady.__init__()
                    print(f"[touch egg] the egg disappeared - the {job['model'].side} arm stops and holds here; "
                          f"waiting for an egg ...")
                    return
            if job["t"] >= job["path"][-1][0]:
                set_q(job["model"], job["path"][-1][1])
                st["job"] = None
                if st["jobs"]:                               # next job (the touch, after the held arm went home)
                    start_job(st["jobs"].pop(0))
                    return
                if not CONTINUOUS:
                    finish("done: the finger touched the egg and the arm returned to its start pose")
                    return
                what = "the egg was picked up, held and put back" if ARM_TASK == "pick" else \
                    "the finger touched the egg"
                print(f"[touch egg] done: {what} and the arm is back - looking again in "
                      f"{RETOUCH_DELAY_S:.0f} s (run the script again to stop)")
                st.update(phase="pause", t=0.0, last_egg=np.array(job["egg"]))
                steady.__init__()
        except Exception as e:                       # never leave a broken callback running
            finish(f"ERROR: {e}")

    st["sub"] = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        on_update, name="meshari_touch_egg")
    setattr(builtins, KEY, {"stop": stop})
    if not timeline.is_playing():
        print("[touch egg] press Play - the motion starts when the simulation is playing")


try:
    import omni.kit.app  # noqa: F401
    IN_ISAAC = True
except ImportError:
    IN_ISAAC = False

if IN_ISAAC:
    isaac_main()
elif __name__ == "__main__":
    import sys

    usd_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "Meshari2arm_O6.usd")
    egg_xyz = tuple(float(v) for v in sys.argv[2:5]) if len(sys.argv) >= 5 else (0.13, -0.36, 0.975)
    offline(usd_path, egg_xyz)
