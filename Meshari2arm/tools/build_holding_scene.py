"""Builds Meshari2arm_O6_holding.usd: the robot ALREADY holds the egg between thumb and index (pinch), with physics.

  ~/isaacsim/python.sh tools/build_holding_scene.py [Right|Left]     (or any python with pxr / usd-core)

The file is a small layer on top of Meshari2arm_O6.usd (that file is not changed; it must stay next to it):
  - the egg (/World/TestEgg) becomes a real body: 62 g, convex collider, friction like an egg shell on rubber
  - the arm starts in a pose where the pinch axis is horizontal, ~17 cm above the table; the hand starts in the pinch
    (index 30 %, thumb yaw 75 %, pitch 40 % -> 57 mm between the finger pads = the egg's length) and its motors aim a
    little further closed (SQUEEZE), so they press on the egg with the servo's torque (SCS0009, set in the scene)
  - the egg is held by its two ends: its 57 mm length along the pinch axis
  - no scripts run (no arm program, no hand window), so nothing moves the arm: press Play and the egg must stay put
"""
import math
import os
import sys

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    _APP = None
except ImportError:
    from isaacsim import SimulationApp
    _APP = SimulationApp({"headless": True})
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import arm_model as am  # noqa: E402
import touch_settings as ts  # noqa: E402

SIDE = sys.argv[1] if len(sys.argv) > 1 else "Right"
BASE = os.path.join(HERE, "Meshari2arm_O6.usd")
OUT = os.path.join(HERE, "Meshari2arm_O6_holding.usd")

PINCH = {"Index": 30, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 75, "Thumb_pitch": 40}
SQUEEZE = {"Index": 42, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 75, "Thumb_pitch": 57}
EGG_MASS = 0.062            # kg (a large hen's egg)
EGG_FRICTION = (0.8, 0.6)   # static / dynamic (egg shell on rubber-like finger pads)
HOLD_HEIGHT = 0.17          # m above the table top
HOLD_Y = -0.32              # m (forward = -Y): over the table


def pads(m, shape):
    """centre between the index and thumb pads, and the pinch axis (index pad -> thumb pad), palm frame"""
    names = {b.name: b for b in m.hand_bodies}
    pre = "rh" if m.side == "Right" else "lh"
    out = []
    ts.HAND_SHAPES["_pinch"] = shape
    T = m.finger_fk("_pinch")
    for finger in ("index_distal", "thumb_distal"):
        b = names[f"{pre}_{finger}"]
        P = m.body_pts[b]
        tip = P[np.argmax(np.linalg.norm(P, axis=1))]
        pad = P[np.linalg.norm(P - tip, axis=1) < 0.012]
        out.append(((T[b][:3, :3] @ pad.T).T + T[b][:3, 3]).mean(0))
    a, b = out
    return 0.5 * (a + b), (b - a) / np.linalg.norm(b - a), float(np.linalg.norm(b - a))


def hold_pose(m, c_palm, ax_palm):
    """arm pose: pinch centre at (shoulder x, HOLD_Y, table + HOLD_HEIGHT), pinch axis horizontal, close to rest"""
    target = np.array([m.palm(np.zeros(7))[0, 3], HOLD_Y, ts.TABLE_TOP + HOLD_HEIGHT])

    def world(q):
        T = m.palm(q)
        return T[:3, :3] @ c_palm + T[:3, 3], T[:3, :3] @ ax_palm

    def cost(q):
        p, a = world(q)
        return 4 * np.linalg.norm(p - target) + 2 * abs(a[2]) + 0.05 * np.linalg.norm(q)

    rng = np.random.default_rng(0)
    best = min((np.clip(rng.uniform(m.lo, m.hi), m.lo, m.hi) for _ in range(6000)), key=cost)
    c = cost(best)
    for step in (0.2, 0.08, 0.03, 0.01):
        for _ in range(1500):
            q = np.clip(best + rng.normal(0, step, 7), m.lo, m.hi)
            cq = cost(q)
            if cq < c:
                best, c = q, cq
    return best, world(best)


def main():
    stage0 = Usd.Stage.Open(BASE)
    m = am.ArmModel(stage0, SIDE)
    c_palm, ax_palm, gap = pads(m, PINCH)
    q, (centre, axis) = hold_pose(m, c_palm, ax_palm)
    print(f"{SIDE} hand: pinch gap {1000 * gap:.1f} mm; hold pose (deg) {np.round(np.degrees(q)).astype(int).tolist()}")
    print(f"  egg centre {np.round(centre, 3).tolist()}, pinch axis {np.round(axis, 2).tolist()}")

    if os.path.exists(OUT):
        os.remove(OUT)
    layer = Sdf.Layer.CreateNew(OUT)
    layer.subLayerPaths.append("./Meshari2arm_O6.usd")
    layer.defaultPrim = "World"
    for k in ("metersPerUnit", "upAxis", "kilogramsPerUnit"):
        if stage0.GetRootLayer().pseudoRoot.HasInfo(k):
            layer.pseudoRoot.SetInfo(k, stage0.GetRootLayer().pseudoRoot.GetInfo(k))
    layer.Save()
    st = Usd.Stage.Open(OUT)
    st.SetEditTarget(st.GetRootLayer())

    # no scripts: the arm program and the hand window would move the arm / open the hand
    st.GetPrimAtPath("/World").GetAttribute("omni:scripting:scripts").Set(Sdf.AssetPathArray([]))

    def set_joint(prim, deg, target=None):
        prim.AddAppliedSchema("PhysicsJointStateAPI:angular")
        prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(float(deg))
        prim.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)
        if target is not None and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            UsdPhysics.DriveAPI(prim, "angular").GetTargetPositionAttr().Set(float(target))

    for prim, a in zip(m.drives, q):                                       # the arm
        set_joint(st.GetPrimAtPath(prim.GetPath()), math.degrees(a), math.degrees(a))
    start, squeeze = m.finger_angles("_pinch"), None
    ts.HAND_SHAPES["_squeeze"] = SQUEEZE
    squeeze = m.finger_angles("_squeeze")
    for b in m.hand_bodies[1:]:                                            # the fingers (motors and coupled joints)
        jp = m.hand_chain[b][4]
        if jp.IsA(UsdPhysics.RevoluteJoint):
            n = jp.GetName()
            set_joint(st.GetPrimAtPath(jp.GetPath()), start.get(n, 0.0), squeeze.get(n, 0.0))

    # the egg: a real body between the pads
    egg = st.GetPrimAtPath("/World/TestEgg")
    UsdPhysics.RigidBodyAPI.Apply(egg)
    UsdPhysics.CollisionAPI.Apply(egg)
    UsdPhysics.MeshCollisionAPI.Apply(egg).CreateApproximationAttr().Set("convexHull")
    UsdPhysics.MassAPI.Apply(egg).CreateMassAttr().Set(EGG_MASS)
    mat = UsdShade.Material.Define(st, "/World/PhysicsMaterials/EggShell")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(EGG_FRICTION[0])
    pm.CreateDynamicFrictionAttr().Set(EGG_FRICTION[1])
    pm.CreateRestitutionAttr().Set(0.05)
    UsdShade.MaterialBindingAPI.Apply(egg).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    # pose: held by its two ends - local z (57 mm length) along the pinch axis, local y up
    z = axis / np.linalg.norm(axis)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = Gf.Matrix4d(x[0], x[1], x[2], 0, y[0], y[1], y[2], 0, z[0], z[1], z[2], 0, centre[0], centre[1], centre[2], 1)
    xf = UsdGeom.Xformable(egg)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(M)

    st.GetRootLayer().customLayerData = {"meshari_holding": f"{SIDE} hand holds the egg (pinch) - tools/build_holding_scene.py"}
    st.GetRootLayer().Save()
    print(f"saved {OUT} ({os.path.getsize(OUT) / 1e3:.0f} kB, on top of Meshari2arm_O6.usd)")


if __name__ == "__main__":
    try:
        main()
    finally:
        if _APP is not None:
            _APP.close()
