"""The arm (7 joints) and the hand (O6: open / fist / point) read from the USD: forward kinematics,
inverse kinematics, the hand's point clouds for the safety checks."""
import math
import numpy as np

from pxr import Usd, UsdGeom, UsdPhysics

from touch_settings import *  # noqa: F401,F403

# ----------------------------- math -----------------------------
def quat_mat(q):
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tf(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def gf_np(m):  # Gf.Matrix4d (row vectors) -> numpy 4x4 (column vectors)
    return np.array([[m[i][j] for j in range(4)] for i in range(4)]).T


def rot_axis(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == "X":
        R = [[1, 0, 0], [0, c, -s], [0, s, c]]
    elif axis == "Y":
        R = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    else:
        R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return tf(np.array(R), np.zeros(3))


# ----------------------------- arm model from the USD -----------------------------
class ArmModel:
    def __init__(self, stage, side):
        self.side = side
        revolute, fixed = {}, {}
        for p in stage.Traverse():
            if p.IsA(UsdPhysics.RevoluteJoint):
                revolute[p.GetName()] = p
            elif p.IsA(UsdPhysics.FixedJoint):
                j = UsdPhysics.Joint(p)
                b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
                if b0 and b1:
                    fixed[b0[0]] = b1[0]
        cache = UsdGeom.XformCache()
        world = lambda path: gf_np(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))

        self.names, self.links, self.lo, self.hi, self.drives = [], [], [], [], []
        first_body0 = palm = None
        for n in ARM_JOINTS:
            name = f"{side}_{n}"
            if name not in revolute:
                raise RuntimeError(f"joint {name} not found in the scene")
            j = UsdPhysics.RevoluteJoint(revolute[name])
            J0 = tf(quat_mat(j.GetLocalRot0Attr().Get()), np.array(j.GetLocalPos0Attr().Get()))
            J1 = tf(quat_mat(j.GetLocalRot1Attr().Get()), np.array(j.GetLocalPos1Attr().Get()))
            self.links.append((J0, j.GetAxisAttr().Get(), np.linalg.inv(J1)))
            self.lo.append(math.radians(j.GetLowerLimitAttr().Get()))
            self.hi.append(math.radians(j.GetUpperLimitAttr().Get()))
            self.names.append(name)
            self.drives.append(revolute[name])
            if first_body0 is None:
                first_body0 = j.GetBody0Rel().GetTargets()[0]
            palm = j.GetBody1Rel().GetTargets()[0]
        self.lo, self.hi = np.array(self.lo), np.array(self.hi)
        self.file_lo, self.file_hi = self.lo.copy(), self.hi.copy()
        for k, n in enumerate(ARM_JOINTS):        # stricter safe ranges: the robot's parts must not go into each other
            if n in SAFE_RANGE_DEG:
                v = math.radians(SAFE_RANGE_DEG[n])
                self.lo[k], self.hi[k] = max(self.lo[k], -v), min(self.hi[k], v)
        self.T_base = world(first_body0)          # fixed to base_link, never moves
        T_palm = world(palm)

        # fingertip: index finger = Index joint body1, then out along the finger to its last segment
        # (meshari hand: "<side>_Index" + fixed joints; Linker Hand O6: "*_index_mcp_pitch" + the coupled dip joint)
        idx_prim = revolute.get(f"{side}_Index") or next(
            (p for n, p in revolute.items() if n.endswith("_index_mcp_pitch")
             and UsdPhysics.Joint(p).GetBody0Rel().GetTargets()[0] == palm), None)
        if idx_prim is None:
            raise RuntimeError(f"no index finger joint on the {side} hand")
        idx = UsdPhysics.Joint(idx_prim)

        # ---- the hand's own kinematics (palm frame): every finger body from the finger joints, so the hand can be
        # modelled OPEN, as a FIST or POINTING whatever the fingers do in the scene right now
        hand_joints = {}                          # body1 -> (body0, J0, axis, J1inv, joint prim)
        for p in stage.Traverse():
            if p.IsA(UsdPhysics.Joint) and p.IsActive():
                j = UsdPhysics.Joint(p)
                b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
                if b0 and b1:
                    ax = p.GetAttribute("physics:axis").Get() if p.IsA(UsdPhysics.RevoluteJoint) else None
                    hand_joints[b1[0]] = (b0[0], tf(quat_mat(j.GetLocalRot0Attr().Get()), np.array(j.GetLocalPos0Attr().Get())),
                                          ax if ax in ("X", "Y", "Z") else None,
                                          np.linalg.inv(tf(quat_mat(j.GetLocalRot1Attr().Get()), np.array(j.GetLocalPos1Attr().Get()))),
                                          p)
        bodies, stack = [palm], [palm]
        while stack:
            b = stack.pop()
            for c, jt in hand_joints.items():
                if jt[0] == b and c not in bodies:
                    bodies.append(c)
                    stack.append(c)
        self.hand_bodies = bodies
        self.hand_chain = {b: hand_joints[b] for b in bodies[1:]}
        # motors (O6: *_mcp_pitch, *_thumb_cmc_yaw/pitch) and the joints coupled to them (mimic: q = -gearing * ref)
        self.finger_motors = {}                   # name -> (prim, closed angle deg)
        self.finger_mimic = {}                    # joint name -> (reference joint name, factor)
        for b in bodies[1:]:
            p = hand_joints[b][4]
            n = p.GetName()
            for m_name, suffix in O6_MOTORS.items():
                if n.endswith("_" + suffix) and p.HasAPI(UsdPhysics.DriveAPI, "angular"):
                    lo, hi = p.GetAttribute("physics:lowerLimit").Get(), p.GetAttribute("physics:upperLimit").Get()
                    self.finger_motors[m_name] = (p, float(hi if abs(hi) >= abs(lo) else lo))
            for a in p.GetAttributes():
                if a.GetName().startswith("physxMimicJoint:") and a.GetName().endswith(":gearing"):
                    ref = p.GetRelationship(a.GetName().replace(":gearing", ":referenceJoint")).GetTargets()
                    if ref:
                        self.finger_mimic[n] = (ref[0].name, -float(a.Get()))
        # mesh points of every hand body in that body's own frame (valid whatever pose the scene is in now)
        self.body_pts = {}
        for b in bodies:
            inv_b = np.linalg.inv(world(b))
            pts_b = []
            for mp in Usd.PrimRange(stage.GetPrimAtPath(b), Usd.TraverseInstanceProxies()):
                if mp.IsA(UsdGeom.Mesh) and "collision" not in str(mp.GetPath()):
                    M = inv_b @ gf_np(cache.GetLocalToWorldTransform(mp))
                    pts = np.array(UsdGeom.Mesh(mp).GetPointsAttr().Get(), dtype=float)
                    pts = pts[::max(1, len(pts) // 150)]                 # ~150 points per mesh is plenty
                    pts_b.append((M[:3, :3] @ pts.T).T + M[:3, 3])
            if pts_b:
                self.body_pts[b] = np.vstack(pts_b)
        # fingertip = the point of the index finger's last segment farthest from its knuckle, with the hand OPEN
        T_open = self.finger_fk("open")
        root = np.append(np.array(idx.GetLocalPos0Attr().Get()), 1.0)
        tip_body = idx.GetBody1Rel().GetTargets()[0]
        while True:
            nxt = [c for c, jt in self.hand_chain.items() if jt[0] == tip_body]
            if len(nxt) != 1:
                break
            tip_body = nxt[0]
        if tip_body not in self.body_pts:
            raise RuntimeError(f"no mesh found for the fingertip ({tip_body})")
        tp = (T_open[tip_body][:3, :3] @ self.body_pts[tip_body].T).T + T_open[tip_body][:3, 3]
        self.tip_local = np.append(tp[int(np.argmax(np.linalg.norm(tp - root[:3], axis=1)))], 1.0)
        self.root_local = root
        # point clouds of the whole hand in the palm frame for each hand shape: (rest of the hand, touching fingertip);
        # the index finger's last 2 cm (the part that touches) is kept apart when the index is straight
        self.clouds = {}
        for shape in HAND_SHAPES:
            T = self.finger_fk(shape)
            cloud = np.vstack([(T[b][:3, :3] @ P.T).T + T[b][:3, 3] for b, P in self.body_pts.items()])
            near_tip = np.linalg.norm(cloud - self.tip_local[:3], axis=1) < TIP_CONTACT_ZONE
            if HAND_SHAPES[shape].get("Index", 0) > 0:                  # index bent: no touching fingertip
                near_tip[:] = False
            self.clouds[shape] = (cloud[~near_tip], cloud[near_tip])
        self.hand_rest, self.hand_tip = self.clouds["open"]
        # check: the chain with all angles 0 must give the palm where the USD has it
        self.rest_error = float(np.linalg.norm(self.palm(np.zeros(len(ARM_JOINTS)))[:3, 3] - T_palm[:3, 3]))

    def palm(self, q):
        T = self.T_base
        for (J0, axis, J1inv), a in zip(self.links, q):
            T = T @ J0 @ rot_axis(axis, a) @ J1inv
        return T

    def link_bodies(self):
        """USD paths of the 7 bodies the arm joints move (body1 of Blade ... Wrist; the last one is the palm)."""
        return [UsdPhysics.Joint(p).GetBody1Rel().GetTargets()[0] for p in self.drives]

    def gravity_torques(self, q, mass_props, shape="open", extra=()):
        """Torque (N m, about each arm joint's +axis) that gravity puts on the 7 arm joints at pose q.
        mass_props: {body path: (mass kg, centre of mass in the body frame)} - from PhysX (what it really simulates);
        shape: the hand shape (finger bodies placed by it); extra: [(mass, point in the palm frame)] e.g. a held egg."""
        g = np.array([0.0, 0.0, -9.81])
        T = self.T_base
        joints, bodies_T = [], []
        for (J0, axis, J1inv), a in zip(self.links, q):
            F = T @ J0                                            # joint frame (before its rotation) in the world
            joints.append((F[:3, 3], F[:3, "XYZ".index(axis)]))
            T = F @ rot_axis(axis, a) @ J1inv
            bodies_T.append(T)
        palm_T = bodies_T[-1]
        # (mass, world centre of mass) of everything each joint carries
        loads = []
        for k, b in enumerate(self.link_bodies()[:-1]):
            if b in mass_props:
                m, c = mass_props[b]
                loads.append((k, m, (bodies_T[k] @ np.append(c, 1.0))[:3]))
        Tf = self.finger_fk(shape)
        for b in self.hand_bodies:                                # palm + fingers: all moved by every arm joint
            if b in mass_props:
                m, c = mass_props[b]
                loads.append((len(q) - 1, m, (palm_T @ Tf[b] @ np.append(c, 1.0))[:3]))
        for m, p in extra:
            loads.append((len(q) - 1, m, (palm_T @ np.append(p, 1.0))[:3]))
        tau = np.zeros(len(q))
        for j, (o, ax) in enumerate(joints):
            for k, m, p in loads:
                if k >= j:                                        # body k is moved by joint j
                    tau[j] += float(np.dot(np.cross(p - o, m * g), ax))
        return tau

    def finger_angles(self, shape):
        """Joint angles (deg) of every hand joint for a hand shape (HAND_SHAPES: % closed per motor)."""
        ang = {}
        for m_name, pct in HAND_SHAPES[shape].items():
            if m_name in self.finger_motors:
                p, closed = self.finger_motors[m_name]
                ang[p.GetName()] = pct / 100.0 * closed
        for n, (ref, k) in self.finger_mimic.items():
            ang[n] = k * ang.get(ref, 0.0)
        return ang

    def finger_fk(self, shape):
        """Transform of every hand body in the palm frame for a hand shape (cached per shape values - read only)."""
        key = tuple(sorted(HAND_SHAPES[shape].items()))
        cache = self.__dict__.setdefault("_finger_fk_cache", {})
        if key not in cache:
            cache[key] = self._finger_fk(shape)
        return cache[key]

    def _finger_fk(self, shape):
        ang = self.finger_angles(shape)
        T = {self.hand_bodies[0]: np.eye(4)}
        for b in self.hand_bodies[1:]:
            b0, J0, axis, J1inv, prim = self.hand_chain[b]
            R = rot_axis(axis, math.radians(ang.get(prim.GetName(), 0.0))) if axis else np.eye(4)
            T[b] = T[b0] @ J0 @ R @ J1inv
        return T

    def hand(self, q, shape="open"):
        """World points of the hand: (everything except the touching fingertip, the touching fingertip).
        shape: one of HAND_SHAPES, or several (a tuple) while the fingers move from one to the other."""
        T = self.palm(q)
        R, p = T[:3, :3], T[:3, 3]
        shapes = (shape,) if isinstance(shape, str) else shape
        rest = np.vstack([self.clouds[s][0] for s in shapes])
        tip = np.vstack([self.clouds[s][1] for s in shapes])
        return (R @ rest.T).T + p, (R @ tip.T).T + p

    def tip(self, q):
        T = self.palm(q)
        tip, root = (T @ self.tip_local)[:3], (T @ self.root_local)[:3]
        d = tip - root
        return tip, d / np.linalg.norm(d)

    # ---- batched versions: many joint configurations at once (one numpy call instead of a Python loop each) ----
    def palm_batch(self, Q):
        Q = np.atleast_2d(Q)
        n = len(Q)
        T = np.broadcast_to(self.T_base, (n, 4, 4))
        for i, (J0, axis, J1inv) in enumerate(self.links):
            c, s = np.cos(Q[:, i]), np.sin(Q[:, i])
            R = np.zeros((n, 4, 4))
            R[:, 3, 3] = 1.0
            a, b = {"X": (1, 2), "Y": (2, 0)}.get(axis, (0, 1))   # the two axes that rotate
            R[:, a, a], R[:, a, b], R[:, b, a], R[:, b, b] = c, -s, s, c
            k = 3 - a - b
            R[:, k, k] = 1.0
            T = T @ J0 @ R @ J1inv
        return T

    def tip_batch(self, Q):
        T = self.palm_batch(Q)
        tip, root = (T @ self.tip_local)[:, :3], (T @ self.root_local)[:, :3]
        d = tip - root
        return tip, d / np.linalg.norm(d, axis=1, keepdims=True)

    def ik_batch(self, Q0, target, iters=60, dir_gain=DIR_GAIN):
        """Damped least squares on the fingertip POSITION (first priority) for many start poses at once; the finger
        pointing down is a second goal, only in the null space of the position task (never pulls the tip off)."""
        Q = np.clip(np.atleast_2d(np.array(Q0, dtype=float)), self.lo, self.hi)
        lam2, h, nj = 0.02 ** 2, 1e-5, Q.shape[1]
        down = np.array([0.0, 0.0, -1.0])
        active = np.ones(len(Q), dtype=bool)
        for _ in range(iters):
            idx = np.nonzero(active)[0]
            if len(idx) == 0:
                break
            q = Q[idx]
            P = np.repeat(q[:, None, :], nj + 1, axis=1)          # each pose + one small step in every joint
            P[:, 1:, :] += h * np.eye(nj)
            tips, dirs = self.tip_batch(P.reshape(-1, nj))
            tips, dirs = tips.reshape(len(idx), nj + 1, 3), dirs.reshape(len(idx), nj + 1, 3)
            tip, d = tips[:, 0], dirs[:, 0]
            Jp = (tips[:, 1:] - tip[:, None]).transpose(0, 2, 1) / h      # (n, 3, joints)
            e = target - tip
            pinv = Jp.transpose(0, 2, 1) @ np.linalg.inv(Jp @ Jp.transpose(0, 2, 1) + lam2 * np.eye(3))
            step = (pinv @ e[:, :, None])[:, :, 0]
            if dir_gain:
                Jd = (dirs[:, 1:] - d[:, None]).transpose(0, 2, 1) / h
                null = np.eye(nj) - pinv @ Jp
                step += (null @ (dir_gain * Jd.transpose(0, 2, 1) @ (down - d)[:, :, None]))[:, :, 0]
            norm = np.linalg.norm(step, axis=1)
            big = norm > 0.2
            step[big] *= (0.2 / norm[big])[:, None]
            Q[idx] = np.clip(q + step, self.lo, self.hi)
            active[idx[(np.linalg.norm(e, axis=1) < 3e-4) & (norm < 1e-4)]] = False
        return Q, np.linalg.norm(target - self.tip_batch(Q)[0], axis=1)

    def ik(self, q0, target, iters=60, dir_gain=DIR_GAIN):
        Q, err = self.ik_batch(np.asarray(q0, dtype=float)[None], target, iters, dir_gain)
        return Q[0], float(err[0])
