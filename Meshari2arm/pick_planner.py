"""Picking the egg up between thumb and index (ARM_TASK = "pick"): the same rise as the touch, the hand opens into the
pinch on the way over, the pinch centre comes straight down onto the egg's centre with the pinch axis horizontal, the
fingers close (the servos press with their own torque), the egg is lifted PICK_LIFT, held PICK_HOLD_S, put back where
it was, the fingers open and the arm goes home. All timing human-like (minimum jerk); every pose is checked against
the table and - until the grasp and after the release - against the egg (palm / other fingers)."""
import math

import numpy as np

from touch_settings import *  # noqa: F401,F403
from motion_planner import finger_move_s, human_timing, join, link_points, ready_and_lift, shape_timeline


_LAST_GRASP = {}   # side -> joint angles of the last grasp (a good start for picking the put-back egg again)
_PLACE = {}        # side -> (egg centre, pinch direction in rad) of the first pick of this egg: put back there
_IN_HAND = {}      # side -> where the held egg sits relative to the pinch centre (palm frame, measured on the lift):
                   # the thumb closes further than the index, so the egg sits ~1-2 cm along the pinch axis
_IN_HAND_YAW = {}  # side -> how far the held egg's long axis is turned from the pinch axis (rad, about vertical)
_PUT_BIAS = {}     # side -> learned from the result: how far the put-back egg still lay turned from its first direction
                   # (the egg also turns while it is lowered and let go - the lift measurement cannot see that)


def _jline(a, b, deg=0.7):
    """straight joint-space line a -> b (without a), steps of at most `deg` per joint"""
    n = max(2, int(math.ceil(np.degrees(np.abs(np.asarray(b) - np.asarray(a)).max()) / deg)))
    return [np.asarray(a) + (np.asarray(b) - np.asarray(a)) * k / n for k in range(1, n + 1)]


# ---------------------------------------------------------------- the pinch on the hand ----------------------------
def pinch_frame(model, shape="pinch"):
    """(centre between the index and thumb pads, unit pinch axis index -> thumb, gap) in the palm frame."""
    key = ("_pinch_frame", shape)
    if key not in model.__dict__:
        names = {b.name: b for b in model.hand_bodies}
        pre = "rh" if model.side == "Right" else "lh"
        T = model.finger_fk(shape)
        pts = []
        for f in ("index_distal", "thumb_distal"):
            b = names[f"{pre}_{f}"]
            P = model.body_pts[b]
            tip = P[np.argmax(np.linalg.norm(P, axis=1))]
            pad = P[np.linalg.norm(P - tip, axis=1) < 0.012]
            pts.append(((T[b][:3, :3] @ pad.T).T + T[b][:3, 3]).mean(0))
        a, b = pts
        model.__dict__[key] = (0.5 * (a + b), (b - a) / np.linalg.norm(b - a), float(np.linalg.norm(b - a)))
    return model.__dict__[key]


def _pinch_bodies(model):
    pre = "rh" if model.side == "Right" else "lh"
    return {b for b in model.hand_bodies if b.name in (f"{pre}_index_distal", f"{pre}_thumb_distal")}


def _hand_local(model, shapes):
    """(thumb + index pad segment points, rest of the hand) in the palm frame for these hand shapes (cached)"""
    shapes = (shapes,) if isinstance(shapes, str) else tuple(shapes)
    key = tuple(tuple(sorted(HAND_SHAPES[sh].items())) for sh in shapes)
    cache = model.__dict__.setdefault("_hand_local_cache", {})
    if key not in cache:
        fingers, rest = [], []
        pinch = _pinch_bodies(model)
        for shape in shapes:
            T = model.finger_fk(shape)
            for b, P in model.body_pts.items():
                M = T[b]
                (fingers if b in pinch else rest).append((M[:3, :3] @ P[::2].T).T + M[:3, 3])
        cache[key] = (np.vstack(fingers), np.vstack(rest))
    return cache[key]


def hand_split(model, q, shapes):
    """World points of (the thumb + index pads' segments, the rest of the hand) for one or several hand shapes."""
    T_palm = model.palm(q)
    R, p = T_palm[:3, :3], T_palm[:3, 3]
    fingers, rest = _hand_local(model, shapes)
    return fingers @ R.T + p, rest @ R.T + p


def pick_gaps(model, q, egg, shapes, check_egg=True):
    """(egg gap of the palm / other fingers, table gap of the arm + rest of the hand, table gap of the pinch fingers)"""
    fingers, rest = hand_split(model, q, shapes)
    egg_gap = 9.0
    if check_egg:
        d = rest - egg
        f = np.sqrt((d[:, 0] ** 2 + d[:, 1] ** 2) / EGG_RADIUS ** 2 + d[:, 2] ** 2 / EGG_HALF_HEIGHT ** 2)
        egg_gap = float((f.min() - 1.0) * EGG_HALF_HEIGHT)

    def over_table_min_z(p):
        o = p[(p[:, 1] < TABLE_NEAR_EDGE_Y + TABLE_EDGE_MARGIN)
              & (np.abs(p[:, 0] - TABLE_CENTER_X) < TABLE_WIDTH / 2 + TABLE_EDGE_MARGIN)]
        return float(o[:, 2].min()) - TABLE_TOP if len(o) else 9.0
    return egg_gap, over_table_min_z(np.vstack([rest, link_points(model, q)])), over_table_min_z(fingers)


def _bad(model, q, egg, shapes, check_egg):
    e, t_rest, t_fing = pick_gaps(model, q, egg, shapes, check_egg)
    return (max(0.0, EGG_CLEARANCE - e) if check_egg else 0.0) + max(0.0, TABLE_CLEARANCE - t_rest) + \
        max(0.0, PICK_FINGER_TABLE_CLEARANCE - t_fing)


# ---------------------------------------------------------------- inverse kinematics on the pinch ------------------
def _pinch_err(model, Q, target, c, ax, axis=None):
    T = model.palm_batch(Q)
    p = np.einsum("nij,j->ni", T[:, :3, :3], c) + T[:, :3, 3]
    d = np.einsum("nij,j->ni", T[:, :3, :3], ax)
    if axis is None:
        return np.concatenate([p - target, 0.05 * d[:, 2:3]], 1)    # position + pinch axis horizontal (1 = 20 mm)
    # position + pinch axis along the given direction, softly: 1 rad off counts like 20 mm (accepted: <~8 deg) - a
    # put-back egg turns a few degrees, and the rounded ends slide into the pinch anyway
    return np.concatenate([p - target, 0.02 * (d - axis)], 1)


def ik_pinch(model, Q0, target, iters=150, axis=None):
    """Damped least squares for many start poses at once: pinch centre on target, pinch axis horizontal (or along
    `axis`, a unit vector: the long axis of an egg that already lies there)."""
    c, ax, _ = pinch_frame(model, "pinch")
    neq = 4 if axis is None else 6
    Q = np.clip(np.atleast_2d(np.array(Q0, dtype=float)), model.lo, model.hi)
    h = 1e-5
    nq, dof = Q.shape
    H = h * np.eye(dof)
    for _ in range(iters):
        # the pose and its dof finite-difference neighbours in ONE batch (much less Python overhead)
        Qall = np.concatenate([Q[None], Q[None] + H[:, None, :]], 0).reshape(-1, dof)
        Eall = _pinch_err(model, Qall, target, c, ax, axis).reshape(dof + 1, nq, neq)
        E = Eall[0]
        J = ((Eall[1:] - E[None]) / h).transpose(1, 2, 0)                # (n, neq, dof)
        JT = J.transpose(0, 2, 1)
        step = -(JT @ np.linalg.inv(J @ JT + 1e-4 * np.eye(neq)) @ E[:, :, None])[:, :, 0]
        n = np.linalg.norm(step, axis=1)
        big = n > 0.2
        step[big] *= (0.2 / n[big])[:, None]
        Q = np.clip(Q + step, model.lo, model.hi)
        if np.all(np.linalg.norm(E, axis=1) < 2e-4):
            break
    return Q, np.linalg.norm(_pinch_err(model, Q, target, c, ax, axis), axis=1)


def pinch_candidates(model, target, seeds, egg, shapes, check_egg=True, n_random=PICK_IK_TRIES, egg_axis=None,
                     axis_tol_deg=None):
    """Grasp poses (best first): pinch centre within 3 mm of target, pinch axis horizontal (within ~8 deg) - or, for an
    egg that lies there already, along its long axis (either way round) within axis_tol_deg."""
    rng = np.random.default_rng(11)
    starts = [np.array(s, dtype=float) for s in seeds] + [rng.uniform(model.lo, model.hi) for _ in range(n_random)]
    c, ax, _ = pinch_frame(model, "pinch")
    if egg_axis is None:
        Q, E = ik_pinch(model, np.array(starts), target)
        ok = E <= 0.003
    else:
        egg_axis = np.asarray(egg_axis, dtype=float)
        Qa, _ = ik_pinch(model, np.array(starts), target, axis=egg_axis)
        Qb, _ = ik_pinch(model, np.array(starts), target, axis=-egg_axis)
        Q = np.vstack([Qa, Qb])
        T = model.palm_batch(Q)
        p = np.einsum("nij,j->ni", T[:, :3, :3], c) + T[:, :3, 3]
        d = np.einsum("nij,j->ni", T[:, :3, :3], ax)
        tol = math.radians(PICK_AXIS_TOL_DEG if axis_tol_deg is None else axis_tol_deg)
        ok = (np.linalg.norm(p - target, axis=1) <= 0.003) & (np.abs(d @ egg_axis) >= math.cos(tol)) & \
            (np.abs(d[:, 2]) <= math.sin(math.radians(10)))
    scored = []
    for q in Q[ok]:
        score = 100.0 * _bad(model, q, egg, shapes, check_egg) + POSTURE_WEIGHT * float(np.linalg.norm(q - starts[0]))
        scored.append((score, q))
    scored.sort(key=lambda t: t[0])
    out = []                                                  # drop near-duplicates (many starts end in one pose)
    for _, q in scored:
        if all(np.abs(q - o).max() > math.radians(3) for o in out):
            out.append(q)
    return out


def best_pinch(model, target, seeds, egg, shapes, check_egg=True, n_random=PICK_IK_TRIES, egg_axis=None):
    cands = pinch_candidates(model, target, seeds, egg, shapes, check_egg, n_random, egg_axis)
    return cands[0] if cands else None


def pinch_line(model, q0, a, b, step=0.005, axis=None):
    """poses moving the pinch centre in a straight line a -> b (a short move up / down at the egg): two ways are tried
    and the one that stays closer to the line is used - IK point by point (follows the line exactly when it can), and
    the end pose by IK + all joints together in a straight joint-space line (robust when a joint sits at its limit).
    Returns (poses, largest distance of the pinch centre from the line)."""
    ik_path, ik_worst = _ik_line(model, q0, a, b, step, axis)
    js_path, js_worst = _joint_line(model, q0, a, b, step, axis)
    return (ik_path, ik_worst) if ik_worst <= js_worst else (js_path, js_worst)


def _ik_line(model, q0, a, b, step, axis):
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)))
    q, out, worst = np.array(q0, dtype=float), [np.array(q0, dtype=float)], 0.0
    for k in range(1, n + 1):
        Q, E = ik_pinch(model, q[None], a + (b - a) * k / n, iters=40, axis=axis)
        q = Q[0]
        worst = max(worst, float(E[0]))
        out.append(q.copy())
    return out, worst


def _joint_line(model, q0, a, b, step, axis):
    q0 = np.array(q0, dtype=float)
    Q, E = ik_pinch(model, np.vstack([q0, q0]), b, iters=200, axis=axis)
    q1 = Q[int(np.argmin(E))]
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)))
    qs = [q0 + (q1 - q0) * k / n for k in range(n + 1)]
    c, _, _ = pinch_frame(model, "pinch")
    T = model.palm_batch(np.array(qs))
    p = np.einsum("nij,j->ni", T[:, :3, :3], c) + T[:, :3, 3]
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    off_line = np.linalg.norm((p - a) - np.outer((p - a) @ u, u), axis=1)
    worst = max(float(off_line.max()), float(np.linalg.norm(p[0] - a)), float(np.linalg.norm(p[-1] - b)))
    return qs, worst


def _check_pick(model, out, ev, hand_now, egg, egg_after, t_grasp, t_released):
    shape_at = shape_timeline(model, ev, hand_now)
    for t, q in out:
        check_egg = t < t_grasp - 1e-6 or t > t_released + 1e-6
        e, t_rest, t_fing = pick_gaps(model, q, egg if t < t_grasp else egg_after, shape_at(t), check_egg)
        if t_rest < TABLE_CLEARANCE:
            raise RuntimeError(f"the pick path would bring the hand/arm {1000 * t_rest:.0f} mm from the table - not moving")
        if t_fing < PICK_FINGER_TABLE_CLEARANCE:
            raise RuntimeError(f"the pick path would bring thumb/index {1000 * t_fing:.0f} mm from the table - not moving")
        if check_egg and e < EGG_PATH_CLEARANCE:
            raise RuntimeError(f"the pick path would bring the palm / other fingers {1000 * e:.1f} mm from the egg "
                               f"- not moving")


# ---------------------------------------------------------------- the whole pick -----------------------------------
def plan_pick(model, q_start, egg, info=None, hand_now="open", quick=False, egg_axis=None, tries=None):
    """see _plan_pick. Started mid-way (a re-plan on the move): the direct curve to the egg first; if that does not
    keep clear of the table / egg, back onto the safe rise and over to the egg as from home."""
    _learn_put_bias(model, egg, egg_axis)
    try:
        return _plan_pick(model, q_start, egg, info=info, hand_now=hand_now, quick=quick, egg_axis=egg_axis, tries=tries)
    except RuntimeError:
        at_home = float(np.max(np.abs(q_start))) < math.radians(HOME_TOLERANCE_DEG)
        if at_home or tries is not None:
            raise
        return _plan_pick(model, q_start, egg, info=info, hand_now=hand_now, quick=quick, egg_axis=egg_axis,
                          tries=tries, _via_ready=True)


def _gentle(seg):
    """A move with the egg in the hand, stretched to last at least PICK_LIFT_S: the same smooth (minimum-jerk) shape,
    but the acceleration on the egg is (old time / new time)^2 smaller. Lifted in ~0.3 s the egg was jerked out of the
    fingers in about every second try (the grip held before the lift, the hand rose 23 mm and the egg only 9 mm)."""
    T = seg[-1][0] if seg else 0.0
    if T <= 1e-6 or T >= PICK_LIFT_S:
        return seg
    k = PICK_LIFT_S / T
    return [(t * k, q) for t, q in seg]


def _learn_put_bias(model, egg, egg_axis):
    """A put-back egg lies there again: compare its direction with the one it should have (its first pick) and move
    the next put-down's aim by part of the error (closed loop on the result, so the error does not add up)."""
    place = _PLACE.get(model.side)
    if egg_axis is None or place is None:
        return
    if np.linalg.norm(np.asarray(place[0])[:2] - np.asarray(egg)[:2]) > PICK_REUSE_RADIUS:
        return
    lies = math.atan2(egg_axis[1], egg_axis[0])
    err = (lies - place[1] + math.pi / 2) % math.pi - math.pi / 2               # line directions: mod 180 deg
    old = _PUT_BIAS.get(model.side, 0.0)
    lim = math.radians(PUT_BIAS_MAX_DEG)
    _PUT_BIAS[model.side] = max(-lim, min(lim, old + PUT_BIAS_GAIN * err))
    print(f"[touch egg] put-back egg lies {math.degrees(err):+.0f} deg from its first direction - next put-down aims "
          f"{math.degrees(_PUT_BIAS[model.side]):+.0f} deg against it", flush=True)


def _plan_pick(model, q_start, egg, info=None, hand_now="open", quick=False, egg_axis=None, tries=None, skip=0,
               _from_ready=False, _via_ready=False):
    """Joint path [(t, q)] for picking the egg up, holding it and putting it back. info gets "touch_end" (grasp done),
    "t_near", "hand" (finger events), "lift_check_t" (egg should be up), "release_t", "egg_yaw" (rad: the egg's
    long axis = the pinch axis: it is held by its two ends)."""
    use_hand = CONTROL_HAND and bool(model.finger_motors)
    if not use_hand:
        raise RuntimeError("picking needs the O6 hand (CONTROL_HAND = True and finger motors in the scene)")
    egg = np.array(egg, dtype=float)
    ready, q_ready, lift = ready_and_lift(model)
    home = np.zeros(len(ARM_JOINTS))
    at_home = float(np.max(np.abs(q_start))) < math.radians(HOME_TOLERANCE_DEG)
    centre = egg + [0.0, 0.0, PICK_CENTRE_DZ]                                # the pinch closes at the egg's equator
    above = centre + [0.0, 0.0, PICK_ABOVE]
    up = centre + [0.0, 0.0, PICK_LIFT]

    last = _LAST_GRASP.get(model.side)                                     # the grasp pose of the last pick
    seeds = [q_start if not (at_home or _from_ready) else q_ready, q_ready] + ([last] if last is not None else [])
    cands = pinch_candidates(model, centre, seeds, egg, ("pinch_open", "squeeze"),
                             n_random=tries if tries is not None else (PICK_IK_TRIES // 2 if quick else PICK_IK_TRIES),
                             egg_axis=egg_axis)
    if not cands:
        raise RuntimeError(f"egg out of reach for a pinch with the {model.side} hand "
                           f"(egg x={egg[0]:.3f} y={egg[1]:.3f})")
    line_axis = None                            # the short moves up / down only keep the pinch axis horizontal
    worst_seen = None
    used = skip - 1
    n_cand = PICK_GRASP_CANDIDATES if tries is None else 2   # quick direction probes: only the 2 best poses
    for q_grasp in cands[skip:n_cand]:          # the best grasp pose that also has straight moves down / up
        used += 1
        down, w1 = pinch_line(model, q_grasp, centre, above, axis=line_axis)  # computed upwards from the grasp pose
        lifted, w2 = pinch_line(model, q_grasp, centre, up, axis=line_axis)   # egg -> lifted
        if max(w1, w2) <= PATH_TOLERANCE:
            break
        worst_seen = max(w1, w2) if worst_seen is None else min(worst_seen, max(w1, w2))
    else:
        if not at_home and not _from_ready:     # mid-way: the grasp poses near the current pose had no straight way
            return _plan_pick(model, q_start, egg, info=info, hand_now=hand_now, quick=quick, egg_axis=egg_axis,
                              tries=tries, _from_ready=True, _via_ready=_via_ready)                # down - look for them as from home
        if worst_seen is None:
            raise RuntimeError(f"no grasp pose left for the {model.side} hand that keeps clear of the table and egg")
        raise RuntimeError(f"no straight pinch path at the egg for the {model.side} hand "
                           f"({1000 * worst_seen:.0f} mm off)")
    _LAST_GRASP[model.side] = q_grasp
    down = down[::-1]                                                        # above -> egg
    q_above = down[0]

    # where it is put down: a put-back egg drifts ~1 cm and turns a few degrees every cycle - it is carried back to
    # the spot and direction of its first pick (the middle of what this hand can pick), so it never walks out of reach
    put, egg_after, p_up = None, egg, up
    place = _PLACE.get(model.side) if egg_axis is not None else None
    if place is not None and np.linalg.norm(place[0][:2] - egg[:2]) <= PICK_REUSE_RADIUS:
        p_egg = np.array(place[0], dtype=float)
        p_centre, p_up = p_egg + [0.0, 0.0, PICK_CENTRE_DZ], p_egg + [0.0, 0.0, PICK_CENTRE_DZ + PICK_LIFT]
        off = _IN_HAND.get(model.side)
        c_palm = pinch_frame(model, "pinch")[0]

        def clear(path):                        # egg in the hand: only the table counts
            for q in path:
                _, t_rest, t_fing = pick_gaps(model, q, p_egg, "squeeze", False)
                if t_rest < TABLE_CLEARANCE or t_fing < PICK_FINGER_TABLE_CLEARANCE:
                    return False
            return True
        # turn the hand so that the EGG lies as at first; if the full correction cannot be reached cleanly, half / none
        for frac in (1.0, 0.5, 0.0):
            p_yaw = place[1] - frac * (_IN_HAND_YAW.get(model.side, 0.0) + _PUT_BIAS.get(model.side, 0.0))
            p_axis = np.array([math.cos(p_yaw), math.sin(p_yaw), 0.0])
            for qp in pinch_candidates(model, p_centre, [q_grasp], p_egg, ("squeeze",), check_egg=False,
                                       n_random=PICK_YAW_PROBE_TRIES, egg_axis=p_axis)[:PICK_GRASP_CANDIDATES]:
                pc, pu = p_centre, p_up
                if off is not None:             # aim the pinch so that the EGG (not the pinch centre) lands on the spot
                    R = model.palm(qp)[:3, :3]
                    pc = p_centre - R @ off
                    pc[2] = p_centre[2] + 0.5 * max(0.0, -(R @ off)[2])   # an egg hanging low is not pushed down
                    pu = pc + [0.0, 0.0, PICK_LIFT]
                    d = R @ pinch_frame(model, "pinch")[1]
                    Q, E = ik_pinch(model, qp[None], pc, axis=d / np.linalg.norm(d))
                    T = model.palm(Q[0])
                    if np.linalg.norm(T[:3, :3] @ c_palm + T[:3, 3] - pc) > 0.003:
                        continue
                    qp = Q[0]
                pl, w3 = pinch_line(model, qp, pc, pu)
                if w3 <= PATH_TOLERANCE and clear(pl):
                    put, egg_after, p_up = pl, p_egg, pu
                    break
            if put is not None:
                break
        if put is None:
            p_up = up

    # transport (as for the touch): the fixed rise, then one smooth joint-space curve to above the egg, arriving in
    # the direction of the descent
    lift_qs = [home] + [q for _, q in lift]
    lift_tips = model.tip_batch(np.array(lift_qs))[0]
    c = next((i for i, p in enumerate(lift_tips) if np.linalg.norm(p - ready) <= LIFT_CUT), len(lift_qs) - 1)
    if at_home:
        P0, P1 = lift_qs[c], q_ready
        head = lift_qs[:c]
    elif _via_ready and model.tip(np.array(q_start, dtype=float))[0][2] >= TABLE_TOP + PICK_LOW_START:
        # mid-way over the table and the direct curve did not keep clear: lift the hand straight up first (as a
        # person does), then over to the egg
        c_now = model.palm(q_start)[:3, :3] @ pinch_frame(model, "pinch")[0] + model.palm(q_start)[:3, 3]
        rise, _ = pinch_line(model, q_start, c_now, c_now + [0.0, 0.0, PICK_ABOVE])
        head = [np.array(q, dtype=float) for q in rise[:-1]]
        P0 = np.array(rise[-1], dtype=float)
        P1 = 0.5 * (P0 + q_above)
    elif _via_ready or model.tip(np.array(q_start, dtype=float))[0][2] < TABLE_TOP + PICK_LOW_START:
        # started mid-way while still low (rising next to the table): back onto the safe rise first, then over to the
        # egg as from home
        k = int(np.argmin([np.abs(np.asarray(qq) - q_start).max() for qq in lift_qs[:c + 1]]))
        head = [np.array(q_start, dtype=float)] + _jline(q_start, lift_qs[k]) + list(lift_qs[k + 1:c])
        P0, P1 = lift_qs[c], q_ready
    else:
        P0, P1 = np.array(q_start, dtype=float), 0.5 * (np.array(q_start) + q_above)
        head = []
    app = down[min(5, len(down) - 1)] - q_above
    app = app / max(np.linalg.norm(app), 1e-9)
    P3 = q_above
    P2 = P3 - 0.3 * np.linalg.norm(P3 - P1) * app
    n = max(10, int(math.ceil(np.degrees(np.abs(P3 - P0).max()) / 0.7)))
    bez = [np.clip((1 - s) ** 3 * P0 + 3 * (1 - s) ** 2 * s * P1 + 3 * (1 - s) * s * s * P2 + s ** 3 * P3,
                   model.lo, model.hi) for s in (k / n for k in range(n + 1))]
    reach = head + bez + down[1:]                                            # start -> egg

    # ---- timing and finger events
    out = human_timing(model, reach, egg)
    opened = hand_now == "pinch_open"          # re-plan on the move: the hand is already open for the pinch
    ev = [] if opened else [(0.0, "fist")]
    d_all = np.linalg.norm(model.tip_batch(np.array([q for _, q in out]))[0] - egg, axis=1)
    i_near = next((i for i, x in enumerate(d_all) if x <= PICK_ABOVE + 0.05), len(d_all) - 1)
    t_near = out[i_near][0]
    t_open = max(finger_move_s(model, hand_now, "fist"),
                 t_near - FINGER_LEAD_S - finger_move_s(model, "fist", "pinch_open"))
    if not opened:
        ev.append((t_open, "pinch_open"))                                   # opens into the pinch on the way over
    t_grasp = out[-1][0]
    ev.append((t_grasp, "squeeze"))                                         # at the egg: thumb + index close
    join(out, [(finger_move_s(model, "pinch_open", "squeeze") + PICK_SETTLE_S, out[-1][1].copy())])
    t_touch = out[-1][0]                                                    # grasp done
    join(out, _gentle(human_timing(model, lifted, up)))                     # lift (slowly: the egg is in the hand)
    t_up = out[-1][0]
    join(out, [(PICK_HOLD_S, out[-1][1].copy())])                           # hold in the air
    t_lift_check = out[-1][0]
    if put is None:
        join(out, _gentle(human_timing(model, lifted[::-1], up)))           # put it back down where it was
    else:                                       # carried back to its first spot and direction, then put down there
        join(out, human_timing(model, _jline(lifted[-1], put[-1]), p_up))
        join(out, _gentle(human_timing(model, put[::-1], p_up)))
    t_release = out[-1][0]
    ev.append((t_release, "pinch_open"))                                    # let go
    join(out, [(finger_move_s(model, "squeeze", "pinch_open") + PICK_SETTLE_S, out[-1][1].copy())])
    t_released = out[-1][0]
    back = list(reversed(reach))                                            # back up and home the same way
    if not at_home:
        back = list(reversed(down)) + list(reversed(lift_qs))
    if put is not None:                                                     # up from the place, over the pick spot
        back = put + _jline(put[-1], q_above) + list(reversed(head + bez if at_home else lift_qs))
    join(out, human_timing(model, back, egg_after))
    t_up_again = t_released + 0.6 * (out[-1][0] - t_released)
    ev.append((t_released + 0.25 * (out[-1][0] - t_released), "fist"))      # off the egg: the hand closes
    join(out, [(RETURN_S, q_start.copy() if at_home else home)])
    ev.append((max(t_up_again, out[-1][0] - RETURN_S - finger_move_s(model, "fist", "open")), "open"))

    # ---- checks: table always; the egg until the grasp and after the release (in between it is in the hand). A
    # failed check tries the next grasp pose (a put-back egg lies a bit differently: the best pose may touch the table)
    try:
        _check_pick(model, out, ev, hand_now, egg, egg_after, t_grasp, t_released)
    except RuntimeError:
        if tries is not None or used + 1 >= min(len(cands), PICK_GRASP_CANDIDATES):   # (quick probes: no retry)
            raise
        if last is None:                        # same start poses again, so the candidate list is the same
            _LAST_GRASP.pop(model.side, None)
        else:
            _LAST_GRASP[model.side] = last
        return _plan_pick(model, q_start, egg, info=info, hand_now=hand_now, quick=quick, egg_axis=egg_axis,
                          tries=tries, skip=used + 1, _from_ready=_from_ready, _via_ready=_via_ready)

    c_palm, ax_palm, _ = pinch_frame(model, "pinch")
    long_axis = model.palm(q_grasp)[:3, :3] @ ax_palm                       # the egg lies ALONG the pinch (by its ends)
    if info is not None:
        info.update(touch_end=t_touch, t_near=t_near, hand=ev, lift_check_t=t_lift_check, lift_start_t=t_up, egg_at=egg,
                    release_t=t_release, egg_yaw=float(math.atan2(long_axis[1], long_axis[0])), task="pick")
    return out, max(w1, w2)


def plan_pick_centred(model, q_start, egg, info=None, hand_now="open", quick=False):
    """plan_pick for an egg that does not lie there yet (the virtual egg is placed along the pinch): the pinch direction
    is moved to the middle of the range of directions this hand can pick at that spot, so the egg - put back, it
    turns a little - can still be picked as it lies next time (at the edge of the range it could not)."""
    _PLACE.pop(model.side, None)                # a new egg: no put-back spot yet (the probes below must not use one)
    _PUT_BIAS.pop(model.side, None)
    out = plan_pick(model, q_start, egg, info=info, hand_now=hand_now, quick=quick)
    if info is None or "egg_yaw" not in info:
        return out
    y0, keep = info["egg_yaw"], _LAST_GRASP.get(model.side)        # the grasp just found seeds the probes

    found = {}

    def ok(k):                                 # plan for the pinch direction y0 + k steps (kept for the end)
        yaw = y0 + k * step
        i = {}
        try:
            found[k] = (plan_pick(model, q_start, egg, info=i, hand_now=hand_now, quick=True,
                                  tries=PICK_YAW_PROBE_TRIES, egg_axis=np.array([math.cos(yaw), math.sin(yaw), 0.0])),
                        i, _LAST_GRASP.get(model.side))
            return True
        except RuntimeError:
            return False
    step, lo, hi = math.radians(PICK_YAW_PROBE_DEG), 0, 0
    while lo > -PICK_YAW_PROBE_N and ok(lo - 1):
        lo -= 1
    while hi < PICK_YAW_PROBE_N and ok(hi + 1):
        hi += 1
    mid = (lo + hi) // 2
    if mid != 0:                                # the probes were quick (few IK starts): plan the chosen one fully
        out, info2, _LAST_GRASP[model.side] = found[mid]
        yaw = y0 + mid * step
        full = {}
        try:
            out = plan_pick(model, q_start, egg, info=full, hand_now=hand_now, quick=quick,
                            egg_axis=np.array([math.cos(yaw), math.sin(yaw), 0.0]))
            info2 = full
        except RuntimeError:
            pass
        info.update(info2)
    else:
        _LAST_GRASP[model.side] = keep
    _PLACE[model.side] = (np.array(egg, dtype=float), info["egg_yaw"])
    return out


def plan_pick_new(model, q_start, egg, info=None, hand_now="open"):
    """a new egg, planned fast (the arm is moving: re-plan on the move) - no direction probes; its put-back spot and
    direction are this first pick's"""
    _PLACE.pop(model.side, None)
    _PUT_BIAS.pop(model.side, None)
    out = plan_pick(model, q_start, egg, info=info, hand_now=hand_now, quick=True)
    if info is not None and "egg_yaw" in info:
        _PLACE[model.side] = (np.array(egg, dtype=float), info["egg_yaw"])
    return out
