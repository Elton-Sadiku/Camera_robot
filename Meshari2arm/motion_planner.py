"""Planning the motion: the least-movement rise to READY, the path to the egg and back (joint-space
transport + straight poke along the finger), human-like minimum-jerk timing, the finger events,
and the table / egg safety checks."""
import math
import numpy as np

from pxr import UsdGeom, UsdPhysics

from touch_settings import *  # noqa: F401,F403
from arm_model import rot_axis

def best_ik(model, target, seeds, n_random=40, egg=None, shape="open"):
    """IK from the given start poses (+ fixed pseudo-random ones); best = reaches the point, keeps the rest of the
    hand off the egg and the table (when egg is given), finger down, near seeds[0]."""
    rng = np.random.default_rng(7)
    starts = [np.array(s, dtype=float) for s in seeds] + [rng.uniform(model.lo, model.hi) for _ in range(n_random)]
    best, best_score, best_err = None, None, 1e9
    Q, E = model.ik_batch(np.array(starts), target, iters=200)   # all start poses at once
    for s, q, e in zip(starts, Q, E):
        e = float(e)
        down = model.tip(q)[1][2]                       # -1 = finger points straight down
        reaches = e < 0.003
        rank = 0.01 * (1.0 + down) + POSTURE_WEIGHT * float(np.linalg.norm(q - starts[0]))
        if egg is not None and reaches:
            rank += 100.0 * collision_cost(model, q, egg, shape)
            egg_gap, table_gap = gaps(model, q, egg, shape)   # when there is a choice: more room is better
            rank -= 1.0 * min(egg_gap, 0.015) + 0.3 * min(table_gap, 0.04)
        score = (not reaches, e if not reaches else rank)   # reaching the point always comes first
        if best_score is None or score < best_score:
            best, best_score, best_err = q, score, e
    return best, best_err


def joint_speeds():
    """Speed limit of each arm joint, rad/s (ARM_JOINTS order)."""
    return np.radians([JOINT_SPEED_DEG.get(n, MAX_JOINT_SPEED_DEG) for n in ARM_JOINTS])


def line_path(model, a, b, qa, qb, speed):
    """Fingertip on the straight line a->b at about `speed` m/s (smooth start and stop); each point starts from the
    joint blend qa->qb, refined by IK. Slower where needed so no joint exceeds MAX_JOINT_SPEED_DEG.
    Returns (list of (time from 0, q)) and the largest fingertip error on the line."""
    dist = float(np.linalg.norm(b - a))
    n = max(10, int(math.ceil(dist / 0.005)))             # a point every 5 mm of fingertip travel
    q, qs, worst = qa.copy(), [], 0.0
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * k / n)          # smooth start and stop
        guess = 0.5 * (q + (qa + s * (qb - qa)))          # stay close to the last pose AND the planned posture
        q, e = model.ik(guess, a + s * (b - a), iters=40)
        worst = max(worst, e)
        qs.append(q.copy())
    slowest = float((np.abs(np.diff(np.vstack([qa] + qs), axis=0)) / joint_speeds()).max())   # s per point
    dur = max(MIN_SEGMENT_S, dist / speed, n * slowest)
    return [(dur * k / n, qk) for k, qk in enumerate(qs, 1)], worst


import builtins  # noqa: E402

# side + settings -> (ready point, ready pose, fixed lift path). Kept on builtins so it survives the next Run in the
# Script Editor: it takes a few seconds and is the same every time, so only the first Run computes it.
_READY = builtins.__dict__.setdefault("_meshari_ready_cache", {})


def _ready_cache_file():
    import os
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:                                   # pasted into the Script Editor: no __file__
        here = os.path.expanduser("~/Desktop/camera/Camera1/Task2/Meshari2arm")
    return os.path.join(here, "ready_cache.json")


def min_motion_lift(model):
    """Arms down -> READY with as little movement as possible (see READY_MIN_MOTION). Returns (ready, q_ready, lift)
    like the old rise, or None (no scipy / nothing found) -> the caller uses the old rise."""
    import hashlib
    import json
    import os
    home = np.zeros(len(ARM_JOINTS))
    rise_shape = ("open", "fist") if CONTROL_HAND else "open"     # the hand closes on the way up: check both
    r0, t0_ = model.hand(np.zeros(len(ARM_JOINTS)), rise_shape)
    inv0 = np.linalg.inv(model.palm(np.zeros(len(ARM_JOINTS))))
    both = (inv0[:3, :3] @ np.vstack([r0[::max(1, len(r0) // 250)], t0_[::4]]).T).T + inv0[:3, 3]
    sub = both

    def hand_pts(q):
        T = model.palm(q)
        return (T[:3, :3] @ sub.T).T + T[:3, 3]

    def keepout(q):            # >= 0: every point is above the table (+ margin) OR behind the near edge (+ margin)
        p = np.vstack([hand_pts(q), link_points(model, q)])
        a = p[:, 2] - TABLE_TOP - READY_KEEPOUT
        b = p[:, 1] - (TABLE_NEAR_EDGE_Y + READY_KEEPOUT)
        return np.logaddexp(200.0 * a, 200.0 * b) / 200.0    # smooth max(a, b)

    tip_home_x = model.tip(home)[0][0]

    def end_ok(q):             # >= 0: READY conditions
        h = hand_pts(q)
        tip = model.tip(q)[0]
        return np.concatenate([h[:, 2] - TABLE_TOP - READY_HAND_ABOVE_TABLE,
                               [TABLE_NEAR_EDGE_Y + READY_BEHIND_EDGE - tip[1],
                                READY_SIDE_RANGE - abs(tip[0] - tip_home_x)],     # in front of its own shoulder
                               TABLE_WIDTH / 2 - 0.05 - np.abs(h[:, 0] - TABLE_CENTER_X)])

    def lift_poses(mid, q_ready, rnd):
        """home -> mid -> READY in joint space (each joint straight), the corner at mid rounded by `rnd` (share of
        each side) so there is no stop; a pose every <= 1 deg. None if it fails the table / READY checks."""
        c0, c2 = mid * (1 - rnd), mid + rnd * (q_ready - mid)
        out = []
        for i, (qa, qb) in enumerate(((home, c0), (c2, q_ready))):
            n = max(2, int(math.ceil(np.degrees(np.abs(qb - qa).max()))))
            out += [qa + (qb - qa) * k / n for k in range(0 if i == 0 else 0, n + 1)]
            if i == 0 and rnd > 0:
                m = max(2, int(math.ceil(np.degrees(np.abs(c2 - c0).max()) * 2)))
                out += [(1 - t) ** 2 * c0 + 2 * (1 - t) * t * mid + t ** 2 * c2 for t in (k / m for k in range(1, m))]
        if min(gaps(model, q, FAR_AWAY, rise_shape)[1] for q in out) < TABLE_CLEARANCE or end_ok(q_ready).min() < -1e-3:
            return None
        return out

    geo = np.concatenate([np.concatenate([np.ravel(J0), np.ravel(J1)]) for J0, _, J1 in model.links]
                         + [model.lo, model.hi, model.T_base.ravel(), model.tip_local[:3]])
    key = model.side + "-" + hashlib.sha1(json.dumps(
        [np.round(geo, 6).tolist(), [a for _, a, _ in model.links], TABLE_TOP, TABLE_NEAR_EDGE_Y, TABLE_CENTER_X,
         TABLE_WIDTH, READY_BEHIND_EDGE, READY_HAND_ABOVE_TABLE, READY_PATH_WEIGHT, READY_KEEPOUT, READY_SIDE_RANGE,
         READY_SIDE_WEIGHT, len(sub)]
    ).encode()).hexdigest()[:16]
    path = _ready_cache_file()
    try:
        with open(path) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        mid, q_ready = (np.radians(np.array(v, dtype=float)) for v in cache[key][:2])
        rnd = float(cache[key][2])
    else:
        try:
            from scipy.optimize import minimize
        except ImportError:
            print("[touch egg] no scipy - the old rise is used", flush=True)
            return None
        print(f"[touch egg] {model.side} arm: optimising the rise with the least movement (once, ~1 min) ...",
              flush=True)
        n_seg = 10
        tip0 = model.tip(home)[0]

        def seg(qa, qb):
            return [qa + (qb - qa) * (0.5 - 0.5 * math.cos(math.pi * i / n_seg)) for i in range(1, n_seg + 1)]

        outward = 1.0 if model.T_base[0, 3] > TABLE_CENTER_X else -1.0      # left arm: +X is away from the body
        side0 = outward * tip0[0]

        def side_out(q):         # how far fingertip / wrist / elbow are out to the side, beyond where the hand hangs
            p = np.vstack([link_points(model, q)[3:], model.tip(q)[0]])
            return outward * p[:, 0] - side0

        def cost(x):
            a, b = x[:7], x[7:]
            d = np.concatenate([a, b - a])
            ta, tb = model.tip(a)[0], model.tip(b)[0]
            tip_path = math.sqrt(((ta - tip0) ** 2).sum() + 1e-6) + math.sqrt(((tb - ta) ** 2).sum() + 1e-6)
            # a human raises the hand IN FRONT of the body, not out to the side like a wing: penalise the largest
            # sideways excursion of hand / wrist / elbow along the way (smooth max)
            out = np.concatenate([side_out(q) for q in seg(home, a)[::2] + seg(a, b)[::2]])
            excursion = float(np.logaddexp.reduce(40.0 * out) / 40.0)
            return float(np.sqrt(d * d + 1e-3).sum()) + READY_PATH_WEIGHT * tip_path + \
                READY_SIDE_WEIGHT * max(excursion, 0.0)

        cons = [{"type": "ineq", "fun": lambda x: np.concatenate([keepout(q) for q in seg(home, x[:7]) + seg(x[:7], x[7:])])},
                {"type": "ineq", "fun": lambda x: end_ok(x[7:])}]
        lo2, hi2 = np.tile(model.lo, 2), np.tile(model.hi, 2)
        rng = np.random.default_rng(3)
        starts = [np.concatenate([0.5 * g, g]) for g in (rng.uniform(model.lo, model.hi) * 0.6 for _ in range(10))]
        other = "Left" if model.side == "Right" else "Right"     # the arms are mirror images: also start from the
        for k, v in cache.items():                                 # other arm's solutions, mirrored (all angles negated)
            if k.startswith(other + "-"):
                g_mid, g_end = (-np.radians(np.array(x, dtype=float)) for x in v[:2])
                starts.append(np.clip(np.concatenate([g_mid, g_end]), lo2, hi2))
        for up in (0.06, 0.10):          # also start from READY poses like the old rise (in front of the shoulder)
            g, e = best_ik(model, np.array([tip_home_x, TABLE_NEAR_EDGE_Y + READY_BEHIND_EDGE, TABLE_TOP + up]),
                           [home])
            if e < 0.003:
                starts.append(np.concatenate([0.5 * g, g]))
        found = []
        for s in starts:
            r = minimize(cost, np.clip(s, lo2, hi2), method="SLSQP", bounds=list(zip(lo2, hi2)), constraints=cons,
                         options={"maxiter": 400, "ftol": 1e-8})
            if min(c["fun"](r.x).min() for c in cons) > -1e-3:
                found.append((cost(r.x), np.clip(r.x[:7], model.lo, model.hi), np.clip(r.x[7:], model.lo, model.hi)))
        chosen = None
        for _, mid, q_ready in sorted(found, key=lambda f: f[0]):        # least movement first
            for rnd in LIFT_CORNER:
                if lift_poses(mid, q_ready, rnd) is not None:
                    chosen = (mid, q_ready, rnd)
                    break
            if chosen:
                break
        if chosen is None:
            print(f"[touch egg] {model.side} arm: no least-movement rise passes the table check - the old rise is "
                  f"used", flush=True)
            return None
        mid, q_ready, rnd = chosen
        cache[key] = [np.degrees(mid).round(4).tolist(), np.degrees(q_ready).round(4).tolist(), rnd]
        try:
            with open(path, "w") as f:
                json.dump(cache, f, indent=1)
        except OSError as e:
            print(f"[touch egg] could not save {path}: {e}", flush=True)

    qs = lift_poses(mid, q_ready, rnd)
    if qs is None:
        print(f"[touch egg] {model.side} arm: the saved least-movement rise fails the table check - the old rise "
              f"is used", flush=True)
        return None
    lift = human_timing(model, qs, FAR_AWAY)[1:]             # (time, q) from the first pose after home, like line_path
    turn = float(np.degrees(np.abs(np.diff(np.array(qs), axis=0)).sum()))
    print(f"[touch egg] {model.side} arm rises with the least movement: {turn:.0f} deg of joint turning, "
          f"{lift[-1][0]:.1f} s", flush=True)
    return model.tip(q_ready)[0], q_ready, lift


def ready_and_lift(model):
    """The FIXED part of every motion: arms down (all joints 0) -> READY pose above the table's near edge.
    It does not depend on the egg, so the arm always rises the same way and never sweeps into the table."""
    key = ("v5", model.side, TABLE_TOP, TABLE_NEAR_EDGE_Y, READY_BEHIND_EDGE, READY_ABOVE_TABLE, FAST_SPEED,
           MAX_JOINT_SPEED_DEG, tuple(sorted(JOINT_SPEED_DEG.items())),
           READY_HAND_ABOVE_TABLE, READY_MIN_MOTION, READY_PATH_WEIGHT, READY_KEEPOUT, READY_SIDE_RANGE,
           READY_SIDE_WEIGHT)
    if key not in _READY and READY_MIN_MOTION:
        r = min_motion_lift(model)
        if r is not None:
            _READY[key] = r
    if key not in _READY:
        home = np.zeros(len(ARM_JOINTS))
        tip_home = model.tip(home)[0]
        outward = 1.0 if model.T_base[0, 3] > 0.13 else -1.0       # left arm: +X, right arm: -X
        found = False
        for side_shift in (0.0, 0.1, 0.2, 0.3):                     # fixed order -> always the same READY
            for up in (READY_ABOVE_TABLE, 0.10, 0.06):
                ready = np.array([tip_home[0] + outward * side_shift, TABLE_NEAR_EDGE_Y + READY_BEHIND_EDGE,
                                  TABLE_TOP + up])
                q_ready, err = best_ik(model, ready, [home])
                # the WHOLE hand (not only the fingertip) must be well above the table height here
                if err < 0.003 and float(np.vstack(model.hand(q_ready))[:, 2].min()) - TABLE_TOP >= READY_HAND_ABOVE_TABLE:
                    found = True
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f"no reachable READY point for the {model.side} arm: "
                               f"change READY_BEHIND_EDGE / READY_ABOVE_TABLE")
        lift, _ = line_path(model, tip_home, ready, home, q_ready, FAST_SPEED)
        _READY[key] = (ready, q_ready, lift)
    return _READY[key]


def link_points(model, q):
    """World positions of every arm joint (shoulder ... wrist) and the fingertip."""
    T, pts = model.T_base, []
    for (J0, axis, J1inv), a in zip(model.links, q):
        T = T @ J0 @ rot_axis(axis, a) @ J1inv
        pts.append(T[:3, 3])
    pts.append(model.tip(q)[0])
    return np.array(pts)


def gaps(model, q, egg, shape="open"):
    """(gap between the egg and the hand WITHOUT the touching fingertip, gap between the table top and the lowest
    hand / arm point that is over the table), metres; negative = inside. The egg is a sphere of EGG_RADIUS.
    shape = the hand shape (or shapes while the fingers move) at that moment."""
    rest, tip = model.hand(q, shape)
    d = rest - egg                                       # lying egg: round EGG_RADIUS sideways, EGG_HALF_HEIGHT up
    f = np.sqrt((d[:, 0] ** 2 + d[:, 1] ** 2) / EGG_RADIUS ** 2 + d[:, 2] ** 2 / EGG_HALF_HEIGHT ** 2)
    egg_gap = float((f.min() - 1.0) * EGG_HALF_HEIGHT)   # ~ distance to the egg surface (under-estimates sideways)
    pts = np.vstack([rest, tip, link_points(model, q)])
    over = pts[(pts[:, 1] < TABLE_NEAR_EDGE_Y + TABLE_EDGE_MARGIN)
               & (np.abs(pts[:, 0] - TABLE_CENTER_X) < TABLE_WIDTH / 2 + TABLE_EDGE_MARGIN)]
    table_gap = float(over[:, 2].min()) - TABLE_TOP if len(over) else 9.0
    return egg_gap, table_gap


def collision_cost(model, q, egg, shape="open"):
    """0 when the hand keeps EGG_CLEARANCE from the egg and TABLE_CLEARANCE from the table, else how far it is in."""
    egg_gap, table_gap = gaps(model, q, egg, shape)
    return max(0.0, EGG_CLEARANCE - egg_gap) + max(0.0, TABLE_CLEARANCE - table_gap)


def path_gaps(model, path, egg, shape_at=None):
    """Smallest egg gap and table gap over a whole path. shape_at(t) = the hand shape(s) at time t (default open)."""
    g = np.array([gaps(model, q, egg, shape_at(t) if shape_at else "open") for t, q in path])
    return float(g[:, 0].min()), float(g[:, 1].min())


def join(out, seg):
    """Append a segment (times from 0) to a path (absolute times)."""
    t0 = out[-1][0]
    out.extend((t0 + t, q) for t, q in seg)


def reverse(seg, q_end):
    """The same segment played backwards, ending at q_end (the pose before the segment)."""
    t_end = seg[-1][0]
    return [(t_end - t, q) for t, q in reversed(seg[:-1])] + [(t_end, q_end)]


def check_path(model, path, egg, shape_at=None):
    egg_gap, table_gap = path_gaps(model, path, egg, shape_at)
    if table_gap < TABLE_CLEARANCE:
        raise RuntimeError(f"the planned path would bring the hand/arm {1000 * table_gap:.0f} mm from the table top "
                           f"(minimum {1000 * TABLE_CLEARANCE:.0f} mm) - not moving")
    if egg_gap < EGG_PATH_CLEARANCE:
        raise RuntimeError(f"the planned path would bring the palm / other fingers {1000 * egg_gap:.1f} mm from the "
                           f"egg (minimum {1000 * EGG_PATH_CLEARANCE:.0f} mm) - not moving")


def home_path(model, q_start, egg, info=None, hand_now="fist"):
    """From any pose (e.g. one held when the egg disappeared): straight line to READY, then the fixed lift
    backwards down to arms-down. `egg` = an egg the hand must keep clear of on the way. The hand closes to a fist
    on the way (CONTROL_HAND) and opens at home; info gets "hand" (the finger events)."""
    ready, q_ready, lift = ready_and_lift(model)
    home = np.zeros(len(ARM_JOINTS))
    use_hand = CONTROL_HAND and bool(model.finger_motors)
    first, err = line_path(model, model.tip(q_start)[0], ready, q_start, q_ready, FAST_SPEED)
    out = [(0.0, q_start.copy())]
    join(out, first)
    join(out, reverse(lift, home))
    join(out, [(RETURN_S, home)])
    ev = [(0.0, "fist"), (out[-1][0], "open")] if use_hand else []
    check_path(model, out, np.array(egg, dtype=float),
               shape_timeline(model, ev, hand_now if use_hand else "open") if use_hand else None)
    if info is not None:
        info["hand"] = ev
    return out


def rounded_route(points, step=0.005):
    """Fingertip samples along the polyline `points` with every inner corner rounded (quadratic Bezier,
    CORNER_RADIUS before and after it) - one smooth hand path. Returns [(position, segment k, fraction u)]."""
    P = [np.array(p, dtype=float) for p in points]
    seg = [P[k + 1] - P[k] for k in range(len(P) - 1)]
    L = [float(np.linalg.norm(v)) for v in seg]
    D = [v / l if l > 1e-9 else np.zeros(3) for v, l in zip(seg, L)]
    r = [0.0] + [min(CORNER_RADIUS, 0.4 * L[k - 1], 0.4 * L[k]) for k in range(1, len(P) - 1)] + [0.0]
    out = [(P[0], 0, 0.0)]

    def frac(p, k):
        return float(np.clip(np.dot(p - P[k], D[k]) / max(L[k], 1e-9), 0.0, 1.0))

    for k in range(len(seg)):
        a, b = P[k] + r[k] * D[k], P[k + 1] - r[k + 1] * D[k]        # straight part of this segment
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [(a + (b - a) * i / n, k, frac(a + (b - a) * i / n, k)) for i in range(1, n + 1)]
        if k + 1 < len(seg) and r[k + 1] > 0:                          # the rounded corner at P[k+1]
            c0, c1, c2 = b, P[k + 1], P[k + 1] + r[k + 1] * D[k + 1]
            n = max(2, int(math.ceil(2 * r[k + 1] / step)))
            for i in range(1, n + 1):
                t = i / n
                p = (1 - t) ** 2 * c0 + 2 * (1 - t) * t * c1 + t ** 2 * c2
                kk = k if t < 0.5 else k + 1
                out.append((p, kk, frac(p, kk)))
    return out


def follow_route(model, route, keyq):
    """IK along the samples; each starts between the last pose and the planned posture (keyframe blend)."""
    q, qs, worst = keyq[0].copy(), [], 0.0
    for p, k, u in route[1:]:
        guess = 0.5 * (q + (keyq[k] + u * (keyq[k + 1] - keyq[k])))
        q, e = model.ik(guess, p, iters=40)
        worst = max(worst, e)
        qs.append(q.copy())
    return [keyq[0].copy()] + qs, worst


def human_timing(model, qs, touch):
    """Times for the poses qs (fingertip moving towards / away from `touch`) like a human reach: ONE minimum-jerk
    movement (Flash & Hogan 1985) - a single smooth bell of speed, zero speed and acceleration at both ends, no
    stops on the way. The path is measured in "effort" u: every step counts the time it would need at the highest
    allowed speed (fingertip FAST_SPEED, SLOW_SPEED close to the egg; every arm joint its JOINT_SPEED_DEG /
    MAX_JOINT_SPEED_DEG), and u follows the minimum-jerk curve in time. The duration is chosen so that even at the
    bell's peak no limit is exceeded, so the hand slows down by itself near the egg and where the arm swings.
    Returns [(time, q)] starting at 0."""
    qs = [np.array(q) for q in qs]
    if len(qs) < 2:
        return [(0.0, qs[0])]
    tips = model.tip_batch(np.array(qs))[0]
    ds = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    d = 0.5 * (np.linalg.norm(tips[1:] - touch, axis=1) + np.linalg.norm(tips[:-1] - touch, axis=1))
    x = np.clip((d - SLOW_NEAR) / (SLOW_FAR - SLOW_NEAR), 0.0, 1.0)
    vlim = SLOW_SPEED + (FAST_SPEED - SLOW_SPEED) * x * x * (3 - 2 * x)        # smooth slow -> fast
    step_t = np.maximum(ds / vlim, (np.abs(np.diff(np.array(qs), axis=0)) / joint_speeds()).max(axis=1))
    if len(step_t) > 12:                                    # smooth the effort, so the speed does not jitter where the
        k = np.ones(11) / 11.0                              # hand limit and a joint limit take turns; then make sure
        sm = np.convolve(np.pad(step_t, 5, mode="edge"), k, mode="valid")   # no step is faster than its limit
        step_t = np.maximum(sm, step_t)
    u = np.concatenate([[0.0], np.cumsum(step_t)])          # effort along the path (s at full allowed speed)
    if u[-1] < 1e-9:
        return [(0.0, qs[0])] + [(MIN_SEGMENT_S * k / (len(qs) - 1), q) for k, q in enumerate(qs[1:], 1)]
    T = max(MIN_SEGMENT_S, 1.875 * u[-1])                   # min-jerk peak rate = 1.875 x the mean -> = the limits
    tau = np.linspace(0.0, 1.0, 2001)
    sig = tau ** 3 * (10 - 15 * tau + 6 * tau * tau)        # minimum-jerk progress 0 -> 1
    t = T * np.interp(u / u[-1], sig, tau)
    out = [(float(t[0]), qs[0])]
    for i in range(1, len(qs)):                             # more points where they are far apart in time (at the slow
        n = int(math.ceil((t[i] - t[i - 1]) / 0.03))        # start / end), so the linear steps between them do not
        for k in range(1, n):                               # show as a creep at constant speed
            uk = u[i - 1] + (u[i] - u[i - 1]) * k / n
            out.append((float(T * np.interp(uk / u[-1], sig, tau)), qs[i - 1] + (qs[i] - qs[i - 1]) * k / n))
        out.append((float(t[i]), qs[i]))
    return out


def finger_move_s(model, a, b):
    """Seconds the O6 motors need to go from hand shape a to hand shape b (FINGER_SPEED_DEG)."""
    d = [abs(HAND_SHAPES[a].get(m, 0) - HAND_SHAPES[b].get(m, 0)) / 100.0 * abs(closed)
         for m, (_, closed) in model.finger_motors.items()]
    return max(d + [0.0]) / FINGER_SPEED_DEG


def shape_timeline(model, events, start):
    """events [(time, hand shape)] -> shape_at(t): the shape at time t; while the fingers move from one shape to
    the next, BOTH (the hand is somewhere in between, so both must keep clear)."""
    spans, prev = [], start
    for t, shp in events:
        spans.append((t, t + finger_move_s(model, prev, shp), prev, shp))
        prev = shp

    def shape_at(t):
        cur = start
        for t0, t1, a, b in spans:
            if t < t0:
                break
            cur = (a, b) if (t < t1 and a != b) else b
        return cur
    return shape_at


def plan(model, q_start, egg, dt=0.05, info=None, hand_now="open", quick=False):
    """Joint-angle path (list of (time, q)) to touch the egg - from arms-down up through READY (the same rise every
    time) to a point just above the egg, a short stop while the index finger opens, in along the finger, a short
    touch, back out, the index closes, and the same way back to arms-down. The hand is a FIST while the arm moves
    (CONTROL_HAND): the closed fingers leave room to come close to the table; only the index opens at the egg.
    From a held pose it goes to the egg directly (or through READY). info gets "touch_end" and "hand" (the finger
    events [(time, shape)]); hand_now = the hand shape at the start."""
    ready, q_ready, lift = ready_and_lift(model)
    egg = np.array(egg, dtype=float)
    use_hand = CONTROL_HAND and bool(model.finger_motors)
    s_move, s_touch = ("fist", "point") if use_hand else ("open", "open")
    if not use_hand:
        hand_now = "open"
    touch = egg + [0.0, 0.0, TOUCH_ABOVE_CENTER]
    q_touch, err = best_ik(model, touch, [q_start, q_ready] if quick else [q_ready],
                           n_random=TOUCH_IK_TRIES_QUICK if quick else TOUCH_IK_TRIES, egg=egg, shape=s_touch)
    if err > MAX_TOUCH_ERROR:
        raise RuntimeError(f"egg out of reach for the {model.side} arm: error {100 * err:.1f} cm "
                           f"(egg x={egg[0]:.3f} y={egg[1]:.3f} z={egg[2]:.3f})")
    egg_gap, table_gap = gaps(model, q_touch, egg, s_touch)
    if egg_gap < EGG_CLEARANCE or table_gap < TABLE_CLEARANCE:
        raise RuntimeError(f"no touch pose for the {model.side} arm that keeps the rest of the hand off the egg/table "
                           f"(egg gap {1000 * egg_gap:.0f} mm, table gap {1000 * table_gap:.0f} mm) - not moving")

    home = np.zeros(len(ARM_JOINTS))
    at_home = float(np.max(np.abs(q_start))) < math.radians(HOME_TOLERANCE_DEG)

    def assemble(route, home_route, start_shape, h):
        """ONE continuous reach along `route` (to the egg) and back along `home_route` reversed, timed like a human
        reach; the fingers move WHILE the arm moves (no stops): fist from the start, the index straightens on the
        way so that it is straight FINGER_LEAD_S before the hand is above the egg, closes again as soon as the
        fingertip has left the egg, and the hand opens while the arm comes down, open when it arrives. Checked."""
        out = human_timing(model, route, touch)                                  # the reach, in along the finger
        d_all = np.linalg.norm(model.tip_batch(np.array([q for _, q in out]))[0] - touch, axis=1)
        t_near = out[next((i for i, x in enumerate(d_all) if x <= h + 0.02), len(d_all) - 1)][0]
        keep_point = use_hand and start_shape == s_touch     # re-planned on the move with the index already out:
        ev = [(0.0, s_touch if keep_point else s_move)]      # it stays out until the touch (no fist near the egg)
        if use_hand and not keep_point:
            d = np.linalg.norm(model.tip_batch(np.array([q for _, q in out]))[0] - touch, axis=1)
            i_near = next((i for i, x in enumerate(d) if x <= h + 0.02), len(d) - 1)
            t_near = out[i_near][0]                                              # the hand is above the egg here
            t_fist = finger_move_s(model, start_shape, s_move)
            t_open = t_near - FINGER_LEAD_S - finger_move_s(model, s_move, s_touch)
            if t_open < t_fist:                       # too short a reach to do both on the move: wait there a moment
                wait = t_fist - t_open
                out = out[:i_near + 1] + [(t + wait, q) for t, q in out[i_near:]]
                t_open = t_fist
            ev.append((t_open, s_touch))                                         # the index straightens on the way
        join(out, [(HOLD_S, out[-1][1].copy())])                                 # the touch
        t_touch = out[-1][0]
        back = human_timing(model, [out[-1][1]] + home_route[::-1][1:], touch)   # back exactly the way from home
        if use_hand:
            d = np.linalg.norm(model.tip_batch(np.array([q for _, q in back]))[0] - touch, axis=1)
            i_off = next((i for i, x in enumerate(d) if x >= 0.02), len(d) - 1)
            ev.append((t_touch + back[i_off][0], s_move))                        # off the egg: the index closes
        join(out, back)
        join(out, [(RETURN_S, q_start.copy() if at_home else home)])             # last small correction
        if use_hand:
            t_close_done = ev[-1][0] + finger_move_s(model, s_touch, s_move)
            ev.append((max(t_close_done, out[-1][0] - RETURN_S - finger_move_s(model, s_move, "open")), "open"))
        check_path(model, out, egg, shape_timeline(model, ev, start_shape))
        return out, ev, t_touch, t_near

    # the last part comes in ALONG the finger (like poking): the rest of the hand stays behind / above the fingertip
    finger = model.tip(q_touch)[1]
    back = -finger if finger[2] < -0.2 else np.array([0.0, 0.0, 1.0])   # finger nearly flat: come from above
    result, worst, why = None, 0.0, ""
    lift_qs = [home] + [q for _, q in lift]
    lift_tips = model.tip_batch(np.array(lift_qs))[0]
    c = next((i for i, p in enumerate(lift_tips) if np.linalg.norm(p - ready) <= LIFT_CUT), len(lift_qs) - 1)
    for h in (APPROACH_HEIGHT, 0.75 * APPROACH_HEIGHT, 0.5 * APPROACH_HEIGHT):
        above = touch + h * back
        q_above, e_above = best_ik(model, above, [q_touch, q_ready], n_random=20, egg=egg,
                                   shape=(s_move, s_touch) if use_hand else "open")
        # the rise from arms-down is the FIXED one; only from LIFT_CUT before READY on it turns towards the egg, in one
        # smooth path (corners rounded) over to above the egg and in along the finger
        route2, w2 = follow_route(model, rounded_route([above, touch]), [q_above, q_touch])   # in along the finger
        if JOINT_SPACE_TRANSPORT:
            # transport like a human arm: all joints together on ONE smooth curve in joint space (cubic Bezier) from
            # where the fixed rise turns off, past the READY posture, to the pose above the egg - arriving already
            # in the direction of the poke, so the hand flows into it without a corner
            app = route2[min(5, len(route2) - 1)] - q_above
            app = app / max(np.linalg.norm(app), 1e-9)
            P0, P1, P3 = lift_qs[c], q_ready, q_above
            P2 = P3 - 0.3 * np.linalg.norm(P3 - P1) * app
            n = max(10, int(math.ceil(np.degrees(np.abs(P3 - P0).max()) / 0.7)))
            bez = [(1 - b) ** 3 * P0 + 3 * (1 - b) ** 2 * b * P1 + 3 * (1 - b) * b * b * P2 + b ** 3 * P3
                   for b in (k / n for k in range(n + 1))]
            home_route = lift_qs[:c] + [np.clip(q, model.lo, model.hi) for q in bez] + route2[1:]
            w = w2
        else:
            qs, w = follow_route(model, rounded_route([lift_tips[c], ready, above, touch]),
                                 [lift_qs[c], q_ready, q_above, q_touch])
            home_route = lift_qs[:c] + qs
        worst = max(e_above, w)
        if worst > PATH_TOLERANCE:
            why = f"fingertip would leave its path by {1000 * worst:.0f} mm"
            continue
        routes = [home_route] if at_home else []
        if not at_home:                 # held pose: straight to the egg, else back through READY
            p0 = model.tip(q_start)[0]
            for pts, keyq in (([p0, above, touch], [q_start, q_above, q_touch]),
                              ([p0, ready, above, touch], [q_start, q_ready, q_above, q_touch])):
                r, e = follow_route(model, rounded_route(pts), keyq)
                if e <= PATH_TOLERANCE:
                    routes.append(r)
        for r in routes:
            try:
                result = assemble(r, home_route, hand_now, h)
                break
            except RuntimeError as e:
                why = str(e)
        if result is not None:
            break
    if result is None:
        raise RuntimeError(f"no clean path to the egg for the {model.side} arm ({why}) - not moving")
    out, ev, t_touch, t_near = result
    if info is not None:
        info["touch_end"] = t_touch
        info["t_near"] = t_near            # from here on the hand is above the egg (it may hide it from the camera)
        info["hand"] = ev if use_hand else []
    return out, worst


def sample(path, t):
    if t >= path[-1][0]:
        return path[-1][1]
    for (t0, q0), (t1, q1) in zip(path, path[1:]):
        if t0 <= t <= t1:
            s = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            if t1 - t0 > 1.5:                       # the long hold / return segments: smooth
                s = 0.5 - 0.5 * math.cos(math.pi * s)
            return q0 + s * (q1 - q0)
    return path[-1][1]


def choose_side(stage, egg):
    if ARM in ("Right", "Left"):
        return ARM
    cache, xs = UsdGeom.XformCache(), {}
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in ("Right_Blade", "Left_Blade"):
            b1 = UsdPhysics.Joint(p).GetBody1Rel().GetTargets()[0]
            xs[p.GetName().split("_")[0]] = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b1)).ExtractTranslation()
    return min(xs, key=lambda s: (xs[s][0] - egg[0]) ** 2 + (xs[s][1] - egg[1]) ** 2)
