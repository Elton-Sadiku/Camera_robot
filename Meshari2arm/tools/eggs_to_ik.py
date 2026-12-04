"""Reads eggs.yaml (tools/record_eggs.py, or written by hand) and computes the arm's 7 joint angles for every egg
with inverse kinematics - the same IK and the same safety checks (table, egg, safe joint ranges) as the robot uses.
Writes eggs_ik.yaml: per egg the side, the joint angles in degrees and where the arm's end point lands.

  ~/isaacsim/python.sh tools/eggs_to_ik.py                  (eggs.yaml -> eggs_ik.yaml, end point = pinch)
  ~/isaacsim/python.sh tools/eggs_to_ik.py tip               (end point = index fingertip, as the touch task)
  ~/isaacsim/python.sh tools/eggs_to_ik.py pinch in.yaml out.yaml

The arm's END POINT (what the IK puts on the egg) is NOT the palm centre:
  pinch: the point midway between the index and thumb finger pads (hand in the pinch shape), put on the egg's
         centre with the pinch axis horizontal - for picking the egg up (ARM_TASK = "pick")
  tip  : the tip of the index finger (hand open), put TOUCH_ABOVE_CENTER above the egg's centre = on top of the egg,
         finger pointing down as much as possible - for touching it (ARM_TASK = "touch")
The IK itself computes the palm (wrist body) pose from the 7 joints and adds the fixed offset palm -> end point.

The angles are what the real motors must get (same zero and direction as the joints in the USD). This only gives
the END pose for each egg - to move there safely use the planner (motion_planner / pick_planner), which also plans
the path from where the arm is now.
"""
import math
import os
import sys

try:
    from pxr import Usd
except ImportError:
    from isaacsim import SimulationApp
    _APP = SimulationApp({"headless": True})
    from pxr import Usd

import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from touch_settings import ARM_JOINTS, PICK_CENTRE_DZ, TOUCH_ABOVE_CENTER  # noqa: E402
from arm_model import ArmModel  # noqa: E402
from motion_planner import best_ik, choose_side, collision_cost  # noqa: E402
from pick_planner import pinch_candidates, pinch_frame  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "pinch"
IN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "eggs.yaml")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "eggs_ik.yaml")
USD = os.path.join(HERE, "Meshari2arm_O6.usd")
MAX_ERROR = 0.003      # m: the end point must be this close to its target, else "not reachable"


def solve(m, egg):
    home = np.zeros(len(ARM_JOINTS))
    if MODE == "pinch":
        target = egg + [0.0, 0.0, PICK_CENTRE_DZ]
        cands = pinch_candidates(m, target, [home], egg, ("pinch_open", "squeeze"))
        if not cands:
            return target, None, None
        q = cands[0]
        c, _, _ = pinch_frame(m, "pinch")
        end = (m.palm(q) @ np.append(c, 1.0))[:3]
    else:
        target = egg + [0.0, 0.0, TOUCH_ABOVE_CENTER]
        q, err = best_ik(m, target, [home], n_random=200, egg=egg)
        if err > MAX_ERROR or collision_cost(m, q, egg) > 0:
            return target, None, None
        end = m.tip(q)[0]
    return target, q, end


def main():
    if MODE not in ("pinch", "tip"):
        sys.exit("end point must be 'pinch' or 'tip'")
    with open(IN) as f:
        eggs = (yaml.safe_load(f) or {}).get("eggs") or []
    if not eggs:
        sys.exit(f"no eggs in {IN}")
    stage = Usd.Stage.Open(USD)
    models, out = {}, []
    for e in eggs:
        egg = np.array([e["x"], e["y"], e["z"]], dtype=float)
        side = choose_side(stage, egg)
        if side not in models:
            models[side] = ArmModel(stage, side)
        target, q, end = solve(models[side], egg)
        r = {"id": e.get("id"), "egg": [round(float(v), 4) for v in egg], "side": side, "end_point": MODE,
             "target": [round(float(v), 4) for v in target]}
        if q is None:
            r["reachable"] = False
            print(f"egg {r['id']}: NOT reachable safely with the {side} arm")
        else:
            r["reachable"] = True
            r["joints_deg"] = {n: round(math.degrees(float(a)), 2) for n, a in zip(ARM_JOINTS, q)}
            r["end_at"] = [round(float(v), 4) for v in end]
            r["error_mm"] = round(1000 * float(np.linalg.norm(end - target)), 2)
            print(f"egg {r['id']}: {side} arm, error {r['error_mm']} mm, angles {r['joints_deg']}")
        out.append(r)
    with open(OUT, "w") as f:
        yaml.safe_dump({"end_point": MODE, "results": out}, f, sort_keys=False)
    print(f"written {OUT}")


if __name__ == "__main__":
    try:
        main()
    finally:
        if "_APP" in globals():
            _APP.close()
