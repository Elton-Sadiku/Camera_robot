"""Control window for the two Linker Hand O6 hands in Meshari2arm_O6.usd (the O6 version of hand_control.py).

Each O6 hand has 6 motors; the other 5 joints are coupled to them in the file (finger dip = 0.89 x knuckle,
thumb ip = 1.86 x thumb pitch), so they follow by themselves:
    Index, Middle, Ring, Pinky   - curl the finger           (rh_/lh_ <finger>_mcp_pitch)
    Thumb_yaw                    - swings the thumb across the palm (rh_/lh_ thumb_cmc_yaw)
    Thumb_pitch                  - bends the thumb            (rh_/lh_ thumb_cmc_pitch)
A motor value is 0 % = open ... 100 % = closed (its joint limit in the file). The motors move at most
MOTOR_SPEED_DEG_S (Feetech SCS0009 servos, as in the real hand).

Opens by itself when Meshari2arm_O6.usd is opened in Isaac Sim (allow its scripts when asked), or paste it into
Window > Script Editor and Run. Press PLAY - the fingers only move while the simulation runs. The arms are not
touched here (touch_egg.py / the brain move them).

From other code:  import builtins; c = builtins._meshari_o6
    c.pose("Right", "Fist");  c.pose("Both", "Open");  c.motor("Left", "Index", 50)
"""
import builtins

import omni.kit.app
import omni.usd
from pxr import Usd, UsdPhysics

try:
    from omni.kit.scripting import BehaviorScript
except ImportError:                    # not inside Isaac Sim's scripting
    BehaviorScript = object

MOTOR_SPEED_DEG_S = 300.0     # SCS0009 servo: 600 deg/s without load, ~half under load (as touch_egg.py)
SIDES = {"Right": "rh", "Left": "lh"}
MOTORS = {"Index": "index_mcp_pitch", "Middle": "middle_mcp_pitch", "Ring": "ring_mcp_pitch",
          "Pinky": "pinky_mcp_pitch", "Thumb_yaw": "thumb_cmc_yaw", "Thumb_pitch": "thumb_cmc_pitch"}
POSES = {                     # % closed
    "Open":      {"Index": 0, "Middle": 0, "Ring": 0, "Pinky": 0, "Thumb_yaw": 0, "Thumb_pitch": 0},
    "Fist":      {"Index": 100, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 100, "Thumb_pitch": 100},
    "Point":     {"Index": 0, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 100, "Thumb_pitch": 100},
    "Pinch":     {"Index": 45, "Middle": 0, "Ring": 0, "Pinky": 0, "Thumb_yaw": 100, "Thumb_pitch": 60},
    "Thumbs up": {"Index": 100, "Middle": 100, "Ring": 100, "Pinky": 100, "Thumb_yaw": 0, "Thumb_pitch": 0},
}


def log(msg):
    print(f"[o6 hand] {msg}", flush=True)


class O6Controller:
    def __init__(self, stage):
        self.stage = stage
        joints = {p.GetName(): p for p in Usd.PrimRange(stage.GetPseudoRoot()) if p.IsA(UsdPhysics.RevoluteJoint)}
        self.joint, self.closed = {}, {}           # (side, motor) -> joint prim / its angle when closed (deg)
        for side, pre in SIDES.items():
            for m, suffix in MOTORS.items():
                p = joints.get(f"{pre}_{suffix}")
                if p is None:
                    continue
                lo, hi = (float(p.GetAttribute(a).Get()) for a in ("physics:lowerLimit", "physics:upperLimit"))
                self.joint[side, m] = p
                self.closed[side, m] = hi if abs(hi) >= abs(lo) else lo
        if not self.joint:
            raise RuntimeError("no Linker Hand O6 joints (rh_/lh_ ..._mcp_pitch) in this stage")
        self.sides = [s for s in SIDES if any(k[0] == s for k in self.joint)]
        self.angle = {k: 0.0 for k in self.joint}  # % now
        self.goal = dict(self.angle)               # % where it is going
        self.window = None
        for k in self.joint:
            self._apply(k)
        self.sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_update, name="meshari_o6")
        log(f"ready: {', '.join(self.sides)} hand(s), {len(self.joint)} motors - press Play to move")

    def _keys(self, side):
        return [s for s in self.sides if side in (s, "Both")]

    def motor(self, side, name, percent):
        """Command a motor: 0 % = open ... 100 % = closed. side = "Right", "Left" or "Both"."""
        for s in self._keys(side):
            if (s, name) in self.goal:
                self.goal[s, name] = max(0.0, min(100.0, float(percent)))

    def pose(self, side, name):
        for m, v in (POSES[name] if isinstance(name, str) else name).items():
            self.motor(side, m, v)
        log(f"{side}: pose {name}")

    def _apply(self, k):
        UsdPhysics.DriveAPI(self.joint[k], "angular").GetTargetPositionAttr().Set(
            self.angle[k] / 100.0 * self.closed[k])

    def _on_update(self, event):
        dt = event.payload.get("dt", 1 / 60)
        for k in self.joint:
            d = self.goal[k] - self.angle[k]
            if abs(d) > 1e-6:
                step = 100.0 * MOTOR_SPEED_DEG_S * dt / max(abs(self.closed[k]), 1e-6)   # % per frame
                self.angle[k] += max(-step, min(step, d))
                self._apply(k)
                if self.window is not None:
                    self.window.show(k, self.angle[k])

    def close(self):
        self.sub = None
        if self.window is not None:
            self.window.destroy()
            self.window = None


class O6Window:
    """omni.ui window: per hand one slider per motor and the pose buttons."""

    def __init__(self, ctl):
        import omni.ui as ui

        self.ctl, self.sliders, self._busy = ctl, {}, False
        self.win = ui.Window("Linker O6 hands", width=420, height=560)
        with self.win.frame:
            with ui.ScrollingFrame():
                with ui.VStack(spacing=5, height=0):
                    ui.Label("Motors: 0 % = open, 100 % = closed - press Play", height=20)
                    for side in ctl.sides:
                        ui.Spacer(height=4)
                        ui.Label(f"{side} hand", height=20, style={"font_size": 16})
                        for m in MOTORS:
                            k = (side, m)
                            if k not in ctl.joint:
                                continue
                            with ui.HStack(height=22):
                                ui.Label(f"{m} ({abs(ctl.closed[k]):.0f} deg)", width=150)
                                sl = ui.FloatSlider(min=0.0, max=100.0)
                                sl.model.add_value_changed_fn(lambda mdl, k=k: self._slider(k, mdl.get_value_as_float()))
                                self.sliders[k] = sl
                        with ui.HStack(height=26, spacing=4):
                            for name in POSES:
                                ui.Button(name, clicked_fn=lambda n=name, s=side: ctl.pose(s, n))
                    ui.Spacer(height=6)
                    ui.Label("Both hands", height=20)
                    with ui.HStack(height=26, spacing=4):
                        for name in POSES:
                            ui.Button(name, clicked_fn=lambda n=name: ctl.pose("Both", n))

    def _slider(self, k, v):
        if not self._busy:                    # moved by the user (not by show())
            self.ctl.motor(k[0], k[1], v)

    def show(self, k, v):                     # the motor moved: follow it with the slider
        self._busy = True
        self.sliders[k].model.set_value(v)
        self._busy = False

    def destroy(self):
        self.win.destroy()


def start(stage):
    old = getattr(builtins, "_meshari_o6", None)
    if old is not None:
        old.close()
    ctl = O6Controller(stage)
    try:
        ctl.window = O6Window(ctl)
    except Exception as e:                                       # no UI (headless): control from code only
        log(f"no window ({e}) - use builtins._meshari_o6.pose('Right', 'Fist') etc.")
    builtins._meshari_o6 = ctl
    return ctl


class O6HandScript(BehaviorScript):
    """Attached to /World in Meshari2arm_O6.usd: opens the control window with the file."""

    def on_init(self):
        self.ctl = start(self.stage)

    def on_destroy(self):
        if getattr(self, "ctl", None) is not None:
            self.ctl.close()
        if getattr(builtins, "_meshari_o6", None) is self.ctl:
            builtins._meshari_o6 = None


if __name__ == "__main__":                                       # pasted into the Script Editor
    start(omni.usd.get_context().get_stage())
