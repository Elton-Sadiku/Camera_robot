"""Open a USD file right after Isaac Sim starts (run_robot.sh does this).

  ~/isaacsim/isaac-sim.sh --exec "<this folder>/open_in_isaac.py <file.usd>"

The robot scene runs two scripts from this folder (meshari2arm_brain.py, o6_hand_control.py). The scene file stores
their full paths, so when the folder was moved or copied to another PC they would point to the old place: before
opening, the paths are set to this folder (the scene is saved once then, a few seconds).
"""
import asyncio
import os
import sys

import omni.kit.app
import omni.usd

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Meshari2arm_O6.usd")
SCENE_SCRIPTS = ("meshari2arm_brain.py", "o6_hand_control.py")   # in this folder


def _point_scripts_here(path):
    from pxr import Sdf
    layer = Sdf.Layer.FindOrOpen(path)
    spec = layer.GetAttributeAtPath("/World.omni:scripting:scripts") if layer else None
    if spec is None:
        return
    want = [os.path.join(HERE, s) for s in SCENE_SCRIPTS]
    have = [a.path for a in (spec.default or [])]
    if [os.path.basename(p) for p in have] == list(SCENE_SCRIPTS) and have != want:
        print(f"[open] the scene's scripts pointed to {os.path.dirname(have[0])} - now to {HERE} (saving once)",
              flush=True)
        spec.default = Sdf.AssetPathArray([Sdf.AssetPath(p) for p in want])
        layer.Save()


async def _open():
    for _ in range(30):                       # let the app finish starting first
        await omni.kit.app.get_app().next_update_async()
    try:
        _point_scripts_here(PATH)
    except Exception as e:                    # never block opening the scene
        print(f"[open] could not check the scene's script paths: {e}", flush=True)
    print(f"[open] opening {PATH}", flush=True)
    await omni.usd.get_context().open_stage_async(PATH)


asyncio.ensure_future(_open())
