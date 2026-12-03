"""Open a USD file right after Isaac Sim starts.

  ~/isaacsim/isaac-sim.sh --exec "/home/elton/Desktop/Mesharimovmentarm/open_in_isaac.py <file.usd>"
"""
import asyncio
import sys

import omni.kit.app
import omni.usd

PATH = sys.argv[1] if len(sys.argv) > 1 else "/home/elton/Desktop/Mesharimovmentarm/Meshari2arm_O6.usd"


async def _open():
    for _ in range(30):                       # let the app finish starting first
        await omni.kit.app.get_app().next_update_async()
    print(f"[open] opening {PATH}", flush=True)
    await omni.usd.get_context().open_stage_async(PATH)


asyncio.ensure_future(_open())
