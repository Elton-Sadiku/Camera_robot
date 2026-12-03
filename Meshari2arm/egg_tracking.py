"""Which egg is the real one (steadiest, best detection score) and whether it is lying still."""
import numpy as np

from touch_settings import *  # noqa: F401,F403

class EggTracker:
    """Remembers every egg seen in the last STABILITY_WINDOW_S seconds and how much of that time it was detected.
    stability = seen time / window: an egg detected all the time reaches 1.0 after one window, an egg that is
    detected only now and then stays lower - so the steadiest egg can be chosen."""

    def __init__(self):
        self.tracks = []          # {"pos": last seen position, "hist": [(time, dt, seen)]}
        self.now = 0.0

    def update(self, eggs, dt, scores=None):
        """eggs: positions seen now; scores: their detection scores (None = unknown, e.g. the test egg)."""
        self.now += dt
        scores = scores or [None] * len(eggs)
        free = list(range(len(eggs)))
        for tr in sorted(self.tracks, key=lambda t: -self.stability(t)):     # steadiest tracks pick first
            best = min(free, key=lambda i: np.linalg.norm(eggs[i] - tr["pos"]), default=None)
            seen = best is not None and np.linalg.norm(eggs[best] - tr["pos"]) < TRACK_RADIUS
            score = None
            if seen:
                tr["pos"] = np.array(eggs[best])
                free.remove(best)
                score = scores[best]
            tr["hist"].append((self.now, dt, seen, score))
        for i in free:                                    # eggs not seen before
            self.tracks.append({"pos": np.array(eggs[i]), "hist": [(self.now, dt, True, scores[i])], "touched": False})
        for tr in self.tracks:
            tr["hist"] = [h for h in tr["hist"] if self.now - h[0] < STABILITY_WINDOW_S]
        self.tracks = [tr for tr in self.tracks if any(h[2] for h in tr["hist"])]   # not seen for a window: gone

    def stability(self, tr):
        return min(1.0, sum(h[1] for h in tr["hist"] if h[2]) / STABILITY_WINDOW_S)

    def avg_score(self, tr):
        """Average detection score while seen in the window (None = no scores known)."""
        sc = [(h[1], h[3]) for h in tr["hist"] if h[2] and h[3] is not None]
        return sum(w * v for w, v in sc) / sum(w for w, _ in sc) if sc else None

    def candidates(self):
        """Eggs seen right now, best first: [(position, stability, average score or None)]. Best = steadiest AND
        most surely an egg: stability x average score (a look-alike seen just as steadily loses on its score)."""
        live = [tr for tr in self.tracks if tr["hist"] and tr["hist"][-1][2]]
        c = [(tr["pos"], self.stability(tr), self.avg_score(tr), tr) for tr in live]
        return sorted(c, key=lambda e: -(e[1] * (e[2] if e[2] is not None else 1.0)))

    def remember(self, pos):
        """The arm is going to this egg: remember its track as THE egg (forget any earlier one)."""
        near = min(self.tracks, key=lambda t: np.linalg.norm(t["pos"] - pos), default=None)
        for tr in self.tracks:
            tr["touched"] = tr is near and np.linalg.norm(tr["pos"] - pos) < 2 * TRACK_RADIUS


class SteadyEgg:
    """The egg position is used only after it has stayed within STEADY_TOLERANCE for STEADY_S seconds
    (a hand placing the egg, or detection jitter, must not send the arm). Then it is locked for the whole motion."""

    def __init__(self):
        self.ref, self.still, self.points = None, 0.0, []

    def update(self, egg, dt):
        if egg is None:                                   # egg lost (the twin hides it 1 s after the camera loses it)
            self.ref, self.still, self.points = None, 0.0, []
            return None
        egg = np.array(egg, dtype=float)
        if self.ref is None or np.linalg.norm(egg - self.ref) > STEADY_TOLERANCE:
            self.ref, self.still, self.points = egg, 0.0, [egg]
            return None
        self.still += dt
        self.points.append(egg)
        if self.still >= STEADY_S:
            return tuple(np.median(np.array(self.points), axis=0))   # median of the still period
        return None
