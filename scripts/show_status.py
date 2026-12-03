"""Compact live view for scripts/start_all.sh instead of ~30 log lines per second.

  python3 scripts/show_status.py [/tmp/meshari_egg]

Bottom line (rewritten in place, twice a second): every egg the camera sees right now - its id, average score
over the last 2 s, distance and position in base_link - and how many weak boxes were ignored.
Above it, as they happen: the arm's messages ([touch egg] from Isaac Sim) with the time.
The full logs stay in the log folder (egg_xyz.log, isaac.log, ...).
"""
import os
import re
import shutil
import sys
import time

LOG = sys.argv[1] if len(sys.argv) > 1 else "/tmp/meshari_egg"
EGG_GONE_S = 1.0          # an egg not reported for this long is no longer shown
SCORE_WINDOW_S = 2.0      # average score over this window (as touch_egg.py does)
REFRESH_S = 0.5

TTY = sys.stdout.isatty()
GREEN, YELLOW, RED, DIM, BOLD, RESET = (("\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[1m", "\033[0m")
                                        if TTY else ("",) * 6)
EGG = re.compile(r"egg #?(\S*) score ([\d.]+): X ([-+\d.]+) Y ([-+\d.]+) Z ([-+\d.]+) m in \S+,\s+([\d.]+) cm")
ARM_KEEP = ("[touch egg]", "arm script")


class Follow:
    """tail -F: new lines of a file (waits for it to appear, reopens it when it is replaced)."""

    def __init__(self, path):
        self.path, self.f, self.ino = path, None, None

    def lines(self):
        if self.f is None:
            if not os.path.exists(self.path):
                return []
            self.f = open(self.path, errors="replace")
            self.f.seek(0, os.SEEK_END)                 # only what comes from now on
            self.ino = os.fstat(self.f.fileno()).st_ino
        try:
            if os.stat(self.path).st_ino != self.ino or os.stat(self.path).st_size < self.f.tell():
                self.f.close()                          # a new run replaced the log: start reading it from the top
                self.f = open(self.path, errors="replace")
                self.ino = os.fstat(self.f.fileno()).st_ino
        except FileNotFoundError:
            pass
        return self.f.readlines()


def status_line(eggs, ignored, now):
    for k in [k for k, e in eggs.items() if now - e["seen"] > EGG_GONE_S]:
        del eggs[k]
    if not eggs:
        txt = f"{DIM}no egg in view{RESET}"
    else:
        parts = []
        for k, e in sorted(eggs.items(), key=lambda kv: -kv[1]["avg"]):
            col = GREEN if e["avg"] >= 0.80 else (YELLOW if e["avg"] >= 0.75 else DIM)
            parts.append(f"{col}{BOLD}#{k}{RESET}{col} {e['avg']:.2f}{RESET} {e['dist']:.0f} cm "
                         f"{DIM}(X{e['x']:+.2f} Y{e['y']:+.2f} Z{e['z']:.2f}){RESET}")
        txt = "  ".join(parts)
    ign = sum(1 for t in ignored if now - t < 1.0)
    return f"EGGS  {txt}" + (f"  {DIM}(ignored {ign}/s){RESET}" if ign else "")


def visible_len(s):
    return len(re.sub(r"\033\[[0-9;]*m", "", s))


def cut(s, n):
    """At most n visible characters (colour codes kept): a line longer than the window wraps, and then it can no
    longer be rewritten in place - every update would pile up as a new line."""
    out, seen, i = [], 0, 0
    while i < len(s) and seen < n:
        m = re.match(r"\033\[[0-9;]*m", s[i:])
        if m:
            out.append(m.group())
            i += len(m.group())
            continue
        out.append(s[i])
        seen += 1
        i += 1
    return "".join(out) + RESET


def main():
    eggs_log, isaac_log = Follow(os.path.join(LOG, "egg_xyz.log")), Follow(os.path.join(LOG, "isaac.log"))
    eggs, ignored, last_draw, last_plain = {}, [], 0.0, 0.0
    width = shutil.get_terminal_size((120, 20)).columns
    print(f"{DIM}live view - full logs in {LOG}/{RESET}", flush=True)
    while True:
        now = time.time()
        for line in eggs_log.lines():
            m = EGG.search(line)
            if m:
                k, sc, x, y, z, d = m.groups()
                e = eggs.setdefault(k or "?", {"scores": []})
                e["scores"] = [(t, v) for t, v in e["scores"] if now - t < SCORE_WINDOW_S] + [(now, float(sc))]
                e.update(seen=now, x=float(x), y=float(y), z=float(z), dist=float(d),
                         avg=sum(v for _, v in e["scores"]) / len(e["scores"]))
            elif "ignored" in line:
                ignored.append(now)
        ignored = [t for t in ignored if now - t < 1.0]
        for line in isaac_log.lines():
            if any(k in line for k in ARM_KEEP) or "Traceback" in line:
                msg = line.strip().replace("[touch egg] ", "")
                col = RED if ("NOT touching" in msg or "failed" in msg or "ERROR" in msg or "Traceback" in msg) \
                    else (YELLOW if ("disappeared" in msg or "holds" in msg) else GREEN)
                stamp = time.strftime("%H:%M:%S")
                if TTY:
                    sys.stdout.write("\r\033[K")
                print(f"{DIM}{stamp}{RESET} {col}ARM{RESET} {msg}", flush=True)
                last_draw = 0.0
        if TTY and now - last_draw >= REFRESH_S:
            width = shutil.get_terminal_size((120, 20)).columns
            s = status_line(eggs, ignored, now)
            if visible_len(s) > width - 1:              # too long for the window: drop the positions ...
                s = re.sub(r" \033\[2m\(X[^)]*\)\033\[0m", "", s)
            if visible_len(s) > width - 1:              # ... and if still too long, cut it (it must never wrap)
                s = cut(s, width - 2)
            sys.stdout.write("\r\033[K" + s)
            sys.stdout.flush()
            last_draw = now
        elif not TTY and now - last_plain >= 5.0:       # piped / logged: one plain line every 5 s
            print(status_line(eggs, ignored, now), flush=True)
            last_plain = now
        time.sleep(0.1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
