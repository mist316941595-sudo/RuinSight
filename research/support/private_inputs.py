"""The exact observer schema and imputation rule shared by scoring and tree policies."""
from contextlib import contextmanager
from copy import deepcopy
import os
from time import monotonic, sleep
from score_io import digest

def own_packet(raw, seat):
    if set(raw) - {"req", "lines", "legal", "own", "preview"} or not {"req", "lines", "legal"} <= set(raw):
        raise ValueError("Expected exactly one player's official packet")
    p = deepcopy(raw)
    side = "p" + str(seat + 1)
    for q in (p["req"], p.get("preview")):
        if q is not None:
            if q.get("side", {}).get("id") != side or any(
                    not mon["ident"].startswith(side + ": ") for mon in q["side"]["pokemon"]):
                raise ValueError("A request contains the wrong party")
            q.pop("rqid", None)
    if not p["legal"] or len(set(p["legal"])) != len(p["legal"]):
        raise ValueError("Invalid own physical menu")
    other = "p2" if seat == 0 else "p1"
    for i, line in enumerate(p["lines"]):
        fields = line.split("|")
        event = fields[1] if len(fields) > 1 else ""
        if event in {"split", "request", "sideupdate", "debug"}:
            raise ValueError("Mixed/private protocol channel")
        if event == "t:":
            p["lines"][i] = "|t:|0"
        for who, amount in ({"-damage": ((2, 3),), "-heal": ((2, 3),),
                             "-sethp": ((2, 3), (4, 5)), "switch": ((2, 4),),
                             "drag": ((2, 4),), "replace": ((2, 4),)}.get(event, ())):
            if amount < len(fields) and fields[who].startswith(other):
                condition = fields[amount].split(" ", 1)[0]
                if "/" in condition and condition.split("/")[1] != "100":
                    raise ValueError("Foreign precise HP in official player log")
    return p

def own_view(view):
    if isinstance(view, dict):
        if set(view) - {"seat", "history", "current", "view_sha256", "key", "depth"}:
            raise ValueError("Foreign input supplied to fixed program")
        seat, rows, current = (view[k] for k in ("seat", "history", "current"))
    else:
        seat, rows, current = view.seat, view.history, view.current
    if seat not in (0, 1):
        raise ValueError("Invalid player seat")
    history = []
    for row in rows:
        p = own_packet(row["packet"], seat)
        if "played" in row:
            cmd = row["played"]
        else:
            compatible = sorted(set(row["compatible"]))
            if not compatible or not set(compatible) <= set(p["legal"]):
                raise ValueError("Own historical orders are inconsistent")
            # Do not read the outer simulator's warmKey, which was conditioned on another player.
            k = digest(["fixed-own-past-v1", seat, history, p, compatible])
            cmd = compatible[int(k[:16], 16) % len(compatible)]
        if cmd not in p["legal"]:
            raise ValueError("Illegal previous own physical command")
        history.append({"packet": p, "played": cmd})
    return {"seat": seat, "history": history, "current": own_packet(current, seat)}

@contextmanager
def key_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            start = monotonic()
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if monotonic() - start > 300:
                        raise TimeoutError("Another fixed response is still being evaluated")
                    sleep(0.15)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
