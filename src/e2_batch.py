"""Second batch only. Freeze the original estimates, isolate new receipts, keep all zero differences."""

from pathlib import Path
from contextlib import ExitStack
import collections
import sys
import shutil
import subprocess
import time
import lab

FIRST = lab.RUN
ROOT = FIRST.parent / "20261212-02"
lab.RUN = ROOT
from lab import (
    SRC,
    BASE,
    RELEASE,
    sha,
    read,
    write,
    pin,
    guard,
    report,
    verify,
    environment,
    folder,
    Pause,
    check,
    now,
    fingerprint,
)


def validate_original():
    for stage in ("sources", "screen", "bridge"):
        seal = read(FIRST / (stage + "-pin.json"))
        for path, digest in seal["files"].items():
            assert sha(path) == digest, path
    assert read(FIRST / "bridge-probe.json")["engine"] == sha(SRC / "bridge.py")
    rec = read(FIRST / "prefixes.json")["rows"]
    rows = [x for x in rec if x["id"].startswith("E2-") and x["group"] >= 4]
    pilot = read(FIRST / "pilot-summary.json")["items"]
    assert (
        len(pilot) == 8
        and len(rows) == 56
        and not set(x["id"] for x in rows).intersection(pilot)
    )
    assert collections.Counter(x["group"] for x in rows) == collections.Counter(
        {i: 2 for i in range(4, 32)}
    )
    return rows


def register():
    rows = validate_original()
    for r in rows:
        src = FIRST / "prefix" / (r["id"] + ".json.gz")
        dst = folder("prefix", r["id"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copyfile(src, dst)
        assert sha(dst) == sha(src) == r["sha"]
    data = dict(
        id="E2-followup",
        created_by="RS2",
        rows=rows,
        primary="W minus P with frozen A tail, evenly weighted two opponents and two worlds, then two roots per cluster. 28 new clusters without pilot. Present pilot and all 32 separately.",
        secondary="K tail and paired change of effects A-K. Natural frequency with exact zero when P and W select the same action. No imputation of absolute wins. No score for technical missing or censored outcomes.",
        equal="When P and W coincide, no evaluation needed. Count zero contrasts including k=0. Show simulation fallback separately and exclude in sensitivity analysis.",
        stopping="Complete the remaining 56 frozen prefixes. No data-dependent early success, no automatic promotion, no self-play. Include all registered clusters with unresolved-score bounds.",
        uncertainty="Resample whole team pairs with replacement, 10000 draws, seed 121222. Report descriptive intervals, valid/missing counts, bounds and raw nonzero roots. No power claim for 2 worlds per root.",
        reference={
            s: sha(FIRST / s)
            for s in (
                "sources-pin.json",
                "screen-pin.json",
                "bridge-pin.json",
                "prefixes.json",
                "pilot-summary.json",
                "bridge-summary.json",
            )
        },
    )
    path = ROOT / "registration.json"
    if not path.exists():
        write(path, data)
    assert read(path) == data
    digest = pin(
        "screen",
        [
            path,
            SRC / "e2_batch.py",
            SRC / "screen.py",
            SRC / "bridge.py",
            SRC / "lab.py",
            SRC / "decision.py",
            SRC / "sources_v2.py",
            FIRST / "screen-pin.json",
            FIRST / "prefixes.json",
        ],
        dict(
            primary=data["primary"],
            cap=56,
            previous=read(FIRST / "pilot-summary.json")["pin"],
        ),
    )
    return rows, digest


def screen_task():
    import screen

    assert screen.RUN == ROOT
    rows, seal = register()
    with ExitStack() as stack:
        report("remaining", "载入模型与核对指纹", total=56)
        p = screen.init(stack)
        test = screen.fixture(p)
        assert (
            test["view"] == read(FIRST / "r164.json")["view"]
            and test["command"] == "move 3"
        )
        write(ROOT / "r164.json", test)
        screen.run(p, "remaining", rows, seal)


def launch(script, tag, *args):
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "logs" / (tag + ".log")).open("ab", buffering=0) as fd:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-X", "utf8", "-u", str(SRC / script), *args],
            env=environment(tag),
            cwd=RELEASE,
            stdin=subprocess.DEVNULL,
            stdout=fd,
            stderr=fd,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        write(
            ROOT / "state" / (tag + "-pid.json"),
            dict(pid=proc.pid, time=now(), script=script),
        )
    return proc


if __name__ == "__main__":
    if sys.argv[1] == "register":
        rows, h = register()
        print(len(rows), h)
    elif sys.argv[1] == "screen":
        with guard("remaining") as ok:
            if not ok:
                sys.exit(42)
            try:
                screen_task()
            except Pause:
                sys.exit(75)
    elif sys.argv[1] == "spawn":
        print(launch("e2_batch.py", "screen", "screen").pid)
