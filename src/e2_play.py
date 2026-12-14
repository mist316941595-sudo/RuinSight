"""E2 replication: one isolated client per side. Each complete four-cell set stays on a single worker."""

from contextlib import ExitStack
from itertools import groupby
import traceback
import e2_batch as b
import bridge
import lab
import time

RUN = b.ROOT
assert RUN == bridge.RUN == lab.RUN


def make_design():
    meta = b.read(RUN / "remaining-summary.json")
    assert meta["pin"] == b.verify("screen") and len(meta["items"]) == 56
    groups = []
    same = []
    missing = []
    for cid, digest in sorted(meta["items"].items()):
        f = b.folder("screen", cid)
        assert b.sha(f) == digest
        record = b.read(f)
        assert record["pin"] == meta["pin"]
        if record.get("unavailable"):
            missing.append(cid)
            continue
        acts = record["choices"]
        assert set(acts) == {"P", "W"} and set(acts.values()) <= set(record["legal"])
        if acts["W"] == acts["P"]:
            same.append(cid)
            continue
        assert b.sha(b.folder("assessment", cid)) == record["assessment_sha"]
        for w in range(2):
            for foe in ("kakuna", "foul"):
                jobs = []
                for tail in ("K", "A"):
                    for arm, act in acts.items():
                        key = b.fingerprint([cid, w, foe, tail, act])[:20]
                        jobs.append(
                            dict(
                                cid=cid,
                                w=w,
                                foe=foe,
                                tail=tail,
                                action=act,
                                key=key,
                                arms=[arm],
                            )
                        )
                jobs.sort(key=lambda j: b.fingerprint([j["key"], "order"]))
                groups.append(
                    dict(
                        id=cid + "-" + str(w) + "-" + foe,
                        seat=record["seat"],
                        jobs=jobs,
                    )
                )
    groups.sort(key=lambda x: (x["seat"], x["id"]))
    assert len(groups) == 4 * (56 - len(same) - len(missing))
    return dict(
        groups=groups,
        zero=same,
        missing=missing,
        screen=meta["pin"],
        estimand="W-P under A, K and interaction. Identical executed actions yield paired zero. No absolute wins for skipped actions. No imputation for unavailable decisions.",
        unit="roster cluster, 28 new, 4 pilot separate. up to 896 logical branches. One seed & shared first reply per complete four-cell group.",
    )


def seal():
    data = make_design()
    deps = [
        RUN / "screen-pin.json",
        RUN / "remaining-summary.json",
        b.SRC / "bridge.py",
        b.SRC / "e2_play.py",
        b.SRC / "e2_entry.py",
        b.SRC / "e2_metrics.py",
        b.SRC / "recheck_branches.py",
        b.FIRST / "bridge-pin.json",
    ]
    pin = b.pin("bridge", deps, data)
    return data, pin


def record(job, pin, resources):
    dst = b.folder("branches", job["key"])
    if dst.exists():
        result = b.read(dst)
        assert result["pin"] == pin and result["job"] == job
        return
    b.check()
    tic = time.monotonic()
    try:
        result = bridge.start(*resources, job, pin)
    except (ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        print(traceback.format_exc(), flush=True)
        if any(
            k in str(exc).lower()
            for k in ["cuda", "device", "memory", "stopped", "closed", "winerror"]
        ):
            raise
        result = dict(job=job, pin=pin, technical=True, error=repr(exc)[:420])
    result["wall_seconds_this_attempt"] = time.monotonic() - tic
    b.write(dst, result)
    print(b.now(), job["key"], result.get("reason", result.get("error")), flush=True)


def play_lane(name):
    assert name in ("lane0", "lane1")
    digest = b.verify("bridge")
    data = b.read(RUN / "bridge-pin.json")["protocol"]
    assert data == make_design()

    def report(stage, phase, **data):
        b.report(name, phase, **data)

    bridge.report = report
    groups = data["groups"][:: 1 if name == "lane0" else -1]
    with b.guard(name) as acquired, ExitStack() as stack:
        if not acquired:
            return 42
        pool = None
        for g in groups:
            b.check()
            with b.guard(g["id"]) as active:
                if not active:
                    continue
                if all(b.folder("branches", j["key"]).exists() for j in g["jobs"]):
                    continue
                if pool is None:
                    b.report(name, "加载冻结模型和真实对手")
                    pool = bridge.resources(stack)
                for job in g["jobs"]:
                    record(job, digest, pool)
                rows = [b.read(b.folder("branches", j["key"])) for j in g["jobs"]]
                ok = [q for q in rows if not q.get("technical")]
                if ok:
                    assert len({(q["seed"], q["sheet"], q["first"]) for q in ok}) == 1
                if not ok:
                    raise RuntimeError("four failed cells, inspect incident")
                b.report(name, "配对校验通过", id=g["id"])
        b.report(name, "本通道已完成")
    return 0
