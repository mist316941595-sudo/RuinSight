"""Bridge W and P to real K and frozen A tails on the exact same opened worlds."""

from lab import *
from contextlib import ExitStack
import traceback, collections
from decision import command_map


def issue():
    meta = read(RUN / "pilot-summary.json")
    assert meta["pin"] == verify("screen") and len(meta["items"]) == 8
    jobs = []
    skips = []
    for cid, h in sorted(meta["items"].items()):
        source = folder("screen", cid)
        assert sha(source) == h
        r = read(source)
        if r.get("unavailable") or not r.get("assessment_sha"):
            skips.append(
                dict(
                    id=cid,
                    why=r.get("fallback", "unavailable"),
                    known_zero=not r.get("unavailable"),
                )
            )
            continue
        assert sha(folder("assessment", cid)) == r["assessment_sha"]
        for w in range(2):
            for foe in ["kakuna", "foul"]:
                for tail in ["K", "A"]:
                    for action in sorted(set(r["choices"].values())):
                        cell = [cid, w, foe, tail, action]
                        jobs.append(
                            dict(
                                cid=cid,
                                w=w,
                                foe=foe,
                                tail=tail,
                                action=action,
                                key=fingerprint(cell)[:20],
                                arms=sorted(
                                    k for k, v in r["choices"].items() if v == action
                                ),
                            )
                        )
    # Finish related branches together. Interleave tail order before computing outcomes.
    jobs.sort(
        key=lambda j: (j["cid"], j["w"], j["foe"], fingerprint([j["key"], "order"]))
    )
    design = dict(
        upper=128,
        jobs=jobs,
        skips=skips,
        digest=meta["pin"],
        purpose="fixed engineering pilot. No strength claim. Original turn/quiet safeguards are censored with no draw imputation. Partial traces retained.",
    )
    deps = [
        RUN / "screen-pin.json",
        RUN / "pilot-summary.json",
        SRC / "bridge.py",
        PHASE1 / "foul_worker.py",
        PHASE1 / "historic_seat.py",
        TERMINAL / "particle.cjs",
        TERMINAL / "score_io.py",
        TERMINAL / "historic_seat.py",
        BLIND / "one_native_seat.py",
        RELEASE / "app/player.py",
    ]
    seal = pin("bridge", deps, design)
    return design, seal


def start(stack, P, io, ref, rep, foe, job, seal, test=False, limit=None):
    from player import challenger
    from private_inputs import own_packet, own_view
    from score import digest_rng

    cid, w = job["cid"], job["w"]
    name = job["key"]
    full = job["tail"] == "A"
    use_foul = job["foe"] == "foul"
    path = PHASE1 / "score-banks/r164.json.gz" if test else folder("assessment", cid)
    root = read(PHASE1 / "roots/r164.json.gz" if test else folder("screen", cid))
    if not test:
        assert sha(path) == root["assessment_sha"]
    opened = ref.ask("open", path=str(path), world=w)
    assert (
        opened["view"] == root["view"]
        and opened["sheet"] == read(path)["particles"][w]["sheetSha256"]
    )
    if not test:
        assert all(
            opened["sheet"] not in root[k]
            for k in ["propose_sheets", "confirm_sheets", "A_sheets"]
        )
    seed = fingerprint(["v2-eval", opened["view"], opened["sheet"]])
    pk = opened["packets"]
    s = opened["seat"]
    r = 1 - s
    assert pk[s] and pk[r] and job["action"] in pk[s]["legal"]
    shared = folder("fixture-start" if test else "starts", f"{cid}-{w}-{job['foe']}")
    partial = folder("fixture-partial" if test else "partial", name)
    old = read(partial) if partial.exists() else None
    if old:
        assert old["pin"] == seal and old["seed"] == seed and old["job"] == job
    previous = old["trace"] if old else []
    if full:
        P.native.activate(s)
    P.reset(s, "historical_foul" if use_foul else "released_kakuna", int(seed[:7], 16))
    P.cfg.seed = digest_rng("same-tail|" + seed) % (2**32)

    def observe(seat, packet, cmd=None, track=False, forced=True):
        clean = own_packet(packet, seat)
        if track:
            row = P.observe_only(seat, clean)
        else:
            (row,) = P.h.observe([P.frame(clean, seat)])
        if row["node"].state["fallback"]:
            raise ValueError("incomplete neural observation")
        if cmd is None:
            cmd = row["actor"]
        assert cmd in clean["legal"]
        slot = P.h.commit(row, cmd, forced)
        assert row["node"].commands[slot] == cmd
        return cmd, row["node"].original_observation_sha

    for ev in io.warm_orders(opened["focal_history"]):
        observe(s, ev["packet"], ev["played"], full)
    if use_foul:
        rival_key = fingerprint(
            [
                "foil",
                own_view(dict(seat=r, current=pk[r], history=opened["rival_history"])),
            ]
        )
        foe.begin(opened, rival_key)
        step = foe.prefix_len
    else:
        for ev in io.warm_orders(opened["rival_history"]):
            observe(r, ev["packet"], ev["played"])
    ref.ask("start", seed=seed)
    trace = []
    tic = time.monotonic()
    extra = old["seconds"] if old else 0

    def receipt():
        return dict(
            job=job,
            pin=seal,
            seed=seed,
            view=opened["view"],
            sheet=opened["sheet"],
            trace=trace,
            seconds=extra + time.monotonic() - tic,
            first=trace[0][str(r)]["command"] if trace else None,
        )

    while True:
        if not test:
            check()
        j = len(trace)
        rec = {}
        cached = previous[j] if j < len(previous) else {}
        if pk[r]:
            first = read(shared) if not j and shared.is_file() else None
            if first:
                assert first["pin"] == seal and first["seed"] == seed
            rival_prev = cached.get(str(r)) or (first.get("row") if first else None)
            if use_foul:
                if rival_prev:
                    cmd = rival_prev["command"]
                    warm = foe.ask(
                        "warm", player=io.clean_foul(pk[r], step), played=cmd
                    )
                    assert io.canonical_upstream(warm["command"], pk[r]["req"]) == cmd
                    info = {
                        k: v
                        for k, v in rival_prev.items()
                        if k not in ("command", "legal")
                    }
                else:
                    cmd, info = foe.move(pk[r], step)
                step += 1
            else:
                cmd, view = observe(r, pk[r], forced=False)
                info = dict(view=view, kind="K")
                if rival_prev:
                    assert cmd == rival_prev["command"] and view == rival_prev["view"]
            assert cmd in pk[r]["legal"]
            rec[str(r)] = dict(command=cmd, legal=pk[r]["legal"], **info)
            if not j:
                if first:
                    assert first["row"] == rec[str(r)]
                else:
                    write(shared, dict(pin=seal, seed=seed, row=rec[str(r)]))
        if pk[s]:
            if not test:
                report(
                    "E2",
                    "四格续局与复播",
                    id=cid,
                    key=name,
                    foe=job["foe"],
                    tail=job["tail"],
                    batch=j,
                    world=w + 1,
                    restored=len(previous),
                )
            if j == 0 or cached:
                cmd = job["action"] if not j else cached[str(s)]["command"]
                cmd, view = observe(s, pk[s], cmd, full, forced=full or not j)
                if not j:
                    assert view == root["view"]
            elif full:
                row, cmd, detail = challenger(P, s, own_packet(pk[s], s))
                command_map(row)
                P.commit(s, row, cmd, True)
                view = detail["view"]
            else:
                cmd, view = observe(s, pk[s], forced=False)
            rec[str(s)] = dict(command=cmd, legal=pk[s]["legal"], view=view)
        if cached:
            assert cached == rec
        trace.append(rec)
        frame = ref.ask("step", orders={k: v["command"] for k, v in rec.items()})
        if j >= len(previous):
            write(partial, receipt())
        if "reason" in frame:
            break
        if limit and len(trace) >= limit:
            if full:
                P.flush()
            return receipt()
        pk = frame["packets"]
    if full:
        P.flush()
    proof = rep.ask(
        "replay",
        path=str(path),
        world=w,
        view=opened["view"],
        sheet=opened["sheet"],
        seed=seed,
        trace=trace,
        action=job["action"],
        reason=frame["reason"],
        score=frame["score"],
    )
    assert (
        proof["commands"] == sum(map(len, trace)) and proof["score"] == frame["score"]
    )
    assert len(trace) >= len(previous)
    return dict(receipt(), proof=proof, reason=frame["reason"], score=frame["score"])


def resources(stack, with_foul=True):
    from foul_worker import historical
    from sources_v2 import setup_model

    P = setup_model(stack)
    io = historical()
    ref, rep = [
        stack.enter_context(io.Process(["node", str(TERMINAL / "particle.cjs")]))
        for _ in range(2)
    ]
    foe = stack.enter_context(io.Historical()) if with_foul else None
    if foe:
        assert (
            foe.ready["engine"] == arena.FOUL_ENGINE
            and foe.ready["processes"] == 4
            and foe.ready["search_ms"] == 500
        )
    return stack, P, io, ref, rep, foe


def stats(design, seal):
    counts = collections.Counter()
    elapsed = collections.Counter()
    records = {}
    for job in design["jobs"]:
        f = folder("branches", job["key"])
        if not f.exists():
            continue
        r = read(f)
        assert r["pin"] == seal and r["job"] == job
        counts["returned"] += 1
        counts["logical"] += len(job["arms"])
        elapsed[job["tail"]] += r.get("seconds", 0)
        if r.get("technical"):
            counts["technical"] += 1
            continue
        assert r["proof"]["score"] == r["score"]
        if r["score"] is None:
            counts["censored"] += 1
            continue
        counts["valid"] += 1
        for arm in job["arms"]:
            records.setdefault((job["cid"], job["w"], job["foe"]), {})[
                (arm, job["tail"])
            ] = r
    paired = []
    for (cid, w, foe), q in records.items():
        if len(q) != 4:
            continue
        assert len({(v["seed"], v["sheet"], v["first"]) for v in q.values()}) == 1
        a = q["W", "A"]["score"] - q["P", "A"]["score"]
        k = q["W", "K"]["score"] - q["P", "K"]["score"]
        paired.append(
            dict(id=cid, w=w, foe=foe, delta_a=a, delta_k=k, interaction=a - k)
        )
    return dict(
        pin=seal,
        counts=dict(counts),
        paired=paired,
        skipped=design["skips"],
        seconds=dict(elapsed),
        max_jobs=len(design["jobs"]),
    )


def main():
    design, seal = issue()
    done = stats(design, seal)
    if done["counts"].get("returned", 0) < len(design["jobs"]):
        with ExitStack() as stack:
            report("E2", "加载双对手续局", total=len(design["jobs"]))
            pool = resources(stack)
            failures = 0
            for job in design["jobs"]:
                check()
                dest = folder("branches", job["key"])
                if dest.exists():
                    continue
                try:
                    result = start(*pool, job, seal)
                    failures = 0
                except (
                    ValueError,
                    RuntimeError,
                    KeyError,
                    IndexError,
                    TypeError,
                ) as exc:
                    print(traceback.format_exc(), flush=True)
                    if any(
                        x in str(exc).lower()
                        for x in ("cuda", "memory", "winerror", "stopped", "closed")
                    ):
                        raise
                    result = dict(
                        technical=True, error=repr(exc)[:350], job=job, pin=seal
                    )
                    failures += 1
                    if failures >= 2:
                        raise RuntimeError("repeated scoring failure")
                write(dest, result)
                done = stats(design, seal)
                write(RUN / "bridge-progress.json", done)
                print(job["key"], done["counts"], flush=True)
    assert done["counts"].get("returned", 0) == len(design["jobs"])
    write(RUN / "bridge-summary.json", done)
    report("E2", "首批结束，等待验收", total=len(design["jobs"]), counts=done["counts"])


if __name__ == "__main__":
    try:
        main()
    except Pause:
        sys.exit(75)
