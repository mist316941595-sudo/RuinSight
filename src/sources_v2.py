"""Build natural K/K development prefixes on both seats with a deterministic stratum lottery."""

from contextlib import ExitStack
import json, subprocess, sys, collections
from lab import *
from decision import Session, resolve, ProtocolError
from enroll import enroll


def setup_model(stack):
    import player, search_speed
    from native_observed_move_slots import install

    search_speed.install(stack)
    install()
    return arena.Frozen(stack, "ruinsight", None).players


def regression():
    archived = ARCH / "RuinSight-策略迭代-20261212"
    new = json.loads(
        subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", str(archived / "复核.py")],
            cwd=archived,
        )
    )
    assert new == read(archived / "复核结果.json") and len(new["matched_games"]) == 12
    r = read(PHASE1 / "roots/r164.json.gz")
    assert r["inner"] == "move 1" and r["choices"]["A"] == "move 3"
    for passed, late in [(False, False), (False, True), (True, True)]:
        assert (
            resolve(r["choices"]["A"], r["inner"], passed, r["all_legal"], late)
            == "move 3"
        )
    return dict(
        official_replays=24,
        paired_configurations=len(new["world_details"]),
        r164_fallback="move 3",
    )


class Seat:
    def __init__(self, h, preview):
        self.h = h
        self.preview = preview

    def begin(self, spec, seat, packet):
        self.session = Session(spec["id"], seat, self.h)
        return self.preview.order(packet["req"], packet["lines"], seat)

    def turn(self, packet):
        check()
        ans = self.session.fast(packet)
        if not ans:
            raise ProtocolError("unexpected skip")
        assert self.session.fast(packet) is None
        assert (
            self.session.stage(packet["id"] - 1, self.session.request, "move 1", True)
            is None
        )
        return ans

    def end(self, finished):
        if finished:
            self.session.accept()
            assert (
                self.session.observed == self.session.committed
                and not self.session.accept()
            )


def source(spec, P, preview):
    P.reset(spec["seat"], "released_kakuna", int(fingerprint(spec["id"])[:7], 16))
    seats = [Seat(P.h, preview), Seat(P.h, preview)]
    from unittest.mock import patch

    # Any unexpected native path on these games is a regression.
    with (
        patch.object(P, "policies", side_effect=AssertionError("native dispatch on K")),
        patch.object(P, "native", None),
        patch.object(P, "ref", None),
    ):
        data = arena.match(seats, spec, progress_every=0)
    assert data["outcome"]["fallbacks"] == 0
    data.update(
        spec=spec, native_search_calls=0, committed=[s.session.committed for s in seats]
    )
    return data


def samples(spec, data, n, proof):
    stages = collections.Counter()
    cases = []
    required = 2 if spec["stage"] == "E1" else 1
    for seat in [spec["seat"], 1 - spec["seat"]]:
        h = data[seat]
        usable = h["eligible"]
        if len(usable) < required:
            raise ValueError("insufficient ordinary decisions")
        # One uniformly selected index in each chronological stratum, not selected by search results.
        for j in range(required):
            bucket = usable[
                j * len(usable) // required : (j + 1) * len(usable) // required
            ]
            z = min(
                bucket,
                key=lambda x: fingerprint([spec["id"], seat, x["index"], 132012]),
            )
            i = z["index"]
            turn = z["turn"]
            stage = "early" if turn <= 7 else "mid" if turn <= 17 else "late"
            cid = spec["id"] + "-" + str(len(cases))
            stages[stage] += 1
            blob = dict(
                seat=seat,
                current=h["history"][i]["packet"],
                history=h["history"][:i],
                id=cid,
                turn=turn,
                inclusion=1 / len(bucket),
                stage=stage,
                group=spec["group"],
                batch=z["batch"],
            )
            out = folder("prefix", cid)
            write(out, blob)
            cases.append(
                dict(
                    id=cid,
                    turn=turn,
                    stage=stage,
                    seat=seat,
                    sha=sha(out),
                    inclusion=1 / len(bucket),
                    group=spec["group"],
                )
            )
    assert len(cases) == n
    return cases


def main():
    from player import Preview
    from score_io import Process

    slate = enroll()
    files = [SRC / a for a in ["lab.py", "enroll.py", "sources_v2.py", "decision.py"]]
    files += [
        RUN / "rosters.json",
        PLAN,
        PHASE1 / "extract.cjs",
        RELEASE / "judge.cjs",
        RELEASE / "replay.cjs",
        RELEASE / "app/player.py",
        RELEASE / "support/score.py",
        BLIND / "arena.py",
        LAST / "team-pool.json",
    ]
    digest = pin(
        "sources",
        files,
        dict(
            label="K vs K, E1 16 x4, E2 32 x2",
            sample="each seat separately. E1 first/second half, E2 uniform over own eligible ordinary decisions. All selected before search. No training or seal reuse.",
        ),
    )
    report("E0", "复播与协议检查")
    audit = regression()
    with ExitStack() as stack:
        P = setup_model(stack)
        preview = Preview()
        engine = stack.enter_context(Process(["node", str(PHASE1 / "extract.cjs")]))
        audit.update(parity=P.parity, device=P.device_name, digest=digest)
        out = []
        for n, spec in enumerate(slate["entries"]):
            check()
            f = folder("sources", spec["id"])
            report("E0", "独立快路径生成开发对局", done=n, total=48, current=spec["id"])
            if not f.exists():
                g = source(spec, P, preview)
                write(f, g)
            g = read(f)
            assert g["spec"] == spec and g["replay"]["score"] == g["outcome"]["score"]
            data = {}
            for seat in [0, 1]:
                if seat == spec["seat"]:
                    fn = f
                else:
                    fn = RUN / "runtime" / "secondary.json.gz"
                    score = g["outcome"]["score"]
                    alt = None if score is None else 1 - score
                    write(
                        fn,
                        dict(
                            g,
                            spec=dict(spec, seat=seat),
                            outcome=dict(g["outcome"], score=alt),
                            replay=dict(g["replay"], score=alt),
                        ),
                    )
                data[seat] = engine.ask("extract", file=str(fn))
                assert data[seat]["seat"] == seat
            nsel = 4 if spec["stage"] == "E1" else 2
            rows = samples(spec, data, nsel, audit)
            out.extend(rows)
            print(
                spec["id"],
                g["outcome"]["turns"],
                g["outcome"]["terminal_reason"],
                round(g["seconds"], 2),
                [r["turn"] for r in rows],
                flush=True,
            )
        assert len(out) == 128
        audit.update(
            sources=48,
            by_stage=dict(collections.Counter(r["stage"] for r in out)),
            decisions=sum(len(read(f)["rows"]) for f in (RUN / "sources").glob("*.gz")),
            native_calls=0,
        )
        write(RUN / "prefixes.json", dict(audit=audit, rows=out))
        report("E0", "已生成并复播", done=48, total=48, **audit)


if __name__ == "__main__":
    try:
        main()
    except Pause:
        report("E0", "已暂停")
        sys.exit(75)
