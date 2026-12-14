"""Pre-registered paired X over independent public sheets. Never read full opponent sheets."""

from lab import *
import random, traceback, collections
from contextlib import ExitStack
from unittest.mock import patch
from decision import command_map, resolve
from sources_v2 import setup_model
from search import sample_banks, gate
from collections import Counter
import statistics


def init(stack):
    import expert_public_particles as sampler

    p = setup_model(stack)
    sampler.initialize(p.native.bank)
    return p


def load_case(P, prefix, fixture=False):
    from private_inputs import own_packet
    from player import challenger
    from score import digest_rng

    s = prefix["seat"]
    uid = 100164 if fixture else int(fingerprint(prefix["id"])[:7], 16)
    P.native.activate(s)
    P.reset(s, "released_kakuna", uid)
    P.cfg.seed = digest_rng("teacher-1|r164" if fixture else "RS-2|" + prefix["id"]) % (
        2**32
    )
    for event in prefix["history"]:
        check()
        prev = P.observe_only(s, own_packet(event["packet"], s))
        P.commit(s, prev, event["played"], True)
    p = own_packet(prefix["current"], s)
    row, cmd, detail = challenger(P, s, p)
    rev, priors = command_map(row)
    assert cmd in rev and rev[cmd]
    public = dict(
        seat=s, view_sha256=detail["view"], history=P.h.prefix[s], current=row["packet"]
    )
    assert len(public["history"]) == row["node"].step == len(prefix["history"])
    return row, cmd, detail, public, priors


def fixture(P):
    sealed = read(PHASE1 / "roots/r164.json.gz")
    opt = read(PHASE1 / "sources/r164.json.gz")["options"][sealed["index"]]
    data = dict(opt, id="r164")
    s = data["seat"]
    P.reset(s, "released_kakuna", 100164)
    from private_inputs import own_packet

    for ev in data["history"]:
        (q,) = P.h.observe([P.frame(own_packet(ev["packet"], s), s)])
        P.commit(s, q, ev["played"], True)
    (q,) = P.h.observe([P.frame(own_packet(data["current"], s), s)])
    before = q["node"].original_observation_sha
    digest = fingerprint(P.h.prefix[s])
    row, cmd, detail, public, _ = load_case(P, data, True)
    assert before == detail["view"] == sealed["view"]
    assert digest == fingerprint(public["history"])
    assert cmd == sealed["choices"]["A"] == "move 3"
    assert resolve(cmd, "move 1", False, row["packet"]["legal"]) == cmd
    P.flush()
    return dict(
        view=before,
        history=digest,
        command=cmd,
        inner=detail["anchor"],
        device=P.device_name,
    )


def menus(legal, old, prior, cid):
    rest = sorted(set(legal) - set(old), key=lambda a: (-prior[a], a))
    W = [a for a in rest if a.startswith("switch ")]
    k = len(W)
    R = random.Random(fingerprint(["R-20261212", cid])).sample(rest, k)
    return dict(P=rest[:k], W=W, R=R, F=rest)


def public_banks(P, public, belief):
    # Identify and exclude the entire bank available to A, including its own confirmation worlds.
    try:
        full = P.ref.call(
            "live_open",
            input=dict(
                player=public, anchor=belief["anchor"], particles=belief["particles"]
            ),
            worlds=P.cfg.worlds,
        )
        excluded = {w["sheet"] for w in full["worlds"]}
    finally:
        P.ref.call("reset")
    if len(excluded) != 8:
        raise ValueError("A had fewer than eight distinct sheets")
    train, assessment = sample_banks(P, public, belief, excluded)
    assessment["particles"] = assessment["particles"][:2]
    packets = [{p["sheetSha256"] for p in b["particles"]} for b in (train, assessment)]
    assert len(excluded | packets[0] | packets[1]) == 18
    return sorted(excluded), train, assessment


def compare(P, row, info, bank, arm_names):
    import paired_response as pr
    from search_speed import DecisionHistory
    from neural_belief_tree import prepare_histories

    t0 = time.monotonic()
    view = info["view"]
    base = info["A"]
    actor, ref, cfg = P.actor, P.ref, P.cfg
    node = row["node"]
    inspected = {}

    def evaluate(cmd, worlds, reps):
        check()
        t = time.monotonic()
        result = {
            p: pr.profile_stage(
                actor, ref, opened, worlds, view, node, cfg, [base, cmd], reps, p
            )
            for p in pr.PROFILES
        }
        assert all(z["sheets"] == [w["sheet"] for w in worlds] for z in result.values())
        return dict(
            profiles=result,
            risk=float(pr.risk([z["relative"][cmd]["mean"] for z in result.values()])),
            seconds=time.monotonic() - t,
        )

    try:
        opened = ref.call("live_open", input=bank, worlds=8)
        ws = sorted(
            opened["worlds"], key=lambda w: fingerprint(["X", view, w["sheet"]])
        )
        assert len(ws) == 8 and set(w["sheet"] for w in ws) == set(
            p["sheetSha256"] for p in bank["particles"]
        )
        left, right = ws[:4], ws[4:]
        info.update(
            propose_sheets=[w["sheet"] for w in left],
            confirm_sheets=[w["sheet"] for w in right],
        )
        reuse = DecisionHistory(prepare_histories, Counter())
        costs = Counter()
        with (
            actor.simulation(None, costs),
            patch("neural_belief_tree.prepare_histories", reuse.prepare),
        ):
            # Each action is scored in its own two-move subproblem. Nothing outside an arm's list affects its rank.
            pool = set().union(*(info["menus"][name] for name in arm_names))
            for cmd in sorted(pool):
                inspected[cmd] = evaluate(cmd, left, 2)
            checked = {}
            for name in arm_names:
                opt = info["menus"][name]
                top = (
                    min(
                        opt, key=lambda c: (-inspected[c]["risk"], -info["prior"][c], c)
                    )
                    if opt
                    else None
                )
                if not opt:
                    why = "no_extra"
                elif inspected[top]["risk"] <= 0:
                    why = "not_nominated"
                else:
                    if top not in checked:
                        checked[top] = evaluate(top, right, cfg.confirmation_replicates)
                    why = (
                        "confirmed"
                        if gate(checked[top]["profiles"], top, cfg)
                        else "unconfirmed"
                    )
                cmd = resolve(base, top, why == "confirmed", info["legal"])
                info["choices"][name] = cmd
                info["evidence"][name] = dict(
                    best=top,
                    reason=why,
                    actions=len(opt),
                    screen_seconds=sum(inspected[a]["seconds"] for a in opt),
                    confirm_seconds=checked[top]["seconds"]
                    if why in ("confirmed", "unconfirmed")
                    else 0,
                )
            info.update(nomination=inspected, confirmation=checked, counts=dict(costs))
    finally:
        ref.call("reset")
    info["extra_seconds"] = time.monotonic() - t0


def build(P, r):
    prefix = folder("prefix", r["id"])
    assert sha(prefix) == r["sha"]
    b = read(prefix)
    t = time.monotonic()
    row, base, d, public, prior = load_case(P, b)
    cross = row["decision"].get("cross_style", {})
    old = list(cross.get("options", [base]))
    if base not in old:
        old.append(base)
    legal = public["current"]["legal"]
    assert set(old) <= set(legal)
    arms = ["P", "W", "R", "F"] if r["id"].startswith("E1") else ["P", "W"]
    info = dict(
        id=r["id"],
        view=d["view"],
        seat=b["seat"],
        group=b["group"],
        stage=b["stage"],
        turn=b["turn"],
        inclusion=b["inclusion"],
        inner=d["anchor"],
        A=base,
        old=old,
        prior=prior,
        legal=legal,
        menus=menus(legal, old, prior, r["id"]),
        choices={a: base for a in arms},
        evidence={},
        baseline_seconds=time.monotonic() - t,
    )
    info["k"] = len(info["menus"]["W"])
    assert len(info["menus"]["P"]) == len(info["menus"]["R"]) == info["k"]
    if (
        not row["belief"]
        or not row["node"].complete_menu
        or set(row["node"].prior) != set(legal)
    ):
        info.update(fallback="no_complete_menu_or_belief")
    elif not any(info["menus"][key] for key in arms):
        info.update(fallback="no_extra")
    else:
        try:
            exclude, train, assessment = public_banks(P, public, row["belief"])
            info["A_sheets"] = exclude
            compare(P, row, info, train, arms)
            if r["id"].startswith("E2"):
                dest = folder("assessment", r["id"])
                write(dest, assessment)
                info["assessment_sha"] = sha(dest)
        except (ValueError, RuntimeError) as exc:
            if any(
                k in str(exc).lower()
                for k in ("cuda", "memory", "out of", "access violation", "winerror")
            ):
                raise
            info.update(
                fallback="simulation_rejected",
                detail=str(exc)[:380],
                choices={a: base for a in arms},
            )
            print(r["id"], traceback.format_exc(), flush=True)
    P.flush()
    assert all(x in legal for x in info["choices"].values())
    info.update(seconds=time.monotonic() - t)
    return info


def register():
    paths = [
        SRC / a for a in ["screen.py", "decision.py", "sources_v2.py", "lab.py"]
    ] + [
        RUN / "sources-pin.json",
        RUN / "prefixes.json",
        PHASE1 / "search.py",
        RELEASE / "candidate/paired_response.py",
        BLIND / "search_speed.py",
        PHASE1 / "freeze.json",
    ]
    return pin(
        "screen",
        paths,
        dict(
            menu="P W R F in E1, P W in E2. Final A retained on zero opportunity or failed confirmation. Independently pair each new action with A. K/K positions only. 4 new proposal + 4 different confirmation sheets. Independent 2 more for evaluation.",
            primary="E2 W-P with full A follow-up. Each cluster equal. Both opponents equal. K continuation secondary, difference of effects interaction. Unpaired missing != draw. Pilot first four clusters only.",
            caps=[64, 8],
            assessment="No online training or release. Source, screen and scoring data separate.",
        ),
    )


def results(stage, rows):
    counts = Counter()
    for rec in rows:
        if rec.get("unavailable"):
            counts["technical"] += 1
            continue
        if rec.get("fallback"):
            counts[rec["fallback"]] += 1
        if rec["k"] == 0:
            counts["k_zero"] += 1
        for name, cmd in rec["choices"].items():
            if cmd != rec["A"]:
                counts[name + "_changed"] += 1
        if rec["choices"]["P"] != rec["choices"]["W"]:
            counts["WP_disagree"] += 1
    return dict(
        stage=stage,
        done=len(rows),
        counts=dict(counts),
        elapsed_s=sum(r["seconds"] for r in rows),
    )


def run(P, stage, rows, seal):
    records = []
    for r in rows:
        check()
        target = folder("screen", r["id"])
        if not target.exists():
            t = time.monotonic()
            report(
                stage,
                "提名与独立确认",
                current=r["id"],
                total=len(rows),
                **{k: v for k, v in results(stage, records).items() if k != "stage"},
            )
            try:
                info = build(P, r)
            except (ValueError, KeyError, IndexError, RuntimeError, TypeError) as exc:
                if any(
                    q in str(exc).lower()
                    for q in ("cuda", "memory", "winerror", "access violation")
                ):
                    raise
                print(traceback.format_exc(), flush=True)
                info = dict(
                    id=r["id"],
                    unavailable=True,
                    error=repr(exc)[:360],
                    seconds=time.monotonic() - t,
                )
            info.update(pin=seal, source_sha=r["sha"])
            write(target, info)
        z = read(target)
        assert z["pin"] == seal and z["source_sha"] == r["sha"]
        records.append(z)
        print(
            "screen",
            stage,
            r["id"],
            round(z["seconds"], 2),
            z.get("fallback", z.get("error", "ok")),
            z.get("choices"),
            flush=True,
        )
        if len(records) >= 3 and all(
            y.get("unavailable") or y.get("fallback") == "simulation_rejected"
            for y in records[-3:]
        ):
            raise RuntimeError(
                "three consecutive technical errors, inspect before resuming"
            )
    report(
        stage,
        "候选已封存",
        total=len(rows),
        **{k: v for k, v in results(stage, records).items() if k != "stage"},
    )
    write(
        RUN / (stage + "-summary.json"),
        dict(
            results(stage, records),
            pin=seal,
            items={x["id"]: sha(folder("screen", x["id"])) for x in records},
        ),
    )


def main():
    assert verify("sources") == read(RUN / "prefixes.json")["audit"]["digest"]
    seal = register()
    rows = read(RUN / "prefixes.json")["rows"]
    with ExitStack() as stack:
        report("E1", "加载模型，复核 r164")
        p = init(stack)
        q = fixture(p)
        print("r164", q, flush=True)
        write(RUN / "r164.json", q)
        run(p, "E1", [r for r in rows if r["id"].startswith("E1-")], seal)
        run(
            p,
            "pilot",
            [r for r in rows if r["id"].startswith("E2-") and r["group"] < 4],
            seal,
        )


if __name__ == "__main__":
    try:
        main()
    except Pause:
        sys.exit(75)
