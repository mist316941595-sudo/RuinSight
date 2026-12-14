from bridge import *


def test():
    seal = sha(SRC / "bridge.py")
    result = {}
    with ExitStack() as stack:
        pool = resources(stack)
        for rival in ("kakuna", "foul"):
            for policy in ("K", "A"):
                j = dict(
                    cid="r164",
                    w=0,
                    foe=rival,
                    tail=policy,
                    action="move 3",
                    key=f"{seal[:8]}-{rival}-{policy}",
                    arms=["P", "W"],
                )
                # Exclusive historical test labels, never used as live evidence.
                j["cid"] = "r164" + seal[:8]
                report("validate", "工程分支", foe=rival, tail=policy)
                rec = start(
                    *pool, j, seal, test=True, limit=2 if policy == "A" else None
                )
                assert (
                    rec["trace"][0][
                        "0" if read(PHASE1 / "roots/r164.json.gz")["seat"] == 0 else "1"
                    ]["command"]
                    == "move 3"
                )
                result[rival + policy] = dict(
                    first=rec["first"],
                    batches=len(rec["trace"]),
                    proof=rec.get("proof"),
                )
                if policy == "A":
                    again = start(*pool, j, seal, test=True, limit=2)
                    assert (
                        again["trace"] == rec["trace"]
                        and rec["first"] == result[rival + "K"]["first"]
                    )
                else:
                    assert rec["proof"]["score"] == rec["score"]
                write(RUN / "bridge-probe-partial.json", result)
        write(
            RUN / "bridge-probe.json", dict(engine=seal, fixture="r164", result=result)
        )
        report("validate", "断点验证通过")


if __name__ == "__main__":
    test()
