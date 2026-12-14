"""Build a development-only slate from unused validated OU teams, never prior test matches."""

from lab import *
import itertools, random, collections


def enroll():
    path = RUN / "rosters.json"
    if path.exists():
        return read(path)
    reg = read(LAST / "registration.json")
    pool = read(LAST / "team-pool.json")
    forbidden = [t["roster"] for pair in reg["rosters"] for t in pair]

    def cores(names):
        return set(itertools.combinations(sorted(names), 5))

    seen = set().union(*(cores(r) for r in forbidden))
    rng = random.Random(12121401)
    teams = pool["teams"].copy()
    rng.shuffle(teams)
    chosen = {}

    def pick(style):
        for t in teams:
            c = cores(t["roster"])
            if t["style"] == style and c.isdisjoint(seen):
                assert (
                    t["id"] not in chosen
                    and "|".join(t["roster"]) not in pool["excluded"]
                )
                seen.update(c)
                chosen[t["id"]] = t
                return t
        raise ValueError("not enough " + style)

    # Reserve the two rare defensive cores before other assignments.
    stalls = [pick("stall"), pick("stall")]
    entries = []
    for stage, n in [("E1", 16), ("E2", 32)]:
        for i in range(n):
            a, b = [
                ("offense", "balance"),
                ("bulky_offense", "balance"),
                ("offense", "bulky_offense"),
            ][i % 3]
            pair = [pick(a), stalls.pop() if i == 0 else pick(b)]
            rng.shuffle(pair)
            entries.append(
                dict(
                    id=stage + "-" + str(i).zfill(2),
                    stage=stage,
                    group=i,
                    seat=rng.randrange(2),
                    teams=[x["id"] for x in pair],
                    styles=[x["style"] for x in pair],
                    packs=[x["pack"] for x in pair],
                    seed=[rng.randrange(65536) for _ in range(4)],
                )
            )
    assert len(chosen) == 96
    data = dict(
        entries=entries,
        seed=12121401,
        source_sha=sha(LAST / "team-pool.json"),
        excluded_sha=sha(LAST / "registration.json"),
        style=collections.Counter(t["style"] for t in chosen.values()),
        forbidden_recent=len(forbidden),
        design="Development only. Exclude previous 96 registered teams and their five-member cores. No repeated five-member core across the 96 selected teams. Old six-member catalog excluded upstream. This is not a claim of exclusion from every pretraining archive.",
    )
    write(path, data)
    return data


if __name__ == "__main__":
    print(enroll()["style"])
