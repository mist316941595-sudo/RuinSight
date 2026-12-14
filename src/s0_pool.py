"""Offline S0 dataset intake. No E1/E2 observations, trajectories, decisions or labels."""
import sys
import json
import tarfile
import subprocess
import collections
import random
import itertools
from pathlib import Path
from lab import SRC, RUN, LAST, PHASE1, BLIND, OLD, arena, read, write, sha, fingerprint, environment
from factor_common import DEEP, PREVIOUS, team_from_pack

OUT = RUN.parent / "S0-20261212"
ARCHIVE = arena.CACHE.parent / "gen9ou-preview" / "gen9ou-bff785c8.tar.gz"
SEED = 1212304


def intake():
    # Read roster metadata only. No results, roots, prefixes or simulator orders.
    catalog = read(LAST / "team-pool.json")
    assert sha(ARCHIVE) == catalog["archive_sha"]
    by_id = {t["id"]: t["roster"] for t in catalog["teams"]}
    history = read(OLD / "registration.json")
    deep = read(DEEP / "registration.json")
    teams = {
        "E1_E2": [by_id[i] for row in read(RUN / "rosters.json")["entries"] for i in row["teams"]],
        "prior_whole": [t["roster"] for pair in read(LAST / "registration.json")["rosters"] for t in pair],
        "external_bank": [t["roster"] for t in read(BLIND / "team-bank.json")["teams"]],
        "old_roots": [t for r in history["roots"] for t in r["teams"]],
        "deep": [team_from_pack(t["pack"]) for t in deep["teams"] + deep["boards"]],
        "prior_pairs": [team_from_pack(pack) for r in history["games"] +
                        read(PREVIOUS / "registration.json")["schedule"] for pack in r["spec"]["packs"]],
    }
    reserved = sorted({tuple(sorted(s)) for rows in teams.values() for s in rows})
    assert len(teams["E1_E2"]) == 96 and all(len(s) == 6 for s in reserved)
    items = []
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".gen9ou_team"):
                items.append(dict(id=member.name, text=tar.extractfile(member).read().decode("utf-8")))
    rng = random.Random(SEED)
    rng.shuffle(items)
    proc = subprocess.run(
        ["node", str(SRC / "s0_teams.cjs")],
        input=json.dumps(dict(reserved=reserved, exclude=catalog["excluded"], entries=items)).encode(),
        check=True, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    out = json.loads(proc.stdout)
    assert sum(out["stats"].values()) == len(items)
    out.update(seed=SEED, reserved=len(reserved), sections={k:len(v) for k,v in teams.items()},
               excluded=len(catalog["excluded"]), archive=sha(ARCHIVE), raw=len(items),
               code=sha(SRC / "s0_teams.cjs"), reserved_sha=fingerprint(reserved))
    return out


def cores(t):
    return {"|".join(k) for k in itertools.combinations(sorted(t["base"]), 5)}


if __name__ == "__main__":
    path = OUT / "intake.json.gz"
    if not path.exists():
        write(path, intake())
    doc = read(path)
    assert doc["code"] == sha(SRC / "s0_teams.cjs") and sha(ARCHIVE) == doc["archive"]
    print(doc["stats"], doc["reserved"], collections.Counter((r["style"], r["nearCatalog"]) for r in doc["teams"]))
