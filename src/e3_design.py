"""Prospective, non-promotion development games on fresh team pairs."""
import random,os,itertools
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import lab
from lab import SRC,BASE,RELEASE,BLIND,read,write,sha,fingerprint,save_text,now
import s0_io as old
from s0_pool import cores

TRAIN=old.ROOT
OUT=TRAIN.parent/"E3-20261212"
STOP=OUT/"PAUSE"
SEED=12123973
K_MODES=("full","local","linear","full_hidden","local_hidden","linear_hidden")
A_MODES=("full","local","k")
ARMS=("full","local","linear")


@contextmanager
def within():
    prev=lab.RUN
    lab.RUN=OUT
    try:
        yield
    finally:
        lab.RUN=prev


@contextmanager
def lock(tag):
    with within():
        with lab.guard(tag) as ok:
            yield ok


def active(tag):
    with lock(tag) as ok:
        return not ok


def check():
    if STOP.exists():
        raise lab.Pause()


def env(tag):
    with within():
        x=lab.environment("E3-"+tag)
    x.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",PYTHONIOENCODING="utf-8",PYTHONHASHSEED="12123973")
    return x


def model_path(arm):
    return TRAIN/"models"/arm/"selected.pt"


def validate_selection():
    t=read(TRAIN/"trained.json")
    assert t["gate"]==old.verify_gate()
    assert t["dataset"]==sha(TRAIN/"dataset.json") and t["comparison"]==sha(TRAIN/"comparison.json")
    assert t["pin"]==fingerprint([t["gate"],t["dataset"]])
    models=read(TRAIN/"comparison.json")
    for name in ARMS:
        r=models[name]
        assert sha(model_path(name))==r["selected"]
        trace=read(model_path(name).parent/"history.json")
        assert len(trace)==r["epochs"]==10 and r["best"]==min(trace,key=lambda x:x["criterion"])
    primary=min(ARMS,key=lambda a:models[a]["best"]["criterion"])
    assert primary=="full"
    return t


def slate():
    bank=read(TRAIN/"intake.json.gz")
    reg=read(TRAIN/"rosters.json")
    assert reg["intake"]==sha(TRAIN/"intake.json.gz")
    byid={t["id"]:t for t in bank["teams"]}
    seen=set(bank["protectedCores"])
    frozen=[i for r in reg["pairs"] for i in r["teams"]]+reg["reserve_ids"]
    for team in frozen:
        seen.update(cores(byid[team]))
    pool=[x for x in bank["teams"] if not cores(x)&seen]
    rng=random.Random(SEED)
    rng.shuffle(pool)
    grouped=Counter(t["style"] for t in pool)
    def choose(style):
        for team in pool:
            if team["style"]!=style or not cores(team).isdisjoint(seen):
                continue
            assert len(set(team["base"]))==6 and team["id"] not in frozen
            seen.update(cores(team))
            return team
        raise RuntimeError("insufficient novel rosters")
    blocks=[]
    for i in range(32):
        styles=[("balance","offense"),("bulky_offense","balance"),("offense","bulky_offense")][i%3]
        pair=[choose(k) for k in styles]
        rng.shuffle(pair)
        base=dict(id=f"rs2e3g{i:02d}",packs=[t["pack"] for t in pair],seed=[rng.randrange(65536) for _ in range(4)])
        item=dict(group=i,spec=base,rosters=[t["id"] for t in pair],styles=[t["style"] for t in pair],jobs=[])
        for foe in ("K","A"):
            if foe=="A" and i>=12:
                continue
            modes=list(K_MODES if foe=="K" else A_MODES)
            for seat in (0,1):
                arms=list(modes)
                if foe=="K" and seat==0:
                    arms.append("k")
                rng.shuffle(arms)
                for arm in arms:
                    item["jobs"].append(dict(group=i,seat=seat,arm=arm,foe=foe,
                        id=f"g{i:02d}-{foe}-{seat}-{arm}"))
        blocks.append(item)
    alljobs=[x for g in blocks for x in g["jobs"]]
    assert len({j["id"] for j in alljobs})==488
    assert Counter(j["foe"] for j in alljobs)=={"K":416,"A":72}
    return dict(seed=SEED,blocks=blocks,available=grouped,training_excluded=len(frozen),
      primary="Full epoch 6 with K prior against frozen A. Paired differential relative to K playing the same side against A. Report raw score, equal-weight paired difference, cluster interval and missing bounds.",
      secondary="Local and full vs A and K. Six variants vs K. Same packs, seed, preview and role reversal. No match uses the simultaneous opponent move. K/K control played once per pair. No mirroring into extra games.",
      statistics="Mean over the two seats per group; 10000 team-pair bootstrap draws seeded 12123973. Show full-group results, official totals, unobserved-score bounds, first deviations, timing and technical failures. No interim selection or promotion.",
      scope="Development only. Exclude five-family overlap with 480 train/dev teams, 12 reserved and registered opponents. Historical catalog neighbours exist. No fresh stall teams, no OOD-opponent claim.",
      limits="Original official end rules. No score for technical failures or censored games. Retry after operational interruption on the same spec only. Stop upon repeated systematic errors.")


def receipt(job):
    return OUT/"games"/job["foe"]/(job["id"]+".json.gz")


def record_plan():
    validate_selection()
    cert=read(OUT/"preflight.json")
    assert cert["source"]==sha(SRC/"e3_play.py") and cert["matching"]>0
    assert set(cert["cases"])==set(K_MODES) and all(x["replayed"]>0 for x in cert["cases"].values())
    plan=slate()
    sources=[SRC/p for p in ["e3_design.py","e3_play.py","e3_report.py","e3_control.py",
        "s0_network.py","s0_collect.py","s0_features.py","s0_io.py","s0_pool.py","decision.py","lab.py","sources_v2.py"]]
    sources += [TRAIN/p for p in ["gate.json","trained.json","comparison.json","dataset.json","rosters.json","intake.json.gz"]]
    sources += [model_path(name) for name in ARMS]+[OUT/"preflight.json"]
    sources += [BLIND/p for p in ["arena.py","one_native_seat.py","search_speed.py"]]
    sources += [RELEASE/p for p in ["app/player.py","app/room_feed.py","app/run.py","app/menu.cjs",
        "judge.cjs","replay.cjs","candidate/paired_response.py","support/score.py","support/private_inputs.py","pinned/registration.json"]]
    sealed=dict(protocol=plan,files={str(p):sha(p) for p in sources})
    path=OUT/"registration.json"
    if not path.exists():
        write(path,sealed)
    assert read(path)==sealed
    return fingerprint(sealed)


def verify():
    reg=read(OUT/"registration.json")
    for path,h in reg["files"].items():
        assert sha(path)==h,path
    validate_selection()
    assert reg["protocol"]==slate()
    return reg["protocol"],fingerprint(reg)


def jobs(plan):
    return [(j,dict(block["spec"],seat=j["seat"])) for block in plan["blocks"] for j in block["jobs"]]
