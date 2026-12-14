"""S1 pilot. Separate train, public reanalysis, and whole-game development partitions."""
import os,sys,random,subprocess
from pathlib import Path
from contextlib import contextmanager
from collections import Counter
import lab
from lab import SRC,BASE,BLIND,RELEASE,PHASE1,TERMINAL,sha,now,read,write,save_text,fingerprint,arena
import e3_design as e3
from s0_pool import cores

ROOT=BASE/"runs"/"S1-20261213"
STOP=ROOT/"PAUSE"
SEED=12130811
BASELINE=e3.model_path("full")
MODES=("frozen","ppo","pair","joint")
GPU="cuda:0"

@contextmanager
def own_run():
    other=lab.RUN
    lab.RUN=ROOT
    try:
        yield
    finally:
        lab.RUN=other


@contextmanager
def lock(name):
    with own_run(),lab.guard(name) as ok:
        yield ok


def busy(name):
    with lock(name) as ok:
        return not ok


def check():
    if STOP.exists():
        raise lab.Pause()


def tick(name,phase,**fields):
    write(ROOT/"state"/(name+".json"),dict(phase=phase,time=now(),pid=os.getpid(),**fields))


def env(tag):
    with own_run():
        x=lab.environment("S1-"+tag)
    x.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",PYTHONIOENCODING="utf-8",PYTHONHASHSEED="12130811",
             CUBLAS_WORKSPACE_CONFIG=":4096:8")
    return x


def spawn(tag,script,*args):
    d=ROOT/"logs"
    d.mkdir(parents=True,exist_ok=True)
    with (d/(tag+".log")).open("ab",buffering=0) as out:
        p=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(SRC/script),*args],env=env(tag),
              cwd=RELEASE,stdin=subprocess.DEVNULL,stdout=out,stderr=out,
              creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
    write(ROOT/"state"/(tag+"-pid.json"),dict(at=now(),pid=p.pid))
    return p


def dst(kind,idx):
    return ROOT/kind/(str(idx)+".json.gz")


def shard(idx):
    return ROOT/"arrays"/(idx+".npz")


def prepare():
    plan,pin=e3.verify()
    end=read(e3.OUT/"complete.json")
    assert end["pin"]==pin and end["results"]==sha(e3.OUT/"results.json")
    reg=read(e3.TRAIN/"rosters.json")
    corpus=read(e3.TRAIN/"intake.json.gz")
    known={x["id"]:x for x in corpus["teams"]}
    prior=[a for row in reg["pairs"] for a in row["teams"]]+reg["reserve_ids"]+[t for r in plan["blocks"] for t in r["rosters"]]
    used=set(corpus["protectedCores"])
    for k in prior:
        used.update(cores(known[k]))
    rng=random.Random(SEED)
    train_ids=[a for r in reg["pairs"] if r["stage"]=="train" for a in r["teams"]]
    assert len(train_ids)==len(set(train_ids))==384
    previous_pairs={tuple(sorted(r["teams"])) for r in reg["pairs"]}
    league=[]
    # Two new independent shuffles of the training-only roster pool. New games and seeds.
    for cycle in range(2):
        ids=train_ids.copy()
        while True:
            rng.shuffle(ids)
            formed=[tuple(sorted(ids[i:i+2])) for i in range(0,384,2)]
            if not previous_pairs.intersection(formed):
                previous_pairs.update(formed)
                break
        seats=[0,1]*96
        rng.shuffle(seats)
        # Stratified blocks keep even the early part of the schedule mixed.
        for start in range(0,192,12):
            rivals=["s0"]*4+["k"]*3+["foul"]*4+["local"]
            rng.shuffle(rivals)
            pairing=set(rng.sample(range(12),3))
            for i,foe in enumerate(rivals):
                k=start+i
                a,b=ids[2*k:2*k+2]
                n=len(league)
                spec=dict(id=f"s1t{n:03d}",seat=seats[k],packs=[known[a]["pack"],known[b]["pack"]],
                          seed=[rng.randrange(65536) for _ in range(4)])
                league.append(dict(id=spec["id"],spec=spec,teams=[a,b],rival=foe,cycle=cycle,
                             pair_from=rng.randint(1,10) if i in pairing else None,
                             policy_seed=rng.randrange(2**52)))
    assert len(league)==384 and sum(g["pair_from"] is not None for g in league)==96
    assert len({tuple(g["spec"]["seed"]) for g in league})==384
    unused=[t for t in corpus["teams"] if not used.intersection(cores(t))]
    rng.shuffle(unused)
    def pick(style):
        t=next(t for t in unused if t["style"]==style and not used.intersection(cores(t)))
        used.update(cores(t))
        return t
    games=[]
    for i in range(16):
        pair=[pick(style) for style in (("offense","balance"),("bulky_offense","balance"),("offense","bulky_offense"))[i%3]]
        rng.shuffle(pair)
        spec=dict(id=f"s1d{i:02d}",packs=[t["pack"] for t in pair],seed=[rng.randrange(65536) for _ in range(4)])
        for rival in ("k","foul"):
            for seat in (0,1):
                modes=list(MODES)
                rng.shuffle(modes)
                for mode in modes:
                    games.append(dict(group=i,id=f"{spec['id']}-{rival}-{seat}-{mode}",rival=rival,arm=mode,
                                      spec=dict(spec,seat=seat),teams=[t["id"] for t in pair]))
    assert len(games)==256 and len(set(g["id"] for g in games))==256
    return dict(seed=SEED,source="E3 full epoch 6, original visible prior and exact legal K map",league=league,
        eval=games,base=sha(BASELINE),previous=end["results"],
        method="Frozen S0 actual categorical samples in ordinary free decisions. Greedy for forced decisions. Search disabled. Store old probabilities, value, selected action and terminal score. No offline action labels for PPO.",
        pairs="96 prechosen games. Take first ordinary request from the assigned turn on with a second action at least 2%. Compare top two on 4 independently sampled public sheets. Frozen greedy S0 continues. No true opposing pack, no winner selection.",
        challenge="Bounded adapter on frozen action embeddings. Compare no update, PPO alone, public paired distillation alone, and joint. Equal training passes and starting state. Cap empirical forward KL. No Q argmax.",
        test="16 new roster pairs. Fixed greedy deployment against K and historical Foul Play, both seats, same seed. Joint minus frozen is primary, equal weight per foe then team pair. Paired cluster bootstrap and missing bounds. Other arms diagnostic. No automatic release or further generation.",
        exclusions="No prior dev or evaluation trajectories used as training. No shared five base species with registered train, dev or reserve in new dev. Historical catalogue neighbours remain; no pure stall. Paused or missing games never count as draws.")


def seal(stage,files,design):
    path=ROOT/(stage+"-pin.json")
    data=dict(files={str(p):sha(p) for p in files},protocol=design)
    if not path.exists():
        write(path,data)
    assert read(path)==data
    return fingerprint(data)


def verify(stage):
    d=read(ROOT/(stage+"-pin.json"))
    for path,h in d["files"].items():
        assert sha(path)==h,path
    return d["protocol"],fingerprint(d)


def register():
    spec=prepare()
    inputs=[SRC/n for n in ("s1_io.py","s1_play.py","e3_design.py","e3_play.py","s0_features.py","s0_collect.py",
            "s0_network.py","decision.py","lab.py")]
    inputs+=[BASELINE,e3.OUT/"registration.json",e3.OUT/"complete.json",e3.TRAIN/"trained.json",
             e3.TRAIN/"rosters.json",e3.TRAIN/"intake.json.gz",BLIND/"arena.py",BLIND/"foul_seat.py",
             RELEASE/"judge.cjs",RELEASE/"replay.cjs",RELEASE/"app/player.py",
             arena.RESEARCH/"counterfactual/framework_foul_benchmark.py",
             arena.RESEARCH/"counterfactual/framework_foul_seat.py"]
    return seal("league",inputs,spec)


if __name__=="__main__":
    print(register(),now())
