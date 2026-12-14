"""S1R. Predeclare close decisions using S0 logits only. Isolate both labels and evaluation."""
import sys,os,time,subprocess,random,traceback
from pathlib import Path
from collections import Counter
from contextlib import contextmanager,ExitStack
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import lab
from lab import BASE,SRC,RELEASE,PHASE1,TERMINAL,BLIND,read,write,save_text,sha,fingerprint,now,arena
import s1_io as s1

RUN=BASE/"runs"/"S1R-20261213"
PAUSE=RUN/"PAUSE"
SEED=12131832
LIMIT=1.5
ARMS=("frozen","ppo","pair","joint","rerank","sham")


@contextmanager
def scope():
    saved=lab.RUN
    lab.RUN=RUN
    try:
        yield
    finally:
        lab.RUN=saved


@contextmanager
def lock(name):
    with scope(),lab.guard(name) as ok:
        yield ok


def busy(name):
    with lock(name) as ok:
        return not ok


def dst(kind,key):
    return RUN/kind/(str(key)+".json.gz")


def check():
    if PAUSE.exists():
        raise lab.Pause()


def signal(name,phase,**kw):
    write(RUN/"state"/(name+".json"),dict(pid=os.getpid(),time=now(),phase=phase,**kw))


def launch(name,script,*commands):
    with scope():
        env=lab.environment("s1r_"+name)
    env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="12130811",
               PYTHONIOENCODING="utf-8",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    folder=RUN/"logs"
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(name+".log")).open("ab",buffering=0) as out:
        p=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(SRC/script),*commands],
                 env=env,cwd=RELEASE,stdin=subprocess.DEVNULL,stdout=out,stderr=out,
                 creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
    write(RUN/"state"/(name+"-pid.json"),dict(pid=p.pid,at=now()))
    return p


def seal(key,files,protocol):
    f=RUN/(key+".json")
    record=dict(code={str(p):sha(p) for p in files},protocol=protocol)
    if not f.exists():
        write(f,record)
    assert read(f)==record,"registration already exists with different parameters"
    return fingerprint(record)


def verify(key):
    r=read(RUN/(key+".json"))
    for path,h in r["code"].items():
        assert sha(Path(path))==h,path
    return r["protocol"],fingerprint(r)


def schedule(league):
    # No new team may share a five-species core with an earlier registered team.
    pool=read(s1.e3.TRAIN/"intake.json.gz")
    prev=read(s1.e3.TRAIN/"rosters.json")
    known={t["id"]:t for t in pool["teams"]}
    avoid={t for j in prev["pairs"] for t in j["teams"]}|set(prev["reserve_ids"])
    avoid.update(t for j in s1.e3.verify()[0]["blocks"] for t in j["rosters"])
    avoid.update(t for j in league["eval"] for t in j["teams"])
    used=set(pool["protectedCores"])
    for k in avoid:
        used.update(s1.cores(known[k]))
    possible=[t for t in known.values() if not used.intersection(s1.cores(t))]
    rng=random.Random(SEED)
    rng.shuffle(possible)
    def pick(style):
        t=next(t for t in possible if t["style"]==style and not used.intersection(s1.cores(t)))
        used.update(s1.cores(t))
        return t
    # Prioritise rare balance teams before drawing from larger buckets.
    a=[pick("balance") for _ in range(10)]+[pick("offense") for _ in range(22)]
    b=[pick("bulky_offense") for _ in range(32)]
    rng.shuffle(a)
    cases=[]
    for i,teams in enumerate(zip(a,b)):
        teams=list(teams)
        rng.shuffle(teams)
        seed=[rng.randrange(65536) for _ in range(4)]
        for seat in (0,1):
            for foe in ("k","foul"):
                key=f"r{i:02d}-{seat}-{foe}"
                arm_order=list(ARMS)
                rng.shuffle(arm_order)
                cases.append(dict(id=key,group=i,foe=foe,order=arm_order,
                    teams=[t["id"] for t in teams],spec=dict(id=key,seat=seat,seed=seed,packs=[t["pack"] for t in teams])))
    assert len(cases)==128 and len(set(c["id"] for c in cases))==128
    return cases


def enroll():
    spec,lp=s1.verify("league")
    _,sp=s1.verify("study")
    trained=read(s1.ROOT/"trained.json")
    done=read(s1.ROOT/"complete.json")
    assert done["result"]==sha(s1.ROOT/"result.json") and trained["provenance"]["study"]==sp
    tasks=[]
    sources={}
    for job in spec["league"]:
        k=job["id"]
        f=s1.dst("league",k)
        g=read(f)
        sources[k]=sha(f)
        assert g["job"]==job and g["pin"]==lp and g["shard"]==sha(s1.shard(k))
        if g.get("public"):
            sources[k+"-pairs"]=sha(s1.dst("pairs",k))
        with np.load(s1.shard(k),allow_pickle=False) as x:
            p,old,turns=x["prob"],x["old"],x["turn"]
        rows=[r for r in g["rows"] if r["seat"]==job["spec"]["seat"] and "sample" in r["detail"]]
        assert len(rows)==len(p)
        top=np.argsort(-p,axis=1,kind="stable")[:,:2]
        gap=old[np.arange(len(p)),top[:,0]]-old[np.arange(len(p)),top[:,1]]
        ids=sorted(np.where(gap<=LIMIT)[0].tolist(),key=lambda i:(gap[i],i))
        chosen=[]
        for i in ids:
            if any(abs(turns[i]-turns[t])<5 for t in chosen):
                continue
            t,u=top[i].tolist()
            r=rows[i]
            assert r["detail"]["sample"]==i and p[i,u]>=.02
            chosen.append(i)
            tasks.append(dict(id=f"{k}-{i}",game=k,index=i,turn=int(turns[i]),gap=float(gap[i]),
                indices=[t,u],choices=[r["legal"][t],r["legal"][u]],seat=job["spec"]["seat"],
                view_sha256=r["detail"]["view"],source=sources[k],shard=g["shard"]))
            if len(chosen)==2:
                break
    assert fingerprint(sources)==trained["provenance"]["sources"]
    assert len(tasks)==452 and len({j["game"] for j in tasks})==300
    plan=dict(roots=tasks,dev=schedule(spec),league=lp,study=sp,seed=SEED,
         rules="From training games only. Ordinary choices with gap <=1.5. Take minimum gap then next minimum at least five turns apart. No outcome filter. Four compatible public sheets, two S0 rivals and two K, common first response and battle RNG. Incomplete roots excluded and counted.",
         evaluation="32 new pairs, both seats, K and historic Foul. Compare original S1 arms and direct two-action reranking against S0, plus a random switch control calibrated on training. Same own-view history uses the same Foul search. No promotion, no S2.")
    files=[SRC/"s1r_data.py",s1.ROOT/"complete.json",s1.ROOT/"trained.json",s1.ROOT/"league-pin.json",
           s1.ROOT/"study-pin.json",RELEASE/"support"/"private_inputs.py",RELEASE/"judge.cjs"]
    files.extend(s1.ROOT/"models"/(m+".pt") for m in s1.MODES)
    return seal("data-pin",files,plan)


def reconstruct(task):
    """Only the referee sees team packs. The labeler receives a single-seat information set."""
    from player import NodePipe
    from private_inputs import own_packet
    f=s1.dst("league",task["game"])
    assert task["source"]==sha(f)
    rec=read(f)
    seat=task["seat"]
    history=[]
    actor=NodePipe(RELEASE/"judge.cjs")
    try:
        actor.ask(rec["job"]["spec"])
        actor.send(dict(orders=rec["orders"]))
        rows=iter(rec["rows"])
        while True:
            check()
            frame=actor.receive()
            orders={}
            for packet in frame["packets"]:
                row=next(rows)
                assert (row["batch"],row["seat"],row["legal"])==(frame["batch"],packet["seat"],packet["legal"])
                if seat==packet["seat"]:
                    view=own_packet({k:packet[k] for k in ("req","lines","legal","preview","own") if k in packet},seat)
                    if row["detail"].get("sample")==task["index"]:
                        assert row["detail"]["view"]==task["view_sha256"]
                        assert [packet["legal"][j] for j in task["indices"]]==task["choices"]
                        sample={k:task[k] for k in ("game","index","seat","turn","view_sha256","choices","indices")}
                        sample["id"]=sample.pop("game")
                        return dict(sample,current=view,history=history)
                    history.append(dict(packet=view,played=row["command"]))
                orders[str(packet["seat"])]=row["command"]
            actor.send(dict(batch=frame["batch"],actions=orders))
    finally:
        # The referee needs to finish receiving commands. Drain with the archived actions,
        # without exposing subsequent packets to the scorer.
        try:
            if "frame" in locals() and "packets" in frame and sys.exc_info()[0] is None:
                suffix={}
                for row in rec["rows"]:
                    if row["batch"]>=frame["batch"]:
                        suffix.setdefault(row["batch"],{})[str(row["seat"])]=row["command"]
                for batch,moves in suffix.items():
                    actor.send(dict(batch=batch,actions=moves))
                    final=actor.receive()
                outcome=final["outcome"]
                assert outcome["score"]==rec["outcome"]["score"] and not outcome["fallbacks"]
        finally:
            actor.close()


def collect(tag):
    from foul_worker import historical
    import s1_pairs as pairs
    import expert_public_particles as sampler
    from unittest.mock import patch
    plan,pin=verify("data-pin")
    s1.verify("study")
    s1.verify("league")
    with scope(),lock(tag) as free,ExitStack() as stack:
        assert free
        signal(tag,"加载 S₀ 与公开信念采样器")
        eng=pairs.Engine(stack)
        sampler.initialize(eng.P.native.bank)
        io=historical()
        srv=tuple(stack.enter_context(io.Process(["node",str(TERMINAL/"particle.cjs")])) for _ in range(2))+(io,)
        # Bind the unchanged S1 simulator to this run's output and pause paths in this process only.
        stack.enter_context(patch.object(pairs,"dst",dst))
        stack.enter_context(patch.object(pairs,"check",check))
        errors=0
        tasks=plan["roots"] if tag=="labels" else plan["roots"][::-1]
        for task in tasks:
            check()
            k=task["id"]
            with lock("root-"+k) as acquired:
                if not acquired:
                    continue
                f=dst("pairs",k)
                if f.exists():
                    r=read(f)
                    assert r["pin"]==pin and r["task"]==task
                    continue
                signal(tag,"公开局面重评",case=k,turn=task["turn"])
                start=time.monotonic()
                view=dst("public",k)
                if not view.exists():
                    write(view,reconstruct(task))
                root=read(view)
                assert set(root)=={"id","index","seat","turn","view_sha256","choices","indices","history","current"}
                assert all(root[q]==task[q] for q in ("index","seat","turn","view_sha256","choices","indices"))
                key=fingerprint([pin,task,sha(view)])
                try:
                    data=pairs.reanalyse(eng,srv,k,root,key)
                    errors=0
                except (ValueError,KeyError,IndexError,RuntimeError) as exc:
                    if any(t in str(exc).lower() for t in ("cuda","memory","winerror","child closed","device","broken pipe")):
                        raise
                    traceback.print_exc()
                    data=dict(error=repr(exc)[:460])
                    errors+=1
                write(f,dict(data,task=task,pin=pin,view=sha(view),seconds=time.monotonic()-start))
                print(now(),k,data.get("delta",data.get("error")),flush=True)
                if errors>=8:
                    raise RuntimeError("consecutive failures, inspect the reconstruction log")
        signal(tag,"重评通道完成")


if __name__=="__main__":
    try:
        if sys.argv[1]=="enroll":
            print(enroll())
        else:
            collect(sys.argv[1])
    except lab.Pause:
        sys.exit(75)
