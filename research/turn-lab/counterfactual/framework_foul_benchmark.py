"""Frozen A against the last upstream Foul Play commit on the 2025 finals' public branch."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
COMMIT="ff226370f731908a8eecd4da941a261971bea449"
STATS="0ec1ad0a5f0aabbb1e56dd0f39a5f9cf5ea133ab074970f5cf33a296d3913764"
SIDES=("A","historical_Foul_Play")


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wire(value):
    return json.dumps(value,separators=(",",":"),sort_keys=True,ensure_ascii=True).encode()


def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    buf=wire(data)+b"\n"
    if p.exists():
        if p.read_bytes()!=buf: raise ValueError(f"Immutable record changed: {p}")
    else:
        temp=p.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(buf)
        temp.replace(p)


def register(a):
    import tarfile
    source=read(a.source)
    assert source["stage"]=="development" and source["n_pairs"]==4 and len(source["excluded"])==3
    if sha(a.upstream_tar)!="7a15a3ffdb50aa72f45bbf4ef7c9c77d9dba1630084ad6b48ac62502b5d3883f":
        raise ValueError("Historical upstream archive mismatch")
    sources={}
    with tarfile.open(a.upstream_tar) as tar:
        for member in tar:
            name=member.name.removeprefix("foul-play-"+COMMIT+"/")
            if member.isfile() and (name.startswith(("fp/","data/")) or name in ("constants.py","config.py")):
                if name.endswith((".py",".json")):
                    sources[name]=hashlib.sha256(tar.extractfile(member).read()).hexdigest()
    assert "fp/run_battle.py" in sources and "data/pkmn_sets/gen9ou.json" in sources
    write(a.suite/"upstream-source.json",sources)
    selected=sorted((r for r in source["cases"] if r["variant"]=="A-neural-tree" and r["opponent"]=="native_fusion"
                     and r["pair"] in (2,3)),key=lambda r:(r["pair"],r["flip"],r["seat"]))
    assert len(selected)==8
    fixtures=[]
    for i,c in enumerate(selected):
        old=a.source.parent/c["path"]
        assert sha(old)==c["plan"]
        g,=read(old)["games"]
        assert g["actorSide"]==c["seat"]
        actors=list(SIDES) if c["seat"]==0 else list(reversed(SIDES))
        g.update(seed=f"public-foul-nov2025-v1|{c['pair']}|{c['flip']}",variant="historical_foul_play",actors=actors)
        member=f"games/{i:04d}.json"
        write(a.suite/member,{"games":[g]})
        fixtures.append(dict(index=i,path=member,sha=sha(a.suite/member),seat=c["seat"],flip=c["flip"],
                             roster=c["pair"],old_plan=c["plan"]))
    write(a.suite/"registration.json",dict(fixtures=fixtures,source=sha(a.source),excluded=source["excluded"],
          policy_sources=sha(a.suite/"upstream-source.json"),
          head="84c7009c06b23fc829b8545b4b54f2c7c7fd0634a0a43b2f82c9bef785e596e8",
          defaults=source["defaults"]|source["config"],commit=COMMIT,engine="0.0.46/gen9-terastallization",
          upstream_data_2025_10=STATS,search_per_world_ms=500,root_processes=4,change_budget_after_start=False,
          lead_A=source["preview"],lead_Foul="upstream handle_team_preview, private request and public preview only",
          software_failures="No substitute actions. Retain failed games and bound their scores from 0 to 1.",
          primary="Official A score on all eight games with unresolved outcomes bounded; four legs per roster."))
    print(sha(a.suite/"registration.json"))


class External:
    def __init__(self,a):
        self.seat=None
        self.source=a.historic.resolve()
        for rel,pin in read(a.suite/"upstream-source.json").items():
            if sha(self.source/rel)!=pin:raise ValueError(("Historical source changed",rel))
        assert sha(self.source/"data/smogon_stats_cache/gen9ou-0.json")==STATS
        env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(a.engine.resolve()),str(self.source)]),
                 FOUL_HISTORIC=str(self.source),FOUL_HISTORIC_ENGINE=str(a.engine.resolve()),
                 PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",PYTHONHASHSEED="0")
        self.child=subprocess.Popen([str(a.foul_python),"-u","-B",str(HERE/"framework_foul_seat.py")],
             cwd=self.source,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.ready=json.loads(self.child.stdout.readline())
        assert self.ready["ready"] and self.ready["search_ms"]==500 and self.ready["processes"]==4
        self.traffic=Counter()

    def ask(self,request):
        self.child.stdin.write(wire(request)+b"\n")
        self.child.stdin.flush()
        line=self.child.stdout.readline()
        if not line: raise RuntimeError(f"Historical Foul Play exited with {self.child.poll()}")
        response=json.loads(line)
        if "error" in response: raise ValueError(response)
        assert response["selection_parity"]
        self.traffic.update(requests=1,worlds=response["worlds"],visits=sum(response["visits"]))
        return response

    def preview(self,spec):
        self.seat=1-spec["actorSide"]
        view=json.loads(subprocess.check_output(["node",str(HERE/"framework_foul_preview.cjs")],
             input=wire(dict(spec=spec,seat=self.seat))))
        # Role-independent seed and common official chance for a given physical team arrangement.
        seed=f"historical-foul|{spec['seed']}|p{self.seat+1}"
        response=self.ask(dict(op="preview",player=view,seed=seed))
        order=response["command"].split("|")[0].split()[1]
        assert sorted(order)==list("123456")
        return int(order[0])-1, dict(response=response,view=hashlib.sha256(wire(view)).hexdigest(),seed=seed,seat=self.seat)

    def turn(self,p):
        from orders import canonical
        assert p["seat"]==self.seat
        view={k:p[k] for k in ("id","lines","req")}
        response=self.ask(dict(op="turn",player=view))
        raw=response["command"].removeprefix("/choose ").removeprefix("/")
        physical=canonical(raw,p["req"])
        if physical not in p["legal"]: raise ValueError(("Upstream returned an illegal order",raw,p["legal"]))
        return physical,dict(response=response,view=hashlib.sha256(wire(view)).hexdigest())

    def close(self):
        if self.child.poll() is None:
            try:
                self.child.stdin.write(b'{"close":true}\n')
                self.child.stdin.flush()
            except (BrokenPipeError,OSError):
                pass
            try:
                self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
        self.child.stdin.close()
        self.child.stdout.close()


class PublicSeats:
    def __init__(self,neural,foul):
        self.neural,self.foul=neural,foul
        self.native=neural.native

    def start(self,a_seat):
        self.a_seat=a_seat
        self.neural.start(a_seat)
        self.histories=self.neural.histories.copy()
        self.histories[1-a_seat]=SimpleNamespace(commit=lambda r,cmd,updated:r["menu_position"])

    def choose(self,seat,p,game):
        if seat==self.a_seat:
            return self.neural.choose(seat,p,game)
        start=perf_counter()
        cmd,details=self.foul.turn(p)
        index=p["legal"].index(cmd)
        row=dict(decision=details,menu_position=index)
        audit=dict(seat=seat,batch=p["arenaBatch"],id=p["id"],view=details["view"],legal=p["legal"],command=cmd,
                   raw=details["response"]["command"],transport_kind="official_legal_menu",alias_indices=[index],
                   worlds=details["response"]["worlds"],visits=sum(details["response"]["visits"]),seconds=perf_counter()-start)
        return row,audit


def setup(a):
    from framework_duel import RELEASE
    manifest=a.release/"files.json"
    if not manifest.exists():manifest=a.release.parent/"files.json"
    assert sha(manifest)==RELEASE
    pins=read(manifest)
    lab=a.release/"gen9ou-research/turn-lab"
    assert all(sha(a.release/k)==v for k,v in pins.items() if k.startswith("gen9ou-research/"))
    assert sha(a.donors)==pins["inputs/public-donors.json"]
    os.environ["EXPERT_LAB"]=str(lab)
    for q in (lab,lab/"gpu-pilot",lab/"counterfactual"):sys.path.insert(0,str(q))


def play(a):
    sys.path.insert(0,str(a.duel.resolve()))
    from framework_duel import Players,match
    setup(a)
    from strength_first_arena import exclusive
    reg=read(a.suite/"registration.json")
    assert reg["commit"]==COMMIT and sha(a.head)==reg["head"] and sha(a.suite/"upstream-source.json")==reg["policy_sources"]
    a.out.mkdir(parents=True,exist_ok=True)
    a.candidate=None
    with ExitStack() as stack:
        stack.enter_context(exclusive(a.out/"run.lock"))
        pl=Players(a,stack,reg["defaults"])
        registration=dict(suite=sha(a.suite/"registration.json"),runner=sha(Path(__file__)),
                upstream=sha(a.suite/"upstream-source.json"),preview=sha(HERE/"framework_foul_preview.cjs"),
                duel=sha(a.duel/"framework_duel.py"),seat=sha(HERE/"framework_foul_seat.py"),prefix=a.prefix,parity=pl.parity)
        write(a.out/"run.json",registration)
        for i,c in enumerate(reg["fixtures"]):
            if not a.begin<=i<a.end:continue
            folder=a.out/f"game-{i:04d}"
            if (folder/"result.json").exists():
                old=read(folder/"result.json")
                assert old["registration"]==registration and all(sha(folder/k)==v for k,v in old["files"].items())
                continue
            folder.mkdir(exist_ok=True)
            plan=a.suite/c["path"]
            assert sha(plan)==c["sha"]
            existing=sorted(folder.glob("attempt-*"))
            if len(existing)>=2:
                result=dict(kind="technical_unresolved",score=None,commands=0)
            else:
                foul=External(a)
                attempt=folder/f"attempt-{len(existing)+1:02d}"
                attempt.mkdir()
                try:
                    spec,=read(plan)["games"]
                    lead,preview=foul.preview(spec)
                    spec["leads"][1-c["seat"]]=lead
                    live=attempt/"played-plan.json"
                    write(live,dict(games=[spec]))
                    write(attempt/"foul-preview.json",dict(**preview,upstream=foul.ready))
                    result=match(PublicSeats(pl,foul),c,i,live,attempt,a)
                    result.update(foul_work=dict(foul.traffic),lead_foul=lead)
                except Exception as exc:
                    write(attempt/"error.json",dict(type=type(exc).__name__,error=str(exc)))
                    # A crashed/interrupted runtime must be recreated before a retry.
                    raise
                finally:
                    foul.close()
            files={f.relative_to(folder).as_posix():sha(f) for f in folder.glob("attempt-*/*") if f.is_file()}
            write(folder/"result.json",dict(case=i,source_plan=c["sha"],roster=c["roster"],A_seat=c["seat"],
                  registration=registration,files=files,**result))
            print(i,result["kind"],result["score"],flush=True)


def grade(a):
    reg=read(a.suite/"registration.json")
    counts=Counter()
    pairs={}
    open_count=0
    score=0
    for i,c in enumerate(reg["fixtures"]):
        folder=a.out/f"game-{i:04d}"
        r=read(folder/"result.json")
        assert r["case"]==i and r["registration"]["prefix"]==0 and r["registration"]["suite"]==sha(a.suite/"registration.json")
        assert all(sha(folder/k)==v for k,v in r["files"].items())
        v=r["score"]
        assert (v is not None)==r["kind"].startswith("official_") and v in (0,.5,1,None)
        counts[r["kind"]]+=1
        pairs.setdefault(c["roster"],[]).append(v)
        open_count+=v is None
        score+=v or 0
    vals=[v for group in pairs.values() for v in group]
    write(a.out/"summary.json",dict(points_A=score,registered=len(vals),A_wins=vals.count(1),Foul_wins=vals.count(0),
             official_ties=vals.count(.5),unresolved=open_count,by_roster=pairs,reasons=counts,
             all_game_A_score_bounds=[score/len(vals),(score+open_count)/len(vals)]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for k in ("register","run","grade"):
        s=sub.add_parser(k)
        s.add_argument("--suite",type=Path,required=True)
        if k=="register":
            s.add_argument("--source",type=Path,required=True)
            s.add_argument("--upstream-tar",type=Path,required=True)
        else:
            s.add_argument("--out",type=Path,required=True)
        if k=="run":
            for name in ("duel","release","head","donors","leaf","runtime","assets","historic","engine","foul-python"):
                s.add_argument("--"+name,type=Path,required=True)
            s.add_argument("--device",choices=("cuda","cpu"),default="cuda")
            s.add_argument("--begin",type=int,default=0)
            s.add_argument("--end",type=int,default=8)
            s.add_argument("--prefix",type=int,default=0)
            s.set_defaults(reverse=False)
    a=p.parse_args()
    {"register":register,"grade":grade,"run":play}[a.action](a)
