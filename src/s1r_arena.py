"""Coupled trials. A shared action history represents one verified trajectory, not extra games."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json,itertools
from s1r_data import *
from s1r_fit import predict
import s1_play


class CoupledFoul(arena.Foul):
    def __init__(self):
        from framework_foul_benchmark import External,STATS
        root=arena.HIST/("foul-play-"+arena.FOUL_COMMIT)
        engine=arena.HIST/"engine046"
        for p,h in arena.read(arena.HIST/"suite-v2/upstream-source.json").items():
            assert sha(root/p)==h
        assert sha(root/"data/smogon_stats_cache/gen9ou-0.json")==STATS
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(engine,root))),FOUL_HISTORIC=str(root),
                  FOUL_HISTORIC_ENGINE=str(engine),HOLDOUT_FOUL_ADAPTER=str(arena.RESEARCH/"counterfactual"))
        self.external=External.__new__(External)
        self.external.traffic=Counter()
        self.external.child=subprocess.Popen([sys.executable,"-B","-u",str(SRC/"s1r_foul.py")],
            env=env,cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            r=json.loads(self.external.child.stdout.readline())
            self.external.ready=r
            assert r["ready"] and r["engine"]==arena.FOUL_ENGINE and r["search_ms"]==500 and r["processes"]==4
        except BaseException:
            self.external.close()
            raise

    def turn(self,p):
        cmd,info=self.external.turn(p)
        x=info["response"]
        return cmd,dict(history=x["view"],cached=x["cached"],visits=sum(x["visits"]),worlds=x["worlds"])


def smoke():
    # Old training case only. Same prefix twice, then two different own commands.
    from player import NodePipe
    plan,_=s1.verify("league")
    job=next(j for j in plan["league"] if j["rival"]=="foul")
    game=read(s1.dst("league",job["id"]))
    spec=job["spec"]
    me=spec["seat"]
    foe=1-me
    ref=CoupledFoul()
    try:
        results=[]
        for i in (0,1):
            sim=NodePipe(RELEASE/"judge.cjs")
            try:
                header=sim.ask(spec)
                orders=list(game["orders"])
                orders[foe]=ref.begin(spec,foe,header["previews"][foe])
                sim.send(dict(orders=orders))
                step=sim.receive()
                moves={p["seat"]:p for p in step["packets"]}
                choice,info=ref.turn(moves[foe])
                results.append((orders,choice,info))
                assert info["cached"]==bool(i)
                cmd=moves[me]["legal"][i]
                sim.send(dict(batch=step["batch"],actions={str(me):cmd,str(foe):choice}))
                # This transport probe is deliberately truncated. No game credit.
                sim.receive()
            finally:
                if sim.proc.poll() is None:
                    sim.proc.terminate()
                sim.close()
        assert results[0][:2]==results[1][:2]
        assert results[0][2]["history"]==results[1][2]["history"]
        print("shared Foul prefix OK",results[0][2],results[1][2],flush=True)
    finally:
        ref.external.close()


class Policies(s1_play.Policy):
    def __init__(self,eng,job,models,bundle,mode):
        super().__init__(eng,job,adapt=True)
        self.models,self.bundle,self.mode=models,bundle,mode

    def turn(self,p):
        check()
        return super().turn(p)

    def predict(self,x,mode):
        z,l,value=s1_play.evaluate(self.core,x)
        mask=x["mask"]
        orig=int(l.argmax())
        if int(x["kind"])!=0:
            return orig
        row,_=self.agent.session.pending
        legal=row["packet"]["legal"]
        view=row["node"].original_observation_sha
        votes={k:int(m(z,l,mask).argmax()) for k,m in self.models.items()}
        assert votes["frozen"]==orig
        best,null,gain=predict(self.bundle,z,l,mask,legal,view)
        votes.update(rerank=best,sham=null)
        assert set(votes)==set(ARMS) and all(mask[i] for i in votes.values())
        chosen=votes[self.mode]
        self.choice=dict(selected=legal[chosen],s0=legal[orig],votes={k:legal[i] for k,i in votes.items()},gain=gain)
        self.free+=1
        return chosen


def validate_pair(first,second,s):
    assert first["orders"]==second["orders"],"different lead"
    for batch in range(min(first["outcome"]["batches"],second["outcome"]["batches"])):
        x,y=({r["seat"]:r for r in g["rows"] if r["batch"]==batch} for g in (first,second))
        assert set(x)==set(y)
        if 1-s in x:
            l,r=x[1-s],y[1-s]
            assert l["command"]==r["command"],"opponent diverged on shared history"
            assert l["detail"].get("history")==r["detail"].get("history")
        if s in x:
            l,r=x[s],y[s]
            assert l["detail"]["view"]==r["detail"]["view"]
            assert l["detail"].get("votes")==r["detail"].get("votes")
            if l["command"]!=r["command"]:
                assert "votes" in l["detail"]
                return batch
    assert len(first["rows"])==len(second["rows"])
    assert first["outcome"]["score"]==second["outcome"]["score"]
    return None


def simulate(job,eng,models,bundle,ref):
    seat=job["spec"]["seat"]
    routes={}
    games={}
    failures={}
    for arm in job["order"]:
        if arm in routes:
            continue
        check()
        signal("eval","共同历史整局对照",case=job["id"],arm=arm)
        actor=Policies(eng,job,models,bundle,arm)
        rival=ref if job["foe"]=="foul" else s1_play.Fast(eng,"k")
        players=[None,None]
        players[seat]=actor
        players[1-seat]=rival
        try:
            game=arena.match(players,job["spec"],progress_every=0,overlap_rival=job["foe"]=="foul")
        except Exception as ex:
            if not s1_play.known_error(ex):
                raise
            failures[arm]=str(ex)[:320]
            continue
        o,r=game["outcome"],game["replay"]
        assert not o["fallbacks"] and not game["search"]
        assert o["terminal_reason"]==r["terminal"] and o["score"]==r["score"]
        assert len(game["rows"])==r["commands"]
        assert all(x["command"] in x["legal"] for x in game["rows"])
        decisions=[x for x in game["rows"] if x["seat"]==seat and "votes" in x["detail"]]
        assert len(decisions)==actor.free
        same=[a for a in ARMS if all(x["detail"]["votes"][a]==x["command"] for x in decisions)]
        assert arm in same
        for a in same:
            assert a not in routes
            if a not in failures:
                routes[a]=arm
        for earlier in games.values():
            assert validate_pair(earlier,game,seat) is not None
        games[arm]=game
    assert set(routes)|set(failures)==set(ARMS)
    return dict(job=job,routes=routes,games=games,failures=failures)


def evaluate():
    from s1_arena import load_arms,select
    spec,pin=verify("data-pin")
    _,study=verify("experiment")
    bundle=read(RUN/"frozen.json")
    frozen=sha(RUN/"frozen.json")
    assert bundle["pin"]==pin and bundle["study"]==study
    with scope(),lock("eval") as ok,ExitStack() as stack:
        assert ok
        signal("eval","载入冻结模型与对手")
        eng=s1_play.Engine(stack)
        arms,_=load_arms(eng.device)
        models={k:select(m,eng.device,k=="frozen") for k,m in arms.items()}
        ref=None
        for job in spec["dev"]:
            check()
            target=dst("dev",job["id"])
            if target.exists():
                old=read(target)
                assert old["job"]==job and old["study"]==study and old["frozen"]==frozen
                continue
            if ref is None and job["foe"]=="foul":
                ref=CoupledFoul()
                stack.callback(ref.external.close)
            t=time.monotonic()
            record=simulate(job,eng,models,bundle,ref)
            record.update(study=study,frozen=frozen,at=now(),wall=time.monotonic()-t)
            write(target,record)
            print(now(),job["id"],record["routes"],record["failures"],flush=True)
        signal("eval","整局对照完成")


if __name__=="__main__":
    try:
        if "--smoke" in sys.argv:
            smoke()
        else:
            evaluate()
    except lab.Pause:
        sys.exit(75)
