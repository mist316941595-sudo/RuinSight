"""Sealed single-seat student inference, official whole matches, no student search."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time
from contextlib import ExitStack
from copy import copy
import traceback
import numpy as np
from e3_design import *
from decision import Session,ProtocolError
from s0_features import Public
from s0_collect import conditional_prior


def tick(lane,stage,**data):
    write(OUT/"state"/(lane+".json"),dict(at=now(),pid=os.getpid(),stage=stage,**data))


class Engine:
    def __init__(self,stack):
        import torch
        from player import Preview
        import search_speed
        from native_observed_move_slots import install
        from s0_network import Student,INPUT
        search_speed.install(stack)
        install()
        self.preview=Preview()
        self.champion=lab.arena.Frozen(stack,"ruinsight",self.preview)
        P=self.champion.players
        assert P.parity["same_argmax"]==P.parity["decisions"]==540
        # Duplicate mutable K/V pages, never share a history, observation or member tracker with A.
        self.actor=copy(P.actor)
        self.actor.head=None
        self.actor.candidate_seat=None
        self.actor.nodes=None
        self.actor.max_pages=P.cfg.live_pages+1
        self.actor.pages=[torch.zeros_like(table[:,:self.actor.max_pages+1]) for table in P.actor.pages]
        assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(self.actor.pages,P.actor.pages))
        other=copy(self.actor)
        other.pages=[torch.zeros_like(table) for table in self.actor.pages]
        self.seats=(self.actor,other)
        assert all(len({a.data_ptr(),b.data_ptr(),c.data_ptr()})==3
                   for a,b,c in zip(self.actor.pages,other.pages,P.actor.pages))
        self.P=P
        self.torch=torch
        self.fields=INPUT
        self.device=P.actor.device
        assert self.device.type=="cuda"
        torch.backends.mha.set_fastpath_enabled(False)
        self.models={}
        self.versions={}
        trained=validate_selection()
        comp=read(TRAIN/"comparison.json")
        for arm in ARMS:
            checkpoint=torch.load(model_path(arm),map_location="cpu",weights_only=True)
            assert checkpoint["pin"]==trained["pin"] and checkpoint["arm"]==arm
            assert checkpoint["metrics"]==comp[arm]["best"]
            model=Student(arm)
            model.load_state_dict(checkpoint["state"],strict=True)
            self.models[arm]=model.to(self.device).eval()
            self.versions[arm]=checkpoint["epoch"]

    def new_history(self,seat):
        return self.P.hist_type(self.seats[seat],self.P.cfg.live_pages)

    def predict(self,x,mode):
        t=self.torch
        with t.inference_mode():
            arm=mode.split("_")[0]
            inputs={k:t.as_tensor(x[k],device=self.device).unsqueeze(0) for k in self.fields}
            pred,_=self.models[arm](inputs,not mode.endswith("_hidden"))
            q=pred[0].detach().float().cpu().numpy()
        k=int(q.argmax())
        assert np.isfinite(q).all() and x["mask"][k]
        return k


class Fast:
    def __init__(self,engine,mode,callback=None):
        self.engine,self.mode,self.callback=engine,mode,callback
        self.history=None

    def begin(self,spec,seat,packet):
        self.seat=seat
        self.history=self.engine.new_history(seat)
        self.session=Session(spec["id"],seat,self.history)
        self.view=Public(seat)
        return self.engine.preview.order(packet["req"],packet["lines"],seat)

    def turn(self,p):
        check()
        raw=[]
        def observe_network(module,args,output):
            raw.append(output[0,0].detach().float().cpu().numpy().copy())
        tracked=self.mode!="k" or self.callback is not None
        if tracked:
            hook=self.engine.actor.net.register_forward_hook(observe_network)
        try:
            base,info=self.session.fast(p)
        finally:
            if tracked:
                hook.remove()
        row,cmd=self.session.pending
        assert base==cmd==row["actor"]
        legal=row["packet"]["legal"]
        detail=dict(mode=self.mode,base=base,view=info["view"],free=len(legal)>1)
        if tracked:
            assert raw[-1].shape==(913,) and np.allclose(row["prior"],raw[-1][:13],rtol=2e-5,atol=1e-7)
            writable,mass,peaks,excluded=conditional_prior(row)
            x=self.view.encode(row["packet"],raw[-1][13:],mass,peaks,{c for c,v in writable.items() if v})
            if self.callback:
                self.callback(p,x,base)
            if self.mode!="k":
                # Never substitute the K recommendation for an illegal model pick.
                if int(x["mask"].sum())==1:
                    idx=int(x["mask"].argmax())
                else:
                    idx=self.engine.predict(x,self.mode)
                assert idx<len(legal) and x["mask"][idx] and writable[legal[idx]]
                cmd=legal[idx]
                assert self.session.stage(p["id"],self.session.request,cmd,True)==cmd
            detail.update(kind=int(x["kind"]),unmapped=int(x["missing"]),incomplete=int(x["unresolved"]),
                          base_mass=mass[base],selected_mass=mass[cmd],free=int(x["mask"].sum())>1)
        detail.update(changed=cmd!=base)
        return cmd,detail

    def end(self,finished):
        if finished:
            self.session.accept()
            assert self.session.observed==self.session.committed


class Progress:
    def __init__(self,agent,lane,job):
        self.agent,self.lane,self.job=agent,lane,job

    def begin(self,spec,seat,packet):
        check()
        return self.agent.begin(spec,seat,packet)

    def turn(self,p):
        check()
        if self.lane:
            tick(self.lane,"整局对照",job=self.job["id"],batch=p["arenaBatch"])
        return self.agent.turn(p)

    def end(self,finished):
        return self.agent.end(finished)


def game(engine,job,spec,lane=None,callbacks=None):
    seat=spec["seat"]
    assert seat==job["seat"] and job["foe"] in ("K","A")
    callbacks=callbacks or {}
    players=[None,None]
    players[seat]=Fast(engine,job["arm"],callbacks.get(seat))
    players[1-seat]=engine.champion if job["foe"]=="A" else Fast(engine,"k",callbacks.get(1-seat))
    players=[Progress(p,lane,job) for p in players]
    result=lab.arena.match(players,spec,progress_every=0)
    o=result["outcome"]
    proof=result["replay"]
    assert proof["score"]==o["score"] and proof["terminal"]==o["terminal_reason"]
    assert proof["commands"]==len(result["rows"]) and o["fallbacks"]==0
    mine=[r for r in result["rows"] if r["seat"]==seat]
    assert len(mine)==o["policy_actions"][seat] and all(r["detail"]["mode"]==job["arm"] for r in mine)
    assert all(r["command"] in r["legal"] for r in result["rows"])
    if job["foe"]=="A":
        assert result["search"]["checked"]>0
    else:
        assert not result["search"]
    changed=[r for r in mine if r["detail"]["changed"]]
    summary=dict(commands=len(mine),free=sum(r["detail"]["free"] for r in mine),changed=len(changed),
                 unmapped=sum(r["detail"].get("unmapped",0) for r in mine),
                 low_prior=sum(r["detail"].get("selected_mass",1)<.01 for r in changed),
                 first_change=changed[0]["batch"] if changed else None,
                 switch_changes=sum(r["command"].startswith("switch ") and not r["detail"]["base"].startswith("switch ") for r in changed))
    return dict(result,summary=summary)


def preflight():
    """Check the live K runner and all policy inputs on the first dev game, outside the new schedule."""
    validate_selection()
    spec=next(sp for sp in read(old.MANIFEST)["pairs"] if sp["stage"]=="dev")
    orig=read(old.receipt(spec))
    assert orig["features"]==sha(old.features(spec))
    with ExitStack() as stack:
        engine=Engine(stack)
        f=stack.enter_context(np.load(old.features(spec),allow_pickle=False))
        keys={(int(s),int(k)):i for i,(s,k) in enumerate(zip(f["seat"],f["step"]))}
        done=set()
        def compare(p,x,base):
            idx=keys[p["seat"],p["arenaBatch"]]
            assert idx not in done
            done.add(idx)
            assert base==p["legal"][int(f["label"][idx])]
            for field in (*engine.fields,"soft"):
                np.testing.assert_allclose(f[field][idx],x[field],rtol=2e-5,atol=1e-6,err_msg=field)
        job=dict(arm="k",foe="K",seat=spec["seat"],id="preflight")
        trial=game(engine,job,spec,callbacks={0:compare,1:compare})
        assert len(done)==len(f["label"])
        assert trial["orders"]==orig["orders"]
        assert [r["command"] for r in trial["rows"]]==[r["command"] for r in orig["rows"]]
        assert trial["outcome"]==orig["outcome"]
        rows={}
        for mode in K_MODES:
            v=game(engine,dict(job,arm=mode),spec)
            rows[mode]=dict(v["summary"],replayed=v["replay"]["commands"])
            print(mode,rows[mode],flush=True)
        proof=dict(when=now(),versions=engine.versions,dev_id=spec["id"],device=str(engine.device),
                   matching=len(done),cases=rows,source=sha(SRC/"e3_play.py"))
        write(OUT/"preflight.json",proof)
        print("preflight OK",len(done),flush=True)


def play(lane):
    plan,pin=verify()
    assert lane in ("fast","a0","a1")
    foe="K" if lane=="fast" else "A"
    items=[(j,s) for j,s in jobs(plan) if j["foe"]==foe]
    # Hold the champion on one side for consecutive games to amortize native initialization.
    if foe=="A":
        items.sort(key=lambda e:(e[0]["seat"],e[0]["group"]))
        if lane=="a1":
            items.reverse()
    with lock(lane) as free, ExitStack() as stack:
        if not free:
            return 42
        engine=None
        failures=0
        for j,spec in items:
            check()
            dst=receipt(j)
            with lock("run-"+j["id"]) as can:
                if not can:
                    continue
                if dst.exists():
                    r=read(dst)
                    assert r["pin"]==pin and r["job"]==j and r["spec"]==spec
                    continue
                tick(lane,"载入冻结对手及学生" if engine is None else "首发",job=j["id"])
                if engine is None:
                    engine=Engine(stack)
                start=now()
                try:
                    result=game(engine,j,spec,lane)
                    failures=0
                except lab.Pause:
                    raise
                except Exception as exc:
                    from score import UnscorableInput
                    err=traceback.format_exc()
                    print(err,flush=True)
                    write(OUT/"incidents"/(j["id"]+"-"+str(time.time_ns())+".json"),
                          dict(job=j,stamp=now(),trace=err))
                    # A known lack of legal public information is a missing score. Fail closed for software faults.
                    recognized=isinstance(exc,(UnscorableInput,ProtocolError)) or (
                        isinstance(exc,(ValueError,RuntimeError)) and any(t in str(exc).lower()
                         for t in ("omits legal commands","insufficient_legal_worlds","unrepresentable","public-state tracking failed",
                                   "incomplete neural observation","invalid choice","can't choose","cannot choose")))
                    if not recognized:
                        raise
                    result=dict(technical=True,error=repr(exc)[:460])
                    failures+=1
                    if foe=="A":
                        engine.P.native.close()
                        engine.P.ref.call("reset")
                write(dst,dict(result,pin=pin,job=j,spec=spec,began=start,ended=now(),lane=lane))
                print(now(),j["id"],result.get("outcome",{}).get("terminal_reason",result.get("error")),
                      result.get("seconds"),flush=True)
                if failures>=3:
                    raise RuntimeError("consecutive unscorable games require review")
        tick(lane,"通道完成")
    return 0


if __name__=="__main__":
    try:
        with within():
            if sys.argv[1]=="preflight":
                preflight()
            else:
                sys.exit(play(sys.argv[1]))
    except lab.Pause:
        sys.exit(75)
