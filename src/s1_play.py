"""Frozen S0 league. Never fabricate an action probability from an argmax or a search."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contextlib import ExitStack
from copy import deepcopy
import traceback,time
import numpy as np
from s1_io import *
from e3_play import Engine,Fast
from decision import ProtocolError


def evaluate(engine,x):
    t=engine.torch
    model=engine.models["full"]
    with t.inference_mode():
        q={k:t.as_tensor(x[k],device=engine.device).unsqueeze(0) for k in engine.fields}
        feats=[]
        def hook(module,inputs):
            feats.append(inputs[0])
        handle=model.command.register_forward_pre_hook(hook)
        try:
            logits,wdl=model(q,True)
        finally:
            handle.remove()
        z=feats[0][0].float().cpu().numpy().copy()
        log=logits[0].float().cpu().numpy().copy()
        v=wdl[0].float().softmax(0).cpu().numpy()
    assert z.shape==(13,128) and np.isfinite(z).all() and np.isfinite(log).all()
    assert np.all(log[~x["mask"]]==-1e4)
    return z,log,float(v[2]+v[1]*.5)


def categorical(log,mask):
    assert mask.any()
    a=log.astype(np.float64)
    a=np.where(mask,np.exp(a-a[mask].max()),0.)
    assert np.isfinite(a).all() and a.sum()>0
    return a/a.sum()


class Policy:
    """Observe and commit through the already verified S0 session. Change only its selection step."""
    def __init__(self,engine,spec,adapt=None):
        self.core=engine
        self.agent=Fast(self,"full")
        self.spec=spec
        self.adapt=adapt
        self.training=adapt is None
        self.rng=np.random.default_rng(spec["policy_seed"]) if self.training else None
        self.records=[]
        self.root=None
        self.changes=0
        self.spread=0
        self.free=0

    def __getattr__(self,name):
        return getattr(self.core,name)

    def begin(self,spec,seat,packet):
        return self.agent.begin(spec,seat,packet)

    def turn(self,p):
        check()
        self.choice=None
        cmd,detail=self.agent.turn(p)
        if self.choice:
            assert self.choice["selected"]==cmd
            detail.update(self.choice)
        return cmd,detail

    def end(self,finished):
        self.agent.end(finished)

    def predict(self,x,mode):
        z,log,v=evaluate(self.core,x)
        mask=x["mask"]
        base=int(log.argmax())
        assert mask[base]
        row,_=self.agent.session.pending
        menu=row["packet"]["legal"]
        if int(x["kind"])!=0:
            return base
        self.free+=1
        if self.training:
            p=categorical(log,mask)
            idx=int(self.rng.choice(len(p),p=p))
            assert mask[idx] and p[idx]>0
            j=len(self.records)
            self.records.append(dict(z=z,old=log,prob=p,action=idx,mask=mask.copy(),v=v,turn=self.agent.view.turn))
            threshold=self.spec["pair_from"]
            if threshold is not None and self.root is None and self.agent.view.turn>=threshold:
                best=np.argsort(-p,kind="stable")[:2]
                if p[best[1]]>=.02:
                    seat=self.agent.seat
                    # Only this seat's packets up to just BEFORE the choice. No opponent pack, future or score.
                    self.root=dict(id=self.spec["id"],index=j,seat=seat,turn=self.agent.view.turn,
                       current=deepcopy(row["packet"]),history=deepcopy(self.agent.history.prefix[seat]),
                       view_sha256=row["node"].original_observation_sha,
                       choices=[menu[int(k)] for k in best],indices=[int(k) for k in best])
            self.choice=dict(selected=menu[idx],sampling_prob=float(p[idx]),s0=menu[base],sample=j)
        else:
            new=self.adapt(z,log,mask)
            idx=int(new.argmax())
            assert mask[idx] and np.isfinite(new).all()
            self.choice=dict(selected=menu[idx],s0=menu[base])
        self.changes+=int(idx!=base)
        self.spread+=int(float(x["soft"][idx])<.01)
        return idx


def opponent(eng,name,resources,stack):
    if name=="foul":
        if "foul" not in resources:
            rival=arena.Foul()
            stack.callback(rival.external.close)
            resources["foul"]=rival
        return resources["foul"]
    return Fast(eng,{"k":"k","s0":"full","local":"local"}[name])


def match(eng,job,resources,stack,adapt=None):
    seat=job["spec"]["seat"]
    player=Policy(eng,job,adapt)
    players=[None,None]
    players[seat]=player
    players[1-seat]=opponent(eng,job["rival"],resources,stack)
    g=arena.match(players,job["spec"],progress_every=0,overlap_rival=job["rival"]=="foul")
    o,proof=g["outcome"],g["replay"]
    assert not o["fallbacks"] and not g["search"]
    assert o["score"]==proof["score"] and proof["terminal"]==o["terminal_reason"]
    assert len(g["rows"])==proof["commands"]
    assert all(r["command"] in r["legal"] for r in g["rows"])
    g.update(free=player.free,changes=player.changes,low_prior=player.spread)
    return player,g


def collect_one(eng,job,resources,stack):
    player,g=match(eng,job,resources,stack)
    rows=player.records
    events=[r for r in g["rows"] if r["seat"]==job["spec"]["seat"] and "sample" in r["detail"]]
    assert len(rows)==len(events)==g["free"]
    for i,(x,r) in enumerate(zip(rows,events)):
        assert i==r["detail"]["sample"] and int(x["mask"].sum())>1
        assert r["command"]==r["legal"][x["action"]]
        assert r["detail"]["sampling_prob"]==float(x["prob"][x["action"]])
    if rows:
        f=shard(job["id"])
        f.parent.mkdir(exist_ok=True,parents=True)
        tmp=f.with_suffix(".part")
        with tmp.open("wb") as fd:
            np.savez(fd,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        tmp.replace(f)
        g["shard"]=sha(f)
    if player.root:
        path=dst("public",job["id"])
        write(path,player.root)
        g["public"]=sha(path)
    return g


def verify_row(job,pin):
    r=read(dst("league",job["id"]))
    assert r["pin"]==pin and r["job"]==job
    if r.get("shard"):
        assert sha(shard(job["id"]))==r["shard"]
    if r.get("public"):
        assert sha(dst("public",job["id"]))==r["public"]
    return r


def known_error(exc):
    return isinstance(exc,ProtocolError) or (isinstance(exc,ValueError) and any(
        key in str(exc).lower() for key in ("unrepresentable","incomplete observation","invalid choice","can't choose","cannot choose")))


def collect(tag,reverse=False):
    design,pin=verify("league")
    order=design["league"][::-1] if reverse else design["league"]
    with lock(tag) as ok,ExitStack() as stack:
        if not ok:
            return 42
        tick(tag,"载入 S₀")
        eng=Engine(stack)
        cases={}
        failures=0
        for job in order:
            check()
            idx=job["id"]
            f=dst("league",idx)
            with lock("game-"+idx) as free:
                if not free:
                    continue
                if f.exists():
                    verify_row(job,pin)
                    continue
                tick(tag,"采集与复播",game=idx,foe=job["rival"])
                tic=time.monotonic()
                try:
                    g=collect_one(eng,job,cases,stack)
                    failures=0
                except Exception as exc:
                    if isinstance(exc,lab.Pause):
                        raise
                    traceback.print_exc()
                    if not known_error(exc):
                        raise
                    g=dict(technical=True,error=str(exc)[:480])
                    failures+=1
                write(f,dict(g,job=job,pin=pin,stamp=now(),wall=time.monotonic()-tic))
                print(now(),idx,job["rival"],g.get("free"),g.get("changes"),bool(g.get("public")),g.get("error","ok"),flush=True)
                if failures>=3:
                    raise RuntimeError("consecutive technical failures")
        tick(tag,"采集通道结束")
    return 0


if __name__=="__main__":
    try:
        with own_run():
            sys.exit(collect(sys.argv[1],sys.argv[1]=="league1"))
    except lab.Pause:
        sys.exit(75)
