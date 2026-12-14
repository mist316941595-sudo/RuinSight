"""Generate K vs K on a sealed split. Each decision sees exactly one player's stream."""
from contextlib import ExitStack
from unittest.mock import patch
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time
import traceback
import numpy as np
from s0_io import *
from decision import command_map, ProtocolError
from s0_features import Public
from sources_v2 import Seat, setup_model


def conditional_prior(row):
    """Condition the released 13-slot distribution on the original executable menu."""
    writable,mass=command_map(row)
    raw=np.asarray(row["prior"],dtype=np.float64)
    slots=row["orders"]
    if (raw.shape!=(13,) or not np.isfinite(raw).all() or raw.min()<0
            or abs(float(raw.sum())-1.)>1e-4):
        raise ProtocolError("Invalid released 13-slot prior")
    if not slots or not set(slots).issubset(range(13)):
        raise ProtocolError("Invalid original slot map")
    peaks={}
    for j,cmd in slots.items():
        if not writable.get(cmd) or j not in writable[cmd]:
            raise ProtocolError("Released slot cannot be committed on the official menu")
        peaks[cmd]=max(peaks.get(cmd,0.),float(raw[j]))
    retained=sum(mass.values())
    excluded=sum(float(raw[i]) for i in range(13) if i not in slots)
    if retained<=0 or abs(retained+excluded-float(raw.sum()))>1e-8:
        raise ProtocolError("Original slot mass is not conserved")
    # Use the same denominator for command mass and the most probable alias.
    # The original K command was already chosen, prior to any feature conversion.
    return (writable,{cmd:p/retained for cmd,p in mass.items()},
            {cmd:p/retained for cmd,p in peaks.items()},excluded)


class CollectSeat(Seat):
    def __init__(self,h,preview,stream):
        super().__init__(h,preview)
        self.stream=stream
        self.rows=[]

    def begin(self,spec,seat,packet):
        self.view=Public(seat)
        return super().begin(spec,seat,packet)

    def turn(self,packet):
        check()
        self.stream.clear()
        cmd,info=super().turn(packet)
        row,played=self.session.pending
        assert cmd==played==row["actor"]
        # LiveHistory recomputes the original actor on an alias correction. Take its last output.
        raw=self.stream[-1]
        assert raw.shape==(913,) and np.allclose(row["prior"],raw[:13],rtol=2e-5,atol=1e-7)
        mask,mass,peaks,excluded=conditional_prior(row)
        x=self.view.encode(row["packet"],raw[13:],mass,peaks,{c for c,z in mask.items() if z})
        x["excluded_mass"]=np.float32(excluded)
        k=row["packet"]["legal"].index(cmd)
        assert x["mask"][k] and peaks[cmd]==max(peaks.values())
        x.update(label=np.int64(k),seat=np.int64(self.view.seat),
                 step=np.int64(packet["arenaBatch"]))
        self.rows.append(x)
        return cmd,info


def game(spec,P,preview,stream):
    P.reset(spec["seat"],"released_kakuna",int(fingerprint(spec["id"])[:7],16))
    actors=[CollectSeat(P.h,preview,stream) for s in range(2)]
    with patch.object(P,"native",None),patch.object(P,"ref",None),patch.object(
            P,"policies",side_effect=AssertionError("search invoked on S0 bootstrap")):
        g=lab.arena.match(actors,spec,progress_every=0)
    assert g["outcome"]["fallbacks"]==0 and g["outcome"]["score"]==g["replay"]["score"]
    score=g["outcome"]["score"]
    rows=[r for a in actors for r in a.rows]
    assert len(rows)==len(g["rows"])==sum(a.session.committed for a in actors)
    assert len(rows)>0 and all(a.session.observed==a.session.committed for a in actors)
    trace={(r["batch"],r["seat"]):r for r in g["rows"]}
    for row in rows:
        who=int(row["seat"])
        official=trace[int(row["step"]),who]
        assert official["command"]==official["legal"][int(row["label"])]
        # 0,1,2 are loss,draw,win. Never convert an engine cap into a draw.
        row["wdl"]=np.int64(-1 if score is None else round(2*(score if who==spec["seat"] else 1-score)))
    out={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(z).all() for z in out.values())
    assert np.all(out["mask"][np.arange(len(rows)),out["label"]])
    f=features(spec)
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(".tmp")
    with tmp.open("wb") as fd:
        np.savez(fd,**out)
    tmp.replace(f)
    return dict(g,decisions=len(rows),features=sha(f),unwritable=int(out["missing"].sum()),
                incomplete_public=int((out["unresolved"]!=0).sum()),native_search=0)


def scan(slate,pin):
    good=[]
    bad=[]
    totals={s:dict(games=0,decisions=0,terminals=0,unwritable=0,incomplete_public=0) for s in ("train","dev")}
    for spec in slate:
        f=receipt(spec)
        if not f.exists():
            continue
        item=read(f)
        assert item["pin"]==pin and item["spec"]==spec
        if item.get("error"):
            bad.append(spec["id"])
            continue
        assert sha(features(spec))==item["features"] and item["native_search"]==0
        good.append(dict(id=spec["id"],stage=spec["stage"],receipt=sha(f),features=item["features"]))
        t=totals[spec["stage"]]
        t["games"]+=1
        t["terminals"]+=int(item["outcome"]["score"] is not None)
        for k in ("decisions","unwritable","incomplete_public"):
            t[k]+=item[k]
    return dict(pin=pin,totals=totals,good=good,bad=bad)


def collect():
    import torch
    from player import Preview
    pin=verify_gate()
    slate=read(MANIFEST)["pairs"]
    assert len(slate)==240
    start=scan(slate,pin)
    done=len(start["good"])+len(start["bad"])
    state("载入冻结 Kakuna",done=done,total=len(slate))
    if done<len(slate):
        assert torch.cuda.is_available()
        with ExitStack() as stack:
            P=setup_model(stack)
            assert P.parity["same_argmax"]==P.parity["decisions"]==540
            assert all(torch.count_nonzero(u).item()==0 for u in P.actor.head.residual.parameters())
            P.actor.head=None
            preview=Preview()
            stream=[]
            def capture(module,args,output):
                stream.append(output[0,0].detach().float().cpu().numpy().copy())
            hook=P.actor.net.register_forward_hook(capture)
            stack.callback(hook.remove)
            errors=0
            tic=time.monotonic()
            n=0
            records=sum(t["decisions"] for t in start["totals"].values())
            for i,spec in enumerate(slate):
                check()
                if receipt(spec).exists():
                    continue
                state("采集并独立复播",current=spec["id"],done=done,total=len(slate),decisions=records,
                      errors=len(start["bad"])+errors,seconds_per_game=(time.monotonic()-tic)/n if n else None)
                try:
                    value=game(spec,P,preview,stream)
                except (ProtocolError,ValueError,KeyError,IndexError) as err:
                    # Save failed match evidence. Never resample more convenient teams.
                    if any(k in str(err).lower() for k in ("cuda","memory","device")):
                        raise
                    traceback.print_exc()
                    value=dict(error=str(err)[:350])
                    errors+=1
                write(receipt(spec),dict(value,pin=pin,spec=spec))
                done+=1
                n+=1
                records+=value.get("decisions",0)
                print(now(),spec["id"],value.get("decisions"),value.get("error","ok"),flush=True)
                if errors+len(start["bad"])>2 or (n<=2 and errors==n):
                    raise RuntimeError("intake errors need inspection")
    stats=scan(slate,pin)
    assert len(stats["good"])+len(stats["bad"])==len(slate)
    assert len(stats["bad"])<=2
    assert stats["totals"]["train"]["games"]>=190 and stats["totals"]["dev"]["games"]>=46
    assert all(t["terminals"]>0 and t["decisions"]>=t["games"] for t in stats["totals"].values())
    write(ROOT/"dataset.json",stats)
    state("采集复播完成",done=240,total=240,totals=stats["totals"])


if __name__=="__main__":
    try:
        with here(),guard("collect") as acquired:
            assert acquired
            collect()
    except (Paused,lab.Pause):
        sys.exit(75)
