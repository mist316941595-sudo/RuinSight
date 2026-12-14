"""Reanalyse only pre-choice player histories. Common hidden sheets, opponent replies and RNG."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contextlib import ExitStack
import traceback,time
import numpy as np
from s1_io import *
from e3_play import Engine
from s0_features import Public
from s0_collect import conditional_prior


def public_bank(eng,root,path):
    from public_belief_search import BeliefPlayer
    from public_position import from_observed
    from private_inputs import own_view
    from budget_player import remember
    import expert_public_particles as sampler
    seat=root["seat"]
    player=own_view({k:root[k] for k in ("history","seat","current")})
    player.update(view_sha256=root["view_sha256"])
    fixed=dict(slot=seat,game=0,seat=seat,role="external")
    tracker=BeliefPlayer(18)
    for i,r in enumerate(player["history"]):
        board,req=tracker.advance(dict(fixed,**r["packet"],id=i))
        remember(board,req,r["played"])
    n=len(player["history"])
    board,req=tracker.advance(dict(fixed,**player["current"],id=n))
    anchor=from_observed(player,n,board)
    assert anchor["view"]==root["view_sha256"] and anchor["tail_steps"]==0
    accepted={}
    for draws in (40,120):
        proposals,_=sampler.proposals(player,draws,True,observed=(tracker,board))
        if not proposals:
            continue
        parts=[dict(k,weight=1.) for k in proposals]
        by={k["draw"]:k for k in parts}
        try:
            opened=eng.P.ref.call("live_open",input=dict(player=player,anchor=anchor,particles=parts),worlds=12)
            for w in opened["worlds"]:
                accepted.setdefault(w["sheet"],dict(by[w["draw"]],sheetSha256=w["sheet"]))
        finally:
            eng.P.ref.call("reset")
        if len(accepted)>=4:
            break
    if len(accepted)<4:
        raise ValueError("less than four compatible distinct public sheets")
    chosen=sorted(accepted.values(),key=lambda x:fingerprint(["s1",root["view_sha256"],x["sheetSha256"]]))[:4]
    write(path,dict(player=player,anchor=anchor,particles=chosen))
    return read(path)


class Seat:
    def __init__(self,eng,seat,mode):
        self.eng,self.seat,self.mode=eng,seat,mode
        self.history=eng.new_history(seat)
        self.public=Public(seat)

    def play(self,p,force=None):
        from private_inputs import own_packet
        packet=own_packet(p,self.seat)
        i=len(self.history.prefix[self.seat])
        frame=dict(packet,seat=self.seat,id=i,arenaBatch=i,game="s1-public")
        requires=force is None and self.mode=="full"
        cap=[]
        if requires:
            def hook(module,args,output):
                cap.append(output[0,0].detach().float().cpu().numpy().copy())
            handle=self.eng.actor.net.register_forward_hook(hook)
        try:
            row,=self.history.observe([frame])
        finally:
            if requires:
                handle.remove()
        if row["node"].state["fallback"]:
            raise ValueError("continuation observation incomplete")
        if requires:
            mask,mass,peaks,_=conditional_prior(row)
            assert np.allclose(cap[-1][:13],row["prior"],rtol=2e-5,atol=1e-7)
            x=self.public.encode(row["packet"],cap[-1][13:],mass,peaks,{k for k,v in mask.items() if v})
            idx=self.eng.predict(x,"full") if x["mask"].sum()>1 else int(x["mask"].argmax())
            cmd=packet["legal"][idx]
        else:
            cmd=force or row["actor"]
            if self.mode=="full":
                self.public.update(packet["lines"])
        if cmd not in packet["legal"] or cmd not in row["node"].commands.values():
            raise ValueError("unwritable history command")
        index=self.history.commit(row,cmd,False)
        assert row["node"].commands[index]==cmd
        return cmd,row["node"].original_observation_sha


def pair(eng,ref,rep,io,root,path,world):
    item=ref.ask("open",path=str(path),world=world)
    s=root["seat"]
    o=1-s
    assert item["seat"]==s and item["view"]==root["view_sha256"]
    assert item["sheet"]==read(path)["particles"][world]["sheetSha256"]
    seed=fingerprint(["s1-paired-1",item["sheet"],item["view"]])
    rival="full" if world%2==0 else "k"
    results=[]
    for action in root["choices"]:
        check()
        seats={s:Seat(eng,s,"full"),o:Seat(eng,o,rival)}
        for who,name in ((s,"focal_history"),(o,"rival_history")):
            for r in io.warm_orders(item[name]):
                seats[who].play(r["packet"],r["played"])
        packets=item["packets"]
        assert packets[s] and packets[o]
        ref.ask("start",seed=seed)
        trace=[]
        while True:
            check()
            orders={}
            for who in (o,s):
                p=packets[who]
                if not p:
                    continue
                cmd,view=seats[who].play(p,action if not trace and who==s else None)
                if not trace and who==s:
                    assert view==item["view"] and cmd==action
                orders[str(who)]=dict(command=cmd,legal=p["legal"],view=view)
            trace.append(orders)
            frame=ref.ask("step",orders={key:v["command"] for key,v in orders.items()})
            if "reason" in frame:
                break
            packets=frame["packets"]
        proof=rep.ask("replay",path=str(path),world=world,view=item["view"],sheet=item["sheet"],
               seed=seed,trace=trace,action=action,reason=frame["reason"],score=frame["score"])
        assert proof["score"]==frame["score"] and proof["commands"]==sum(map(len,trace))
        results.append(dict(action=action,trace=trace,proof=proof,score=frame["score"],reason=frame["reason"]))
    assert results[0]["trace"][0][str(o)]==results[1]["trace"][0][str(o)]
    return dict(seed=seed,sheet=item["sheet"],world=world,rival=rival,rows=results)


def reanalyse(eng,svc,idx,root,world_pin):
    bank=dst("banks",idx)
    if not bank.exists():
        public_bank(eng,root,bank)
    dig=sha(bank)
    data=read(bank)
    assert len(set(r["sheetSha256"] for r in data["particles"]))==4
    assert data["player"]["view_sha256"]==root["view_sha256"]
    outcomes=[]
    for w in range(4):
        f=dst("worlds",f"{idx}-{w}")
        if not f.exists():
            record=pair(eng,*svc,root,bank,w)
            write(f,dict(record,pin=world_pin,bank=dig))
        r=read(f)
        assert r["world"]==w and r["pin"]==world_pin and r["bank"]==dig
        assert [v["action"] for v in r["rows"]]==root["choices"]
        a,b=[x["score"] for x in r["rows"]]
        if a is None or b is None:
            raise ValueError("paired continuation censored")
        outcomes.append(b-a)
    return dict(delta=outcomes,bank=dig,shrink=sum(outcomes)/8.,
                evidence=[sha(dst("worlds",f"{idx}-{w}")) for w in range(4)])


def run(tag,once=False,reverse=False):
    from foul_worker import historical
    import expert_public_particles as sampler
    import time
    plan,pin=verify("league")
    if once:
        branch="test"
    else:
        _,branch=verify("study")
    with lock(tag) as free,ExitStack() as stack:
        if not free:
            return 42
        tick(tag,"载入冻结策略与公开信念采样器")
        eng=Engine(stack)
        sampler.initialize(eng.P.native.bank)
        io=historical()
        svc=tuple(stack.enter_context(io.Process(["node",str(TERMINAL/"particle.cjs")])) for _ in range(2))+(io,)
        failed=0
        enrolled=[j["id"] for j in plan["league"] if j["pair_from"] is not None]
        if reverse:
            enrolled.reverse()
        while True:
            wait=False
            for idx in enrolled:
                check()
                dstresult=dst("pairs",idx)
                if not dst("league",idx).is_file():
                    wait=True
                    continue
                if not dst("public",idx).is_file():
                    continue
                with lock("pair-"+idx) as ok:
                    if not ok:
                        continue
                    root=read(dst("public",idx))
                    assert set(root)=={"id","index","seat","turn","current","history","view_sha256","choices","indices"}
                    sign=fingerprint([pin,branch,sha(dst("public",idx))])
                    if dstresult.is_file() and not once:
                        assert read(dstresult)["pin"]==sign
                        continue
                    tick(tag,"公开信念配对续局",game=idx)
                    tic=time.monotonic()
                    if once:
                        path=dst("fixture",idx)
                        public_bank(eng,root,path)
                        example=pair(eng,*svc,root,path,0)
                        print("fixture",idx,[r["score"] for r in example["rows"]],flush=True)
                        return 0
                    try:
                        val=reanalyse(eng,svc,idx,root,sign)
                        failed=0
                    except (ValueError,KeyError,IndexError,RuntimeError) as exc:
                        traceback.print_exc()
                        if any(k in str(exc).lower() for k in ("cuda","memory","winerror","child closed","device")):
                            raise
                        val=dict(error=repr(exc)[:400])
                        failed+=1
                    write(dstresult,dict(val,id=idx,pin=sign,seconds=time.monotonic()-tic))
                    print(now(),idx,val.get("delta",val.get("error")),flush=True)
                    if failed>=3:
                        raise RuntimeError("inspect repeated public reconstruction failure")
            if not wait or once or reverse:
                break
            time.sleep(10)
        tick(tag,"配对通道已完成")
    return 0


if __name__=="__main__":
    try:
        with own_run():
            sys.exit(run(sys.argv[1],"--probe" in sys.argv,"--reverse" in sys.argv))
    except lab.Pause:
        sys.exit(75)
