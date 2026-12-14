"""Regenerate the frozen choice. Expand its outer legal menu while leaving all old scores unchanged."""
from teacher_lab import *
from contextlib import ExitStack
from collections import Counter
import numpy as np
import traceback

def gate(profiles,cmd,cfg):
    import paired_response as pr
    vals=[np.array(v["relative"][cmd]["world_differences"]) for v in profiles.values()]
    mix=np.mean(vals,0)
    return min(map(pr.lower,vals))>=-pr.DOWNSIDE and pr.lower(mix)>cfg.min_confirmed_net and (mix>0).sum()>len(mix)/2

def shortlist(players,row,model,public):
    import paired_response as pr, strength_first_player as stock
    from candidate_value import Context
    from neural_tree_actor import InformationCache
    from neural_belief_tree import prepare_histories
    from unittest.mock import patch
    from search_speed import DecisionHistory
    cfg,actor,ref=players.cfg,players.actor,players.ref
    belief,node,mass=row["belief"],row["node"],row["physical_prior"]
    base=row["decision"]; detail=base["cross_style"];anchor=detail["anchor"]
    view=public["view_sha256"]
    old=detail.get("options",[anchor])
    assert old[0]==anchor and base["command"] in old and len(set(old))==len(old)
    context=Context(public,mass)
    extras=sorted(set(node.prior)-set(old),key=lambda c:(-node.prior[c],c))
    opened=ref.call("live_open",input=dict(player=public,anchor=belief["anchor"],particles=belief["particles"]),worlds=cfg.worlds)
    try:
        worlds=sorted(opened["worlds"],key=lambda w:stock.rank(view,w["sheet"]))
        assert len(worlds)==8
        left,right=worlds[:4],worlds[4:]
        surveys={};conf={}
        if "confirmation" in detail:conf[detail["proposal"]]=detail["confirmation"]
        def inspect(menu,bank,reps):
            return {key:pr.profile_stage(actor,ref,opened,bank,view,node,cfg,menu,reps,key) for key in pr.PROFILES}
        def score(cmd,alter=False):
            z=surveys[cmd]
            if alter:z={k:model.adjust(v,context,[anchor]) for k,v in z.items()}
            return pr.risk([p["relative"][cmd]["mean"] for p in z.values()])
        def choose(options,nom=False,verify=False):
            if len(options)==1:return anchor
            cmd=min(options[1:],key=lambda c:(-score(c,nom),-node.prior[c],c))
            if score(cmd,nom)<=0:return anchor
            if cmd not in conf:conf[cmd]=inspect([anchor,cmd],right,cfg.confirmation_replicates)
            z=conf[cmd]
            if verify:z={k:model.adjust(v,context,[anchor]) for k,v in z.items()}
            return cmd if gate(z,cmd,cfg) else anchor
        reuse=DecisionHistory(prepare_histories,Counter())
        with actor.simulation(None,Counter()),patch("neural_belief_tree.prepare_histories",reuse.prepare):
            for cmd in old[1:]:surveys[cmd]=detail["nomination"]
            assert choose(old)==base["command"]
            for i in range(0,len(extras),4):
                chunk=extras[i:i+4]
                z=inspect([anchor]+chunk,left,2)
                for cmd in chunk:surveys[cmd]=z
            choices=dict(A=base["command"],B=choose(old+extras),V_nom=choose(old,True,False),
                         V_check=choose(old,False,True),V_both=choose(old,True,True))
            ranks={cmd:float(score(cmd)) for cmd in surveys}
            added=sorted(extras,key=lambda c:(-ranks[c],-node.prior[c],c))[:2]
            assert choices["B"] in old+added
            return dict(inner=anchor,old=old,all_legal=old+extras,extended=old+added,choices=choices,
                    ranks=ranks,original_status=detail["reason"],sheets=[w["sheet"] for w in worlds],
                    nomination={cmd:{k:v["relative"][cmd] for k,v in z.items()} for cmd,z in surveys.items()},
                    confirmation={cmd:{k:v["relative"][cmd] for k,v in z.items()} for cmd,z in conf.items()},
                    raw_value={cmd:model.predict(context,anchor,cmd) for cmd in old[1:]})
    finally:ref.call("reset")

def sample_banks(players,public,belief,excluded):
    import expert_public_particles as sampler
    ref=players.ref
    keep=[]
    for budget in [72,160,384]:
        proposals,missing=sampler.proposals(public,budget,True)
        proposals=[dict(p,weight=1.) for p in proposals if p["draw"]>=24]
        if not proposals:continue
        by={p["draw"]:p for p in proposals}
        ctx=dict(player=public,anchor=belief["anchor"],particles=proposals)
        try:
            opened=ref.call("live_open",input=ctx,worlds=24)
            keep=[dict(by[w["draw"]],sheetSha256=w["sheet"]) for w in opened["worlds"] if w["sheet"] not in excluded]
        finally:ref.call("reset")
        if len(keep)>=16:break
    if len(keep)<16:raise ValueError("insufficient distinct worlds "+str(len(keep)))
    # Avoid routing the modulo-four native sampler to only one role.
    keep=sorted(keep[:16],key=lambda p:fingerprint(["bank-v1",public["view_sha256"],p["sheetSha256"]]))
    assert len(set(p["sheetSha256"] for p in keep)|set(excluded))==24
    return dict(player=public,anchor=belief["anchor"],particles=keep[:8]),dict(player=public,anchor=belief["anchor"],particles=keep[8:])

def setup(stack):
    import player, search_speed
    import expert_public_particles as sampler
    from native_observed_move_slots import install as native_slots
    from candidate_value import PairedValue
    arm=arena.Frozen(stack,"ruinsight",None)
    search_speed.install(stack)
    native_slots()
    sampler.initialize(arm.players.native.bank)
    value=PairedValue(read(OLD/"registration.json")["config"])
    print('device',arm.players.device_name,'parity',arm.players.parity,flush=True)
    return arm.players,value

def prepare(P,model,c,option):
    from player import challenger
    from private_inputs import own_packet
    from score import digest_rng
    seat=option["seat"]
    P.native.activate(seat)
    P.reset(seat,"released_kakuna",100000+int(c["id"][1:]))
    P.cfg.seed=digest_rng("teacher-1|"+c["id"])%(2**32)
    for x in option["history"]:
        p=own_packet(x["packet"],seat)
        row=P.observe_only(seat,p);P.commit(seat,row,x["played"],True)
    row,cmd,detail=challenger(P,seat,own_packet(option["current"],seat))
    if not row["belief"] or not row["node"].complete_menu or row["node"].state["fallback"]:
        raise ValueError("missing belief or menu "+str(row["decision"].get('status')))
    if "unsupported" in row["decision"]["status"] or row["decision"].get("ready_worlds",8)!=8:
        raise ValueError(row["decision"]["status"])
    public=dict(seat=seat,view_sha256=detail["view"],history=P.h.prefix[seat],current=row["packet"])
    assert len(public["history"])==row["node"].step
    choice=shortlist(P,row,model,public)
    assert choice["choices"]["A"]==cmd
    assert set(choice["all_legal"])==set(public["current"]["legal"])
    teach,test=sample_banks(P,public,row["belief"],set(choice["sheets"]))
    P.flush()
    return choice,teach,test

def build(P,model,c,lane,pilot=False):
    tic=time.monotonic()
    blob=path_for("sources",c["id"])
    if "sha" in c:assert sha(blob)==c["sha"]
    data=read(blob);failures=[]
    for index,x in enumerate(data["options"]):
        if x['source_index'] in c.get("skip_sources",[]):continue
        check()
        status(lane,"search",case=c["id"],attempt=index+1,turn=x["turn"],stage=x["stage"])
        try:
            choice,teacher,test=prepare(P,model,c,x)
        except (ValueError,KeyError,IndexError,RuntimeError,AssertionError,TypeError) as exc:
            if "out of memory" in str(exc).lower() or "winerror 1455" in str(exc).lower():raise
            print(c['id'],index,traceback.format_exc(),flush=True)
            failures.append(dict(index=index,turn=x["turn"],stage=x["stage"],error=repr(exc)[:400]))
            if pilot and index>=1:raise
            continue
        meta=dict(id=c["id"],cluster=c["cluster"],seat=c["seat"],stage=x["stage"],turn=x["turn"],
                  requested_stage=c["stage"],index=index,source=x["source_index"],view=teacher["player"]["view_sha256"],
                  failures=failures,device=P.device_name,seconds=time.monotonic()-tic,**choice)
        print("root",c["id"],round(meta["seconds"],2),meta["choices"],meta["old"],meta["extended"],flush=True)
        return meta,teacher,test
    return dict(id=c["id"],cluster=c["cluster"],failures=failures,unavailable=True,seconds=time.monotonic()-tic),None,None

if __name__=="__main__":
    with ExitStack() as stack:
        P,m=setup(stack)
        cases=read(ROOT/"source-plan.json")["sources"]
        for c in cases[:int(sys.argv[1])]:
            data=build(P,m,c,"pilot",True)
            write(path_for('pilot',c['id']),data)
