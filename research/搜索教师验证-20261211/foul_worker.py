"""Independent scoring against the historical program. One shared network with isolated KV per lane."""
from teacher_lab import *
from contextlib import ExitStack
from collections import Counter
from copy import copy
import threading, concurrent.futures, traceback, importlib.util

def historical():
    spec=importlib.util.spec_from_file_location("formal_score_io",TERMINAL/"score_io.py")
    io=importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
    os.environ["LEGACY_FOUL_SEAT"]=str(TERMINAL/"historic_seat.py")
    io.HERE=ROOT
    return io

def models(n):
    from neural_tree_actor import FrozenActor
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    common=FrozenActor(Path(os.environ["CF4_ASSETS"]),Path(os.environ["CF4_RUNTIME"]),Path(os.environ["CF4_LEAF"]),"cuda",n*704)
    audit=common.release_parity(Path(os.environ["CF4_ASSETS"]))
    assert audit["decisions"]==audit["same_argmax"]==540
    print("Foul scoring actor",torch.cuda.get_device_name(0),audit,flush=True)
    engines=[]
    for j in range(n):
        a=copy(common)
        a.pages=[table[:,704*j:704*(j+1)] for table in common.pages]
        for t in a.pages:t[:,0].zero_()
        a.max_pages=703
        engines.append(a)
    return engines

def rollout(actor,ref,rep,foe,p,meta,choices,w,lane):
    from live_neural_search import LiveHistory
    from private_inputs import own_view
    opened=ref.ask("open",path=str(p),world=w)
    bank=read(p)
    t=time.monotonic()
    assert opened["view"]==meta["view"] and opened["sheet"]==bank["particles"][w]["sheetSha256"]
    assert opened["sheet"] not in meta["sheets"]
    seat=opened["seat"];rival=1-seat
    assert opened["packets"][rival] and opened["packets"][seat]
    cmds=sorted(set(choices.values()),key=lambda a:fingerprint([meta["id"],w,a,"order"]))
    key=fingerprint(["foul-1",own_view(dict(seat=rival,current=opened["packets"][rival],history=opened["rival_history"]))])
    seed=fingerprint(["teacher.v1","score","greedy",opened["view"],opened["sheet"]])
    audit=foe.begin(opened,key)
    first,proof=foe.move(opened["packets"][rival],foe.prefix_len)
    foe.ask("checkpoint")
    rows=[]
    for i,act in enumerate(cmds):
        check()
        foe.ask("restore")
        h=LiveHistory(actor,701)
        def observe(pk):
            k=len(h.prefix[seat])
            row,=h.observe([dict(pk,game=1,arenaBatch=k,id=k,seat=seat)])
            if row["node"].state["fallback"]:raise ValueError("Kakuna incomplete observation")
            return row
        for event in opened["focal_history"]:
            row=observe(event["packet"]);h.commit(row,event["played"],True)
        ref.ask("start",seed=seed)
        packets=opened["packets"];trace=[];visits=0;step=foe.prefix_len
        while True:
            check()
            if len(trace)%3==0:
                status(lane,"foul",case=meta["id"],world=w+1,branch=i+1,total=len(cmds),batch=len(trace),elapsed=round(time.monotonic()-t,1))
            rec={}
            if packets[rival]:
                if trace:cmd,info=foe.move(packets[rival],step)
                else:cmd,info=first,proof
                visits+=info["visits"];step+=1
                rec[str(rival)]=dict(command=cmd,legal=packets[rival]["legal"],**info)
            if packets[seat]:
                row=observe(packets[seat])
                if not trace:assert row["node"].original_observation_sha==opened["view"]
                cmd=row["actor"] if trace else act
                h.commit(row,cmd,not trace)
                rec[str(seat)]=dict(command=cmd,legal=packets[seat]["legal"])
            trace.append(rec)
            frame=ref.ask("step",orders={k:a["command"] for k,a in rec.items()})
            if "reason" in frame:break
            packets=frame["packets"]
        result=rep.ask("replay",path=str(p),world=w,view=opened["view"],sheet=opened["sheet"],seed=seed,
                       trace=trace,action=act,reason=frame["reason"],score=frame["score"])
        assert result["commands"]==sum(map(len,trace)) and result["score"]==frame["score"]
        assert trace[0][str(rival)]["command"]==first and visits>0
        rows.append(dict(action=act,trace=trace,score=frame["score"],proof=result,reason=frame["reason"],visits=visits))
    return dict(id=meta["id"],world=w,sheet=opened["sheet"],seed=seed,program=foe.ready,warm=audit,
                first=first,records=rows,seconds=time.monotonic()-t)

def services(stack):
    io=historical()
    ref,rep=[stack.enter_context(io.Process(["node",str(TERMINAL/"particle.cjs")])) for i in range(2)]
    foe=stack.enter_context(io.Historical())
    assert foe.ready["engine"]==arena.FOUL_ENGINE and foe.ready["search_ms"]==500 and foe.ready["processes"]==4
    return ref,rep,foe

def lane_worker(lane,actor,pin,reg):
    from score_io import Process
    name=f"foul-{lane}"
    current=None
    with ExitStack() as stack:
        svc=None
        while not STOP.exists():
            ncpu=read(ROOT/"lanes.json")["cpu"] if (ROOT/"lanes.json").exists() else 1
            if lane>=ncpu:
                if svc:stack.close();svc=None
                status(name,"standby");time.sleep(3);continue
            if current is None:
                status(name,"queue")
            work=False
            for c in reg["cases"]:
                cid=c["id"]
                if not path_for('decided',cid).exists():continue
                if all(path_for("foul",cid+f"-{w}").exists() for w in range(reg["foul_worlds"])) or (ROOT/"shared"/(cid+".json")).exists():continue
                d=read(path_for('decided',cid))
                assert d["pin"]==pin
                if d.get('unavailable') or len(set(d["choices"].values()))<=1:continue
                for w in range(reg["foul_worlds"]):
                    check()
                    key=cid+f"-{w}"
                    out=path_for('foul',key)
                    if out.exists():continue
                    with lock("foul-"+key) as held:
                        if not held or out.exists():continue
                        current=key;work=True
                        p=path_for('score-banks',cid)
                        assert sha(p)==d['score_hash']
                        meta=read(path_for("roots",cid))
                        assert sha(path_for("roots",cid))==d['root_hash']
                        for attempt in range(2):
                            status(name,"foul_open",case=cid,world=w+1)
                            try:
                                if not svc:svc=services(stack)
                                result=rollout(actor,*svc,p,meta,d['choices'],w,name)
                                write(out,dict(result,pin=pin,decision_hash=sha(path_for("decided",cid))))
                                print(key,'official',len(result['records']),result['seconds'],flush=True)
                                break
                            except Paused:raise
                            except Exception as ex:
                                msg=traceback.format_exc()
                                print(name,key,msg,flush=True)
                                write(ROOT/"incidents"/f"foul-{key}-{time.time_ns()}.json",dict(error=msg))
                                stack.close();svc=None
                                if any(t in msg.lower() for t in ["out of memory","winerror 1455","paging file"]):raise
                                if attempt==1:
                                    write(out,dict(id=cid,world=w,technical=True,pin=pin,records=[],error=msg[-550:],decision_hash=sha(path_for("decided",cid))))
                        current=None
                    if work:break
                if work:break
            if not work:time.sleep(2)

def main():
    from observation_copy import install
    pin=verify_pins();reg=read(REG)
    with ExitStack() as stack:
        actors=models(reg['max_foul'])
        install(stack)
        def run(j):
            try:lane_worker(j,actors[j],pin,reg)
            except Paused:pass
            except BaseException:
                traceback.print_exc()
                sys.stdout.flush();sys.stderr.flush();os._exit(71)
        with concurrent.futures.ThreadPoolExecutor(len(actors)) as pool:list(pool.map(run,range(len(actors))))

def smoke():
    meta,_,b=read(path_for("pilot","r072"))
    p=path_for("engineering","foul-bank");write(p,b)
    with ExitStack() as stack:
        svc=services(stack)
        a=models(1)[0]
        result=rollout(a,*svc,p,meta,meta['choices'],0,"test-foul")
        print("passed: real worlds",len(result['records']),result['seconds'],sum(r["proof"]["commands"] for r in result["records"]),flush=True)
        write(path_for("engineering","foul-probe"),result)

if __name__=="__main__":
    if len(sys.argv)>1:smoke()
    else:main()
