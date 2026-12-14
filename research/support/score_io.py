"""Player-view transport and immutable evidence for the four-arm terminal comparison."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARMS = ("A0","A1","G0","G1")
OPPONENTS = ("released_kakuna","native_fusion","historical_foul")


def wire(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",",":"), sort_keys=True).encode()


def sha(file):
    with open(file,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(wire(obj)).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def put(path, value):
    raw = wire(value)+b"\n"
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=3,mtime=0)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.read_bytes()==raw, path
    else:
        temp=path.with_suffix(f".{os.getpid()}.part")
        temp.write_bytes(raw)
        temp.replace(path)


class Process:
    def __init__(self,args,**kwargs):
        self.proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,**kwargs)

    def recv(self):
        line=self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Child closed with {self.proc.poll()} ({self.proc.args[0]})")
        return json.loads(line)

    def ask(self,op,**body):
        self.proc.stdin.write(wire(dict(op=op,**body))+b"\n")
        self.proc.stdin.flush()
        result=self.recv()
        if "error" in result:
            raise RuntimeError(str(result["error"]))
        return result["ok"]

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


def warm_orders(history):
    if not history:return []
    if all("played" in r for r in history):
        assert all(r["played"] in r["packet"]["legal"] for r in history)
        return [dict(packet=r["packet"],played=r["played"]) for r in history]
    from private_inputs import own_view
    p=history[-1]["packet"]
    seat=int(p["req"]["side"]["id"][1])-1
    settled=own_view(dict(seat=seat,history=history,current=p))["history"]
    return [dict(packet=original["packet"],played=clean["played"]) for original,clean in zip(history,settled,strict=True)]


def clean_foul(p, index):
    return {"id":index,"req":p["req"],"lines":p["lines"]}


def canonical_upstream(raw, req):
    cmd=raw.removeprefix("/choose ").removeprefix("/")
    words=cmd.split()
    if words[0]=="switch":
        assert len(words)==2 and words[1].isdigit()
        return " ".join(words)
    assert words[0]=="move"
    if not words[1].isdigit():
        ids=[v["id"] for v in req["active"][0]["moves"]]
        j=ids.index(words[1])
        words[1]=str(j+1)
    return " ".join(words)


class Historical(Process):
    def __init__(self):
        env=os.environ
        src=Path(env["PAIR_HIST_SOURCE"]).resolve()
        engine=Path(env["PAIR_HIST_ENGINE"]).resolve()
        super().__init__([env.get("PAIR_HIST_PYTHON",sys.executable),"-B","-u",str(HERE/"historic_seat.py")],
                         cwd=src,env=dict(env,FOUL_HISTORIC=str(src),FOUL_HISTORIC_ENGINE=str(engine),
                                          PYTHONHASHSEED="0",PYTHONPATH=os.pathsep.join([str(engine),str(src)])))
        self.ready=self.recv()
        assert self.ready["ready"] and self.ready["processes"]==4 and self.ready["search_ms"]==500

    def begin(self, opened, seed):
        seat=1-opened["seat"]
        history=warm_orders(opened["rival_history"])
        initial=history[0]["packet"] if history else opened["packets"][seat]
        if initial is None:
            # A waiting player can receive its first request one batch later.
            opening=opened["opening"]
            assert opening and not history
            initial=dict(opening,lines=opened["packets"][1-seat]["lines"])
        p0=initial["lines"]
        limit=p0.index("|start")
        view=dict(req=initial["preview"],lines=p0[:limit],own=initial["own"],seat=seat)
        tag=f"|switch|p{seat+1}a: "
        if initial.get("req") is not None:
            active,=[p for p in initial["req"]["side"]["pokemon"] if p["active"]]
            name=active["ident"]
            opening=initial["preview"]["side"]["pokemon"]
            lead,=[i for i,p in enumerate(opening) if p["ident"]==name]
        else:
            first=next(l.split("|")[2] for l in p0[limit:] if l.startswith(tag))
            name=first.replace(f"p{seat+1}a: ",f"p{seat+1}: ")
            lead,=[j for j,v in enumerate(view["req"]["side"]["pokemon"]) if v["ident"]==name]
        self.ask("preview",player=view,seed=seed,lead=lead)
        for j,r in enumerate(history):
            p=r["packet"]
            ans=self.ask("warm",player=clean_foul(p,j),played=r["played"])
            cmd=canonical_upstream(ans["command"],p["req"])
            assert cmd==r["played"] and cmd in p["legal"], (cmd,r["played"])
        self.prefix_len=len(history)
        return dict(warm_requests=len(history),latent=sum("compatible" in r for r in opened["rival_history"]),
                    lead=lead,history_sha=digest(history))

    def move(self,p,index):
        ans=self.ask("turn",player=clean_foul(p,index))
        cmd=canonical_upstream(ans["command"],p["req"])
        assert cmd in p["legal"] and ans["visits"]>0 and ans["worlds"]>0
        return cmd,dict(kind="historical_foul_search",view=digest(clean_foul(p,index)),visits=ans["visits"],worlds=ans["worlds"])

    def paired_begin(self,opened,cache,registration):
        """Share the actual Foul root response and post-choice private RNG across futures and workers."""
        from private_inputs import key_lock, own_view
        seat=1-opened["seat"]
        past=opened["rival_history"]
        current=opened["packets"][seat]
        if current is not None:
            identity=own_view(dict(seat=seat,history=past,current=current))
        elif past:
            identity=own_view(dict(seat=seat,history=past,current=past[-1]["packet"]))
            identity["current"]=None
        else:
            identity=dict(seat=seat,history=[],current=None,opening=opened["opening"])
        view=digest(identity)
        seed="public-game-four-terminal-foul-private-v2|"+view
        initial=self.begin(opened,seed)
        initial.update(private_seed=seed,private_view=view)
        if current is None:
            return initial,None
        key=digest([registration,self.ready,seed])
        path=cache/key[:2]/(key+".json")
        with key_lock(path.with_suffix(".lock")):
            if path.exists():
                rec=read(path)
                assert rec["key"]==key and rec["view"]==view and rec["command"] in current["legal"]
                ans=self.ask("warm",player=clean_foul(current,self.prefix_len),played=rec["command"])
                assert canonical_upstream(ans["command"],current["req"])==rec["command"]
                assert self.ask("private_rng",restore=rec["rng"])["rng"]==rec["rng"]
                initial["root_response_cache"]="hit"
            else:
                cmd,proof=self.move(current,self.prefix_len)
                proof.update(input_sha256=view,private_seed=seed)
                rec=dict(key=key,view=view,command=cmd,proof=proof,rng=self.ask("private_rng")["rng"])
                put(path,rec)
                initial["root_response_cache"]="fresh"
            return initial,(rec["command"],rec["proof"])
