"""Seat-local features, one row per Showdown physical order. No access to the judge or opponent pack."""
import hashlib
import re
from functools import lru_cache
import numpy as np

MAX = 13
BINS = 8192
MON = 22
ACT = 17
FIELD = 24
STATUSES = ("brn","par","slp","frz","psn","tox")
HAZARDS = ("stealthrock","spikes","toxicspikes","stickyweb","reflect","lightscreen","auroraveil","tailwind")


def normalize(x):
    return re.sub("[^a-z0-9]","",str(x).lower())


@lru_cache(18000)
def tok(group, value):
    key = normalize(value or "")
    if not key:
        return 0
    return 1 + int.from_bytes(hashlib.blake2s((group+"/"+key).encode(),digest_size=4).digest(),"little") % (BINS-1)


def health(s):
    parts = str(s or "").split()
    if not parts:
        return 0., 0., ""
    try:
        ratio = parts[0].split("/")
        hp = float(ratio[0]) / (float(ratio[1]) if len(ratio)>1 else 1.)
        return min(1.,max(0.,hp)),1.,parts[1] if len(parts)>1 else "healthy"
    except (IndexError,ValueError,ZeroDivisionError):
        return 0.,0.,""


def species(x):
    return normalize(x.split(",")[0].replace("-*",""))


class Public:
    def __init__(self, seat):
        self.seat = seat
        self.me = "p"+str(seat+1)
        self.them = "p"+str(2-seat)
        self.other = []
        self.cur = None
        self.nick = {}
        self.turn = 0
        self.tera = [False,False]
        self.weather = ""
        self.layers = [{},{}]
        self.fields = set()
        self.fainted = False

    def switch(self, who, details, cond):
        name = species(details)
        short = normalize(who.split(": ",1)[-1])
        idx = self.nick.get(short)
        exact = [j for j,m in enumerate(self.other) if m["species"]==name]
        near = [j for j,m in enumerate(self.other)
                if name.startswith(m["species"]) or m["species"].startswith(name)]
        if len(exact)==1:
            idx = exact[0]
        if idx is None and len(near)==1:
            idx = near[0]
        self.cur=idx
        if idx is not None:
            self.nick[short]=idx
            self.other[idx].update(condition=cond, seen=True)

    def update(self, lines):
        for line in lines:
            f=line.split("|")+[""]*6
            event, who, x, y = f[1:5]
            own = who.startswith(self.me)
            opp = who.startswith(self.them)
            if event=="poke" and opp and len(self.other)<6:
                self.other.append(dict(species=species(x),moves=[]))
            if event=="turn":
                self.turn=int(who)
            if event=="-weather":
                self.weather=normalize(who)
            if event in ("-sidestart","-sideend") and (opp or own):
                side=self.layers[int(opp)]
                layer=normalize(x.split(":")[-1])
                side[layer]=0 if event=="-sideend" else min(3,side.get(layer,0)+1)
            if event=="-swapsideconditions":
                self.layers.reverse()
            if event in ("-fieldstart","-fieldend"):
                key=normalize(who.split(":")[-1])
                (self.fields.add if event=="-fieldstart" else self.fields.discard)(key)
            if event=="-terastallize" and (opp or own):
                self.tera[int(opp)]=True
            if event=="faint" and own:
                self.fainted=True
            if event in ("switch","drag","replace"):
                if own:
                    self.fainted=False
                if opp:
                    self.switch(who,x,y)
            if self.cur is None or not opp:
                continue
            mon=self.other[self.cur]
            if event in ("-damage","-heal","-sethp"):
                mon["condition"]=x
            elif event=="faint":
                mon["condition"]="0 fnt"
            elif event in ("-status","-curestatus") and mon.get("condition"):
                mon["condition"]=mon["condition"].split()[0]+(" "+x if event=="-status" else "")
            elif event=="-terastallize":
                mon["teraType"]=x
                mon["terastallized"]=x
            elif event=="-item":
                mon["item"]=x
            elif event=="-enditem":
                mon["item"]="none"
            elif event=="-ability":
                mon["ability"]=x
            elif event=="move" and x and x not in mon["moves"] and "[from]" not in line:
                mon["moves"].append(x)

    def encode(self, packet, history, masses, peaks, writable):
        req=packet["req"]
        assert req["side"]["id"]==self.me
        own=req["side"]["pokemon"]
        assert len(own)==6 and len(history)==900
        self.update(packet["lines"])
        others=(self.other+[{}]*6)[:6]
        ids=np.zeros((12,8),np.int64)
        mons=np.zeros((12,MON),np.float32)
        for i,m in enumerate([*own,*others]):
            our=i<6
            hp,known,st=health(m.get("condition"))
            moves=m.get("moves",[])[:4]
            mid=species(m["details"]) if our else m.get("species","")
            ids[i,:4]=[tok("species",mid),tok("ability",m.get("ability")),tok("item",m.get("item")),
                       tok("tera",m.get("teraType"))]
            ids[i,4:4+len(moves)]=[tok("move",move) for move in moves]
            active=m["active"] if our else self.cur==i-6
            mons[i]=[our,active,hp,known,st=="fnt",bool(m.get("terastallized")),our or bool(m.get("seen")),
                     len(moves)/4, bool(m.get("ability")),bool(m.get("item") or our),bool(m.get("teraType")),
                     *[st==code for code in STATUSES],
                     *[m.get("stats",{}).get(k,0)/512 for k in ("atk","def","spa","spd","spe")]]
        field=np.asarray([min(self.turn,300)/100,*self.tera,
                          *[self.weather==w for w in ("raindance","sunnyday","sandstorm","snow")],
                          "trickroom" in self.fields,
                          *[s.get(h,0) for s in self.layers for h in HAZARDS]],np.float32)
        assert field.shape==(FIELD,)
        active=(req.get("active") or [{}])[0]
        forced=bool(any(req.get("forceSwitch") or []))
        kind=1 if forced and self.fainted else 2 if forced else 0
        legal=packet["legal"]
        assert 0 < len(legal) <= MAX and len(set(legal))==len(legal)
        moves=active.get("moves") or []
        actions=np.zeros((MAX,ACT),np.float32)
        # Zero is a null target. One through six point at the current request's own member.
        targets=np.zeros(MAX,np.int64)
        move_ids=np.zeros(MAX,np.int64)
        mask=np.zeros(MAX,np.bool_)
        policy=np.zeros(MAX,np.float32)
        for i,cmd in enumerate(legal):
            parts=cmd.split()
            assert parts[0] in ("move","switch")
            swap=parts[0]=="switch"
            n=int(parts[1])-1
            if swap:
                assert 0 <= n < 6
                targets[i]=n+1
            move=moves[n] if not swap and 0<=n<len(moves) else {}
            move_ids[i]=tok("move",move.get("id"))
            p=max(0.,float(masses.get(cmd,0.)))
            peak=max(0.,float(peaks.get(cmd,0.)))
            mask[i]=cmd in writable
            policy[i]=p
            actions[i]=[swap,not swap,"terastallize" in parts,kind==0,kind==1,kind==2,
                        bool(active.get("canTerastallize")),bool(active.get("trapped")),bool(active.get("maybeTrapped")),
                        move.get("pp",0)/64,move.get("maxpp",0)/64, bool(move.get("disabled")),
                        (move.get("pp",0)/max(1,move.get("maxpp",0))),
                        p,peak,max(-16.,np.log(max(peak,1e-12)))/16,1.]
        assert mask.any() and np.isfinite(history).all() and np.isfinite(policy).all()
        assert np.abs(policy.sum()-1)<.005 and policy[~mask].sum()<.001
        policy/=policy.sum()
        return dict(hist=np.array(history,np.float32),ids=ids,mons=mons,field=field,act=actions,
                    move=move_ids,target=targets,mask=mask,soft=policy,kind=np.int64(kind),
                    missing=np.int64(len(legal)-mask.sum()),unresolved=np.int64(6-len(self.other) or self.cur is None))
