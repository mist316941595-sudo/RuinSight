"""Small, antisymmetric value correction trained on actual paired terminal outcomes."""
from collections import Counter, defaultdict
from pathlib import Path
import math

import numpy as np

from factor_common import HERE, REG, VALUE, read, root_input, sha, write
import re
from functools import lru_cache
from factor_common import arena


@lru_cache(maxsize=1)
def _dex():
    return read(arena.RESEARCH / "independent" / "dex.json")


def ident(value):
    return re.sub("[^a-z0-9]", "", value.lower())


WIDTH = 53


def health(condition):
    first = condition.split()[0]
    if first == "0":
        return 0.
    a, _, b = first.partition("/")
    return float(np.clip(int(a) / int(b),0,1)) if a.isdigit() and b.isdigit() and int(b) else 0.


class Context:
    def __init__(self, player, mass):
        self.req=player["current"]["req"]
        self.mass=mass
        self.seat=player["seat"]
        self.mon=self.req["side"]["pokemon"]
        self.active=next((m for m in self.mon if m["active"]), self.mon[0])
        self.active_hp=health(self.active["condition"])
        self.lines=[line for x in player["history"] for line in x["packet"]["lines"]]+player["current"]["lines"]
        self.their_tag=f"p{2-self.seat}"
        self.our_tag=f"p{1+self.seat}"
        their_type=[]
        public_tera={}
        his_hp=1.
        his_status=0.
        field=[set(),set()]
        turns=0
        for ln in self.lines:
            s=ln.split("|")
            if len(s)<3:continue
            event=s[1]
            if event=="turn" and s[2].isdigit():
                turns=int(s[2])
            if event in ("-sidestart","-sideend") and len(s)>3:
                x=0 if s[2].startswith(self.our_tag) else 1
                field[x].add(ident(s[3].removeprefix("move: "))) if event=="-sidestart" else field[x].discard(ident(s[3].removeprefix("move: ")))
            if not s[2].startswith(self.their_tag):continue
            if event in ("switch","drag","replace","detailschange","-formechange") and len(s)>3:
                details=s[3].split(", ")
                lookup=_dex()["species"].get(ident(details[0]),{})
                their_type=lookup.get("types",[])
                explicit=next((ident(part.split(":",1)[1]) for part in details[1:] if part.startswith("tera:")),None)
                if explicit:
                    public_tera[s[2]]=explicit
                if public_tera.get(s[2]) not in (None,"stellar"):
                    their_type=[public_tera[s[2]]]
                if event in ("switch","drag","replace") and len(s)>4 and s[4]:
                    his_hp=health(s[4])
                    his_status=float(len(s[4].split())>1 and his_hp>0)
            if event in ("-damage","-heal") and len(s)>3:
                his_hp=health(s[3])
            if event=="-terastallize" and len(s)>3:
                public_tera[s[2]]=ident(s[3])
                if public_tera[s[2]]!="stellar":
                    their_type=[public_tera[s[2]]]
            if event in ("-status","-curestatus"):
                his_status=float(event=="-status")
        self.opp_type=their_type
        self.enemy_hp=his_hp
        self.tempo=min(turns,45)/45
        hazards={"stealthrock","spikes","toxicspikes","stickyweb"}
        self.field=(min(3,len(hazards&field[0]))/3,min(3,len(hazards&field[1]))/3)
        self.own_alive=sum(health(m["condition"])>0 for m in self.mon)/6
        self.enemy_status=his_status
        self.our_screen=float(bool({"lightscreen","reflect","auroraveil"}&field[0]))
        self.cache={}

    def action(self, command):
        if command in self.cache:
            return self.cache[command]
        text = command.split()
        index = int(text[1])-1
        switch = text[0]=="switch"
        tera = "terastallize" in text
        dest_hp=0.
        attack={}
        slots=(self.req.get("active") or [{}])[0].get("moves", [])
        moveid=""
        if switch:
            dest_hp=health(self.mon[index]["condition"])
        elif index<len(slots):
            slot=slots[index]
            moveid=ident(slot.get("id",slot.get("move","")))
            attack=_dex()["moves"].get(moveid,{})
        dmg=attack.get("bp",0)/150
        typ=attack.get("type","")
        ratio = 1.
        mult=_dex()["matchup"].get(typ,{})
        for name in self.opp_type:
            if isinstance(mult,dict):
                ratio *= mult.get(name,1.)
        ratio = np.clip(ratio, 0, 4)/4
        status=attack.get("category")=="Status"
        attacking=bool(attack and not status)
        clears=moveid in {"rapidspin","defog","mortalspin","tidyup","courtchange"}
        setup=bool(attack.get("boost",False) and status)
        rocks=bool(attack.get("hazard",False))
        protect=moveid in {"protect","detect","spikyshield","banefulbunker","burningbulwark","silktrap"}
        priority=float(np.clip(attack.get("priority",0),-3,3))/3
        p=math.log(max(1e-6,float(self.mass.get(command,0))))/12
        b=np.array([p, float(switch), float(tera), float(status), float(attacking), dmg, attacking*ratio,
            priority, float(attack.get("heal",False)), float(attack.get("drain",False)),
            float(attack.get("pivot",False)), float(rocks), float(clears), float(setup), float(protect), dest_hp,
            float(attack.get("multihit",False)), float(attack.get("recoil",False))],dtype=np.float64)
        xx=np.concatenate((b,
            b[[0,1,2,3,4,5,8,10,13,14]] * self.active_hp,
            b[[0,1,2,4,5,6,7,10,13]] * self.enemy_hp,
            b[[0,1,2,3,4,8,11,13]] * self.tempo,
            [self.field[0]*switch,self.field[0]*clears,self.field[1]*rocks,
             self.our_screen*setup,self.own_alive*switch,self.enemy_status*attacking,
             self.enemy_status*protect,float(any(self.req.get("forceSwitch") or []))*switch]))
        assert len(xx)==WIDTH and np.isfinite(xx).all()
        self.cache[command]=xx
        return xx


def attached_rows(entry):
    report=[]
    seen=set()
    for p in entry["receipts"]:
        f=Path(p["path"])
        assert sha(f)==p["sha256"]
        r=read(f)
        assert r["view_sha256"]==entry["view"]
        mapped={row["action"]:row for row in r["rows"]}
        ordered=[mapped[cmd] for cmd in entry["actions"]]
        assert all(x["replay_ok"] and x["status"] in ("official_win","official_draw") and x["score"] is not None
                   for x in ordered)
        a,b=ordered
        k=(a["opponent"],a["sheet_sha256"],a["future"],a["seed"])
        assert k==(b["opponent"],b["sheet_sha256"],b["future"],b["seed"])
        if k in seen:
            continue
        seen.add(k)
        report.append((k[0],float(a["score"]),float(b["score"])))
    for f in sorted((HERE/"laplace").glob(entry["id"]+"-*.json.gz")):
        r=read(f)
        assert r["entry"]==entry["id"] and r["registration"]==sha(REG)
        if r.get("status") != "official":
            continue
        a,b=r["rows"]
        assert [a["action"],b["action"]]==entry["actions"] and a["replay"]["score"]==a["score"] and b["replay"]["score"]==b["score"]
        report.append(("laplace",float(a["score"]),float(b["score"])))
    return report


def train_value(minimum_laplace=4):
    reg=read(REG)
    rows, sample_count = [], Counter()
    cluster_sizes=Counter(r["cluster"] for r in reg["roots"] if r["split"]=="train")
    for r in reg["roots"]:
        if r["split"]!="train":
            continue
        ctx=Context(root_input(r,"search")["player"],root_input(r,"meta")["original_mass"])
        a,b=r["actions"]
        x=ctx.action(b)-ctx.action(a)
        bucket=defaultdict(list)
        for rival,first,second in attached_rows(r):
            bucket[rival].append(second-first)
        assert bucket["historical_foul"] and bucket["released_kakuna"]
        for name,v in bucket.items():
            sample_count[name]+=len(v)
            rows.append((r["cluster"], x, np.mean(v), 1/(cluster_sizes[r["cluster"]]*len(bucket)), name))
    x=np.stack([r[1] for r in rows])
    y=np.asarray([r[2] for r in rows])
    w=np.array([r[3] for r in rows])
    sd=np.maximum(.12,np.sqrt(np.average(x*x,weights=w,axis=0)))
    x=x/sd

    def ridge(ids,penalty):
        t=x[ids]*np.sqrt(w[ids,None])
        u=y[ids]*np.sqrt(w[ids])
        return np.linalg.solve(t.T@t + np.eye(WIDTH)*penalty, t.T@u)

    groups=np.array([r[0] for r in rows])
    candidates=(1.,4.,16.,64.)
    stats={}
    for penalty in candidates:
        fold=[]
        for group in sorted(set(groups)):
            others=groups!=group
            theta=ridge(others,penalty)
            errors=(x[~others]@theta-y[~others])**2
            fold.append(float(np.average(errors,weights=w[~others])))
        stats[str(penalty)]=float(np.mean(fold))
    penalty=min(candidates,key=lambda p:(stats[str(p)], -p))
    weights=ridge(np.ones(len(x),dtype=bool),penalty)/sd
    lap_receipts={p.name:sha(p) for p in sorted((HERE/"laplace").glob("*.json.gz"))}
    result=dict(registration=sha(REG),features=WIDTH,weights=weights.tolist(),clusters=len(cluster_sizes),
                positions=sum(cluster_sizes.values()), paired_labels=dict(sample_count),
                selected_penalty=penalty,group_validation_mse=stats,architecture="antisymmetric ridge on legal action features",
                laplace=lap_receipts, implementation=sha(Path(__file__)))
    assert sample_count["laplace"]>=minimum_laplace
    return result


def fit():
    result=train_value()
    write(VALUE,result)
    print("paired value frozen",result["positions"],result["paired_labels"],"penalty",result["selected_penalty"],flush=True)


class PairedValue:
    def __init__(self,config,trained=None):
        r=read(VALUE) if trained is None else trained
        assert r["registration"]==sha(REG) and r["implementation"]==sha(Path(__file__))
        self.weights=np.array(r["weights"])
        assert self.weights.shape==(WIDTH,)
        self.blend=config["value_blend"]
        self.cap=config["correction_cap"]

    def predict(self,ctx,base,action):
        return float(np.clip((ctx.action(action)-ctx.action(base))@self.weights,-.40,.40))

    def adjust(self, result, ctx, actions):
        out=dict(result)
        records={}
        anchor=actions[0]
        for cmd,r in result["relative"].items():
            q=self.predict(ctx,anchor,cmd)
            shift=float(np.clip(self.blend*(q-r["mean"]),-self.cap,self.cap))
            world=np.clip(np.asarray(r["world_differences"],dtype=float)+shift,-1.,1.)
            records[cmd]=dict(r,world_differences=world.tolist(),mean=float(world.mean()),
                standard_error=float(world.std(ddof=1)/np.sqrt(len(world))),positive=int((world>0).sum()),
                paired_value=q,value_shift=shift)
        out["relative"]=records
        return out
if __name__=="__main__":
    fit()
