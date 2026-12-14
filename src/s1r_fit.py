"""Low-capacity antisymmetric regression for the terminal advantage of the second action."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from s1r_data import *

RIDGE=4.
MIN_GAIN=.05
EDGES=(.5,1.)
NFOLD=6


def actions(log,mask):
    a,b=np.argsort(-np.where(mask,log,-np.inf),kind="stable")[:2]
    assert mask[a] and mask[b]
    return int(a),int(b),float(log[a]-log[b])


def contrast(z,log,menu,a,b):
    def embed(i):
        row=z[i].astype(np.float64)
        cmd=menu[i]
        types=(cmd.startswith("switch "),cmd.endswith(" terastallize"))
        return np.r_[(row-row.mean())/max(row.std(),1.e-6)/np.sqrt(row.size),np.asarray(types)*.4]
    return np.r_[embed(b)-embed(a),float(log[b]-log[a])/LIMIT*.5]


def predict(bundle,z,log,mask,menu,view):
    a,b,gap=actions(log,mask)
    assert log.argmax()==a
    if gap>LIMIT:
        return a,a,None
    gain=float(np.dot(bundle["coef"],contrast(z,log,menu,a,b)))
    assert np.isfinite(gain)
    prob=bundle["rates"][int(np.searchsorted(EDGES,gap))]
    draw=int(fingerprint(["random-switch",SEED,view])[:13],16)/float(2**52)
    return b if gain>MIN_GAIN else a,b if draw<prob else a,gain


def observations(plan,pin):
    seen=set()
    sources={}
    rows=[]
    errors=Counter()
    for t in plan["roots"]:
        check()
        k=t["id"]
        out=dst("pairs",k)
        r=read(out)
        assert r["task"]==t and r["pin"]==pin and k not in seen
        seen.add(k)
        sources[k]=sha(out)
        if r.get("error"):
            errors[r["error"]]+=1
            continue
        view=dst("public",k)
        bank=dst("banks",k)
        assert r["view"]==sha(view) and r["bank"]==sha(bank)
        assert read(view)["view_sha256"]==t["view_sha256"]
        p=fingerprint([pin,t,sha(view)])
        sheets=set()
        for w in range(4):
            path=dst("worlds",f"{k}-{w}")
            assert sha(path)==r["evidence"][w]
            item=read(path)
            assert item["pin"]==p and item["world"]==w and item["bank"]==r["bank"]
            sheets.add(item["sheet"])
            v,u=item["rows"]
            assert [v["action"],u["action"]]==t["choices"]
            foe=str(1-t["seat"])
            assert v["trace"][0][foe]==u["trace"][0][foe]
            for row in (v,u):
                assert row["score"]==row["proof"]["score"] and row["score"] in (0,.5,1)
                assert row["proof"]["commands"]==sum(map(len,row["trace"]))
            assert u["score"]-v["score"]==r["delta"][w]
        assert len(sheets)==4 and r["shrink"]==sum(r["delta"])/8
        assert t["shard"]==sha(s1.shard(t["game"]))
        with np.load(s1.shard(t["game"]),allow_pickle=False) as x:
            i=t["index"]
            z,l,m=x["z"][i],x["old"][i],x["mask"][i]
            a,b,gap=actions(l,m)
            assert [a,b]==t["indices"] and t["gap"]==gap<=LIMIT and x["prob"][i,b]>=.02
        menu={a:t["choices"][0],b:t["choices"][1]}
        feat=contrast(z,l,menu,a,b)
        assert np.allclose(feat,-contrast(z,l,menu,b,a))
        rows.append((t["game"],k,feat,gap,float(np.mean(r["delta"]))))
    return rows,dict(errors),fingerprint(sources)


def fit(rows):
    # Each game has one unit of weight. No labels or match results from development enter here.
    games,ids,x,gaps,y=zip(*rows)
    counts=Counter(games)
    w=np.array([1/counts[g] for g in games])
    x=np.stack(x)
    y=np.array(y)
    folds=np.array([int(fingerprint([SEED,"fold",g])[:8],16)%NFOLD for g in games])
    def solve(idx):
        a=x[idx]
        q=w[idx]
        return np.linalg.solve((a.T*q)@a+RIDGE*np.eye(x.shape[1]),(a.T*q)@y[idx])
    cv=np.zeros(len(rows))
    for fold in range(NFOLD):
        cv[folds==fold]=x[folds==fold]@solve(folds!=fold)
    assert np.all(np.isfinite(cv))
    # Match the control frequency within logit-gap bins using out-of-game predictions only.
    bins=np.searchsorted(EDGES,gaps)
    switched=cv>MIN_GAIN
    rates=[float(np.mean(switched[bins==i])) if (bins==i).any() else 0. for i in range(len(EDGES)+1)]
    coef=solve(np.ones(len(rows),bool))
    return dict(coef=coef.tolist(),rates=rates,counts=dict(roots=len(rows),games=len(counts),
         positive=int(sum(y>0)),tie=int(sum(y==0)),negative=int(sum(y<0)),cv_switches=int(sum(switched))),
         cv=dict(by_game=True,team_disjoint=False,mean_delta=float(np.average(switched*y,weights=w)),
          if_switched=float(np.average(y[switched],weights=w[switched])) if switched.any() else None,
          decisions={k:dict(delta=float(v),pred=float(z)) for k,v,z in zip(ids,y,cv)}))


def train():
    plan,pin=verify("data-pin")
    _,study=verify("experiment")
    with lock("fit") as ok:
        assert ok
        signal("fit","复核配对复播与训练样本")
        rows,errors,sources=observations(plan,pin)
        if not rows or not any(t[-1] for t in rows):
            raise ValueError("没有可辨别的终局差，无法训练")
        result=fit(rows)
        write(RUN/"frozen.json",dict(result,at=now(),pin=pin,study=study,sources=sources,
               ridge=RIDGE,threshold=MIN_GAIN,bins=list(EDGES),errors=errors))
        print(now(),result["counts"],result["rates"],flush=True)


if __name__=="__main__":
    try:
        train()
    except lab.Pause:
        sys.exit(75)
