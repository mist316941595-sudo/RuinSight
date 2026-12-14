"""Four updates from the same S0. Actual on-policy decisions only, real terminal scores only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from s1_io import *

EPOCHS=4
BATCH=256
LIMIT=.75
KL_CAP=.006
RATIO=.10
TEMPERATURE=.35


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(128,elementwise_affine=False),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("scale",torch.ones(()))

    def forward(self,z,old,mask):
        shift=self.scale*LIMIT*torch.tanh(self.net(z).squeeze(-1))
        return (old+shift).masked_fill(~mask,-1.e4)


def arrays(mode,device):
    design,league_pin=verify("league")
    _,study_pin=verify("study")
    part=[]
    pairs=[]
    sources={}
    n=0
    stats=Counter()
    rivals=Counter()
    for job in design["league"]:
        key=job["id"]
        file=dst("league",key)
        raw=read(file)
        assert raw["pin"]==league_pin and raw["job"]==job
        sources[key]=sha(file)
        if raw.get("technical"):
            stats["technical"]+=1
            continue
        score=raw["outcome"]["score"]
        assert raw["replay"]["score"]==score
        if score is None or not raw["free"]:
            stats["no_policy_sample"]+=1
            continue
        assert sha(shard(key))==raw["shard"]
        with np.load(shard(key),allow_pickle=False) as filedata:
            x={k:filedata[k] for k in ("z","old","prob","mask","v","action")}
        size=len(x["action"])
        assert size==raw["free"] and np.all(x["mask"].sum(1)>=2)
        events=[r for r in raw["rows"] if r["seat"]==job["spec"]["seat"] and "sample" in r["detail"]]
        assert len(events)==size
        a=x["old"].astype(np.float64)
        exp=np.where(x["mask"],np.exp(a-a.max(1,keepdims=True)),0.)
        assert np.allclose(exp/exp.sum(1,keepdims=True),x["prob"],rtol=1.e-8,atol=1.e-12)
        assert np.isfinite(x["z"]).all() and np.isfinite(x["v"]).all()
        for i,ev in enumerate(events):
            ai=x["action"][i]
            assert x["mask"][i,ai] and x["prob"][i,ai]>0 and ev["command"]==ev["legal"][ai]
            assert ev["detail"]["sampling_prob"]==x["prob"][i,ai]
        x["weight"]=np.full(size,1/size,dtype=np.float32)
        x["adv"]=(score-x.pop("v")).astype(np.float32)
        if raw.get("public"):
            f=dst("public",key)
            assert sha(f)==raw["public"]
            ref=read(f)
            pair=read(dst("pairs",key))
            sources[key+"-pairs"]=sha(dst("pairs",key))
            assert pair["pin"]==fingerprint([league_pin,study_pin,sha(f)])
            if "error" in pair:
                stats["unresolved"]+=1
            else:
                assert len(pair["delta"])==4 and all(-1<=s<=1 for s in pair["delta"])
                assert sha(dst("banks",key))==pair["bank"]
                for w in range(4):
                    q=dst("worlds",f"{key}-{w}")
                    assert pair["evidence"][w]==sha(q)
                    v=read(q)
                    assert [e["action"] for e in v["rows"]]==ref["choices"]
                    assert v["rows"][1]["score"]-v["rows"][0]["score"]==pair["delta"][w]
                pos=ref["index"]
                top,alt=ref["indices"]
                prob=x["prob"][pos]
                assert prob[top]>=prob[alt] and prob[alt]>=.019999 and list(np.argsort(-prob,kind="stable")[:2])==[top,alt]
                assert [events[pos]["legal"][j] for j in (top,alt)]==ref["choices"]
                assert pair["shrink"]==sum(pair["delta"])/8.
                stats["paired"]+=1
                if pair["shrink"]:
                    stats["directional"]+=1
                    pairs.append((n+pos,top,alt,pair["shrink"]))
        x["prob"]=x["prob"].astype(np.float32)
        part.append(x)
        n+=size
        rivals[job["rival"]]+=1
        stats["games"]+=1
        stats["actions"]+=size
        stats["sampled_non_greedy"]+=raw["changes"]
    if stats["games"]<360 or len(rivals)<4 or stats["paired"]<12 or not stats["directional"]:
        raise RuntimeError(f"训练数据不足，未生成候选。有效样本 {dict(stats)}，对手覆盖 {dict(rivals)}")
    full={k:torch.as_tensor(np.concatenate([q[k] for q in part]),device=device) for k in part[0]}
    full["action"]=full["action"].long()
    full["weight"]/=full["weight"].mean()
    ix,b,c,d=zip(*pairs)
    side={k:full[k][list(ix)] for k in ("z","old","mask","prob")}
    side.update(top=torch.tensor(b,device=device),alt=torch.tensor(c,device=device),delta=torch.tensor(d,device=device))
    return full,side,dict(counts=dict(stats),rivals=dict(rivals),sources=fingerprint(sources),study=study_pin,league=league_pin)


def get(x,field):
    return x.gather(1,field[:,None]).squeeze(1)


def objective(model,b,p,arm):
    pred=model(b["z"],b["old"],b["mask"])
    lognew=F.log_softmax(pred,dim=1)
    logold=F.log_softmax(b["old"],dim=1)
    kl=(b["prob"]*(logold-lognew)).sum(1)
    cost=1.5*(kl*b["weight"]).mean()
    if arm in ("joint","ppo"):
        ratio=(get(lognew,b["action"])-get(logold,b["action"])).exp()
        surrogate=torch.minimum(ratio*b["adv"],ratio.clamp(1-RATIO,1+RATIO)*b["adv"])
        cost=cost-(surrogate*b["weight"]).mean()
    if arm in ("joint","pair"):
        q=model(p["z"],p["old"],p["mask"])
        target=(get(p["old"],p["alt"])-get(p["old"],p["top"])+p["delta"]/TEMPERATURE).sigmoid()
        new_odds=get(q,p["alt"])-get(q,p["top"])
        mass=get(p["prob"],p["top"])+get(p["prob"],p["alt"])
        loss=F.binary_cross_entropy_with_logits(new_odds,target,reduction="none")
        cost=cost+.30*(loss*mass).mean()
    return cost


@torch.no_grad()
def audit(model,x):
    parts=[]
    for start in range(0,len(x["action"]),BATCH):
        f=slice(start,start+BATCH)
        new=model(x["z"][f],x["old"][f],x["mask"][f])
        assert torch.isfinite(new).all()
        parts.append(new)
    new=torch.cat(parts)
    old=x["old"]
    chosen=new.argmax(1)
    changed=chosen!=old.argmax(1)
    kl=(x["prob"]*(old.log_softmax(1)-new.log_softmax(1))).sum(1)
    assert get(x["mask"],chosen).all()
    displacement=(new-old).abs().max().item()
    assert displacement<=LIMIT+.0001
    return dict(kl=float((kl*x["weight"]).mean()),switches=int(changed.sum().item()),
        max_logit_step=displacement,below_one_percent=int(((get(x["prob"],chosen)<.01)&changed).sum().item()))


def fit(arm,x,p,device):
    torch.manual_seed(SEED)
    model=Adapter().to(device)
    initial=audit(model,x)
    assert initial["switches"]==0 and abs(initial["kl"])<1e-6
    if arm=="frozen":
        return model,[initial]
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.025)
    n=len(x["action"])
    records=[]
    for epoch in range(EPOCHS):
        check()
        tick("train","受约束训练",arm=arm,epoch=epoch+1)
        ids=torch.randperm(n,device=device,generator=torch.Generator(device=device).manual_seed(SEED+epoch))
        for start in range(0,n,BATCH):
            indices=ids[start:start+BATCH]
            b={k:v[indices] for k,v in x.items()}
            opt.zero_grad(set_to_none=True)
            loss=objective(model,b,p,arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        metrics=audit(model,x)
        if metrics["kl"]>KL_CAP:
            lo,hi=0.,float(model.scale)
            for _ in range(12):
                model.scale.fill_((lo+hi)/2)
                result=audit(model,x)
                if result["kl"]>KL_CAP:hi=float(model.scale)
                else:lo=float(model.scale)
            model.scale.fill_(lo)
            metrics=audit(model,x)
        assert metrics["kl"]<=KL_CAP+1.e-6 and metrics["below_one_percent"]==0
        records.append(dict(metrics,epoch=epoch+1,scale=float(model.scale)))
        print(arm,records[-1],flush=True)
    return model,records


def train():
    device=torch.device(GPU)
    torch.set_num_threads(2)
    tick("train","核对行为概率、配对回放与分区")
    x,p,provenance=arrays("all",device)
    paths={}
    results={}
    for arm in MODES:
        check()
        model,trace=fit(arm,x,p,device)
        f=ROOT/"models"/(arm+".pt")
        f.parent.mkdir(parents=True,exist_ok=True)
        tmp=f.with_suffix(".tmp")
        torch.save(dict(state=model.cpu().state_dict(),source=sha(BASELINE),arm=arm,
                        pin=provenance["study"],trace=trace),tmp)
        tmp.replace(f)
        saved=torch.load(f,map_location="cpu",weights_only=True)
        assert saved["arm"]==arm and saved["trace"]==trace
        paths[arm]=sha(f)
        results[arm]=trace
        write(ROOT/"updates.json",dict(results=results,provenance=provenance))
    write(ROOT/"trained.json",dict(at=now(),provenance=provenance,models=paths,results=results))
    tick("train","四组候选已冻结")


if __name__=="__main__":
    try:
        with lock("train") as ok:
            assert ok
            train()
    except lab.Pause:
        sys.exit(75)
