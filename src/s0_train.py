"""Equal-step bootstrap comparison. Store all model versions locally, never deploy."""
import math
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from s0_io import *
from s0_network import Student, objective, INPUT
from s0_features import MAX


def load_data(stage,data,device):
    specs={p["id"]:p for p in read(MANIFEST)["pairs"]}
    parts=[]
    for rec in data["good"]:
        if rec["stage"]!=stage:
            continue
        spec=specs[rec["id"]]
        assert spec["stage"]==stage and sha(receipt(spec))==rec["receipt"]
        path=features(spec)
        assert sha(path)==rec["features"]
        with np.load(path,allow_pickle=False) as f:
            x={k:f[k] for k in (*INPUT,"soft","label","wdl","kind","seat")}
        # Equal total weight per game, equal seats when both have free choices.
        free=x["mask"].sum(1)>1
        x["policy_weight"]=np.zeros(len(free),np.float32)
        x["value_weight"]=np.zeros(len(free),np.float32)
        for seat in (0,1):
            for arr,valid in (("policy_weight",free),("value_weight",x["wdl"]>=0)):
                idx=valid & (x["seat"]==seat)
                if idx.any():
                    x[arr][idx]=1/idx.sum()
        parts.append(x)
    out={k:torch.as_tensor(np.concatenate([x[k] for x in parts]),device=device) for k in parts[0]}
    assert len(out["label"])==data["totals"][stage]["decisions"]
    assert out["mask"].gather(1,out["label"][:,None]).all()
    for k in ("policy_weight","value_weight"):
        assert out[k].sum()>0
        out[k]=out[k]/out[k].mean()
    return out


def subset(data,idx):
    return {k:v[idx] for k,v in data.items()}


@torch.no_grad()
def evaluate(model,data,with_prior):
    model.eval()
    parts=[]
    for start in range(0,len(data["label"]),BATCH):
        x=subset(data,slice(start,start+BATCH))
        logits,v=model(x,with_prior)
        assert torch.isfinite(logits).all() and torch.isfinite(v).all()
        chosen=logits.argmax(1)
        valid=x["mask"].gather(1,chosen[:,None]).squeeze(1)
        label=x["label"]
        value_ok=x["wdl"]>=0
        expected=v.softmax(1)
        mse=((expected-F.one_hot(x["wdl"].clamp_min(0),3).float())**2).sum(1)
        ce=F.cross_entropy(logits,label,reduction="none")
        cold=(x["act"][:,:,13].gather(1,chosen[:,None])[:,0]<.01)
        swaps=x["act"][:,:,0]
        target_swap=swaps.gather(1,label[:,None])[:,0]
        did_swap=swaps.gather(1,chosen[:,None])[:,0]
        parts.append(torch.stack([valid.float(),(chosen==label).float(),ce,x["policy_weight"],
                    mse,x["value_weight"],cold.float(),target_swap,did_swap,x["kind"].float(),
                    (x["mask"].sum(1)>1).float(),value_ok.float()],dim=1).cpu())
    t=torch.cat(parts).numpy()
    assert t[:,0].min()==1
    free=t[:,10]>0
    ordinary=free & (t[:,9]==0)
    swap_target=ordinary & (t[:,7]>0)
    def avg(rows,k):
        return float(t[rows,k].mean()) if rows.any() else None
    def wm(k,w):
        return float(np.average(t[:,k],weights=t[:,w]))
    return dict(n=len(t),free=int(free.sum()),invalid=0,accuracy=wm(1,3),cross_entropy=wm(2,3),
             brier=wm(4,5),ordinary=avg(ordinary,1),swap_n=int(swap_target.sum()),
             switch_exact=avg(swap_target,1),switch_frequency=avg(ordinary,8),
             low_prior_rate=avg(ordinary,6),outcome_n=int(t[:,11].sum()))


def atomic_save(file,record):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix(".tmp")
    torch.save(record,tmp)
    tmp.replace(file)


def load_ckpt(path,device):
    return torch.load(path,map_location=device,weights_only=True)


def run_arm(arm,train,dev,pin,device):
    folder=ROOT/"models"/arm
    file=folder/"resume.pt"
    torch.manual_seed(SEED)
    model=Student(arm).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=0.002 if arm=="linear" else .00065,weight_decay=.01)
    history=[]
    if file.exists():
        ck=load_ckpt(file,device)
        assert ck["arm"]==arm and ck["pin"]==pin
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        history=ck["history"]
        del ck
    n=len(train["label"])
    for epoch in range(len(history)+1,EPOCHS+1):
        check()
        tic=time.monotonic()
        model.train()
        torch.manual_seed(SEED+epoch)
        gen=torch.Generator(device=device).manual_seed(SEED+epoch)
        ids=torch.randperm(n,device=device,generator=gen)
        keep=(torch.rand((n,1,1),device=device,generator=gen)>=.50).float()
        sums=torch.zeros(3,device=device)
        seen=0
        state("训练与开发验证",arm=arm,epoch=epoch,epochs=EPOCHS,step=0,steps=math.ceil(n/BATCH))
        for start in range(0,n,BATCH):
            if start%(BATCH*16)==0:
                check()
            idx=ids[start:start+BATCH]
            x=subset(train,idx)
            opt.zero_grad(set_to_none=True)
            loss,pi,val=objective(model,x,keep[start:start+BATCH])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            sums+=torch.stack((loss,pi,val)).detach()*len(idx)
            seen+=len(idx)
        summary=(sums/seen).cpu().tolist()
        assert all(math.isfinite(k) for k in summary)
        normal=evaluate(model,dev,True)
        hidden=evaluate(model,dev,False)
        metric=(normal["cross_entropy"]+hidden["cross_entropy"])/2
        row=dict(epoch=epoch,loss=summary,dev=normal,masked=hidden,criterion=metric,
                 seconds=time.monotonic()-tic)
        history.append(row)
        ckpt=dict(arm=arm,pin=pin,epoch=epoch,state=model.state_dict(),metrics=row)
        # One checkpoint per epoch enables exact selection and recovery after interruptions.
        atomic_save(folder/f"epoch-{epoch:02d}.pt",ckpt)
        atomic_save(file,dict(ckpt,history=history,optimizer=opt.state_dict()))
        write(folder/"history.json",history)
        print(arm,epoch,round(metric,5),normal["accuracy"],hidden["accuracy"],flush=True)
    best=min(history,key=lambda x:x["criterion"])
    path=folder/("epoch-%02d.pt"%best["epoch"])
    best_ck=load_ckpt(path,"cpu")
    assert best_ck["pin"]==pin and best_ck["metrics"]==best
    atomic_save(folder/"selected.pt",best_ck)
    return dict(best=best,epochs=len(history),parameters=sum(p.numel() for p in model.parameters()),
                selected=sha(folder/"selected.pt"))


def render(data,results,gate):
    lines=["# S₀ 首轮策略训练",now(),"",gate["decision"],"",
           "独立采集的 K 对 K 对局用于基础动作排序与合法命令学习。E2 分支不进入训练。"
           "胜平负预测只拟合 K 的续局，梯度不会回传给策略。未训练动作差值 Q。","",
           "| 分区 | 已复播对局 | 正式终局 | 决策数 | 无法回写的命令数 | 对手成员识别不全的决策 |",
           "|---|---:|---:|---:|---:|---:|"]
    for k in ("train","dev"):
        s=data["totals"][k]
        lines.append(f"| {k} | {s['games']} | {s['terminals']} | {s['decisions']} | {s['unwritable']} | {s['incomplete_public']} |")
    lines.extend(["",f"未采集成功的对局数为 {len(data['bad'])}。引擎截尾无终局标签。","",
           "| 结构 | 参数量 | 入选轮次 | 可见先验一致率 | 隐藏先验一致率 | 隐藏先验交叉熵 | 胜平负 Brier |",
           "|---|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        r=results[arm]
        x=r["best"]
        lines.append(f"| {arm} | {r['parameters']:,} | {x['epoch']} | {x['dev']['accuracy']:.2%} | {x['masked']['accuracy']:.2%} | {x['masked']['cross_entropy']:.4f} | {x['dev']['brier']:.4f} |")
    lines.extend(["","每场、每席等权。策略统计排除只有一项可选的请求。选轮依据是两种先验条件下开发交叉熵的等权平均。"
                  "先验隐藏时仍保留冻结历史。该数据来自同一代策略，开发集用于选轮，不能作为封存盲测或实战提分证据。",
                  "检查点按结构保存在 runs/S0-20261212/models。下一步对比冻结 A 和 K，检验无搜索整局表现。未修改上线版本。"])
    save_text(BASE/"S0-训练验收.md","\n".join(lines)+"\n")


def train():
    check()
    gate=verify_gate()
    data=read(ROOT/"dataset.json")
    assert data["pin"]==gate and len(data["good"])+len(data["bad"])==240
    pin=fingerprint([gate,sha(ROOT/"dataset.json")])
    device=torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    state("加载隔离训练与开发分区")
    train=load_data("train",data,device)
    dev=load_data("dev",data,device)
    results={}
    for arm in ARMS:
        check()
        results[arm]=run_arm(arm,train,dev,pin,device)
        write(ROOT/"comparison.json",results)
    render(data,results,read(ROOT/"gate.json"))
    write(ROOT/"trained.json",dict(at=now(),pin=pin,dataset=sha(ROOT/"dataset.json"),
              gate=gate,comparison=sha(ROOT/"comparison.json"),device=torch.cuda.get_device_name(device)))
    state("三组训练已完成")


if __name__=="__main__":
    try:
        with guard("train") as acquired:
            assert acquired
            train()
    except Paused:
        sys.exit(75)
