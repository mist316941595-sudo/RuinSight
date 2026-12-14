"""Use complete two-seat team pairs for interval estimates. Missing games never become draws."""
from collections import defaultdict,Counter
from statistics import mean
import numpy as np
from e3_design import *

NAMES=dict(k="K 基线",full="Transformer",local="逐招网络",linear="线性",
           full_hidden="Transformer 隐藏先验",local_hidden="逐招网络隐藏先验",linear_hidden="线性隐藏先验")


def inspect(row,spec,job,pin):
    assert row["pin"]==pin and row["job"]==job and row["spec"]==spec
    if row.get("technical"):
        return None
    outcome,proof=row["outcome"],row["replay"]
    score=outcome["score"]
    assert outcome["fallbacks"]==0 and proof["score"]==score
    assert outcome["terminal_reason"]==proof["terminal"]
    assert proof["commands"]==len(row["rows"])
    assert score in (0,.5,1,None)
    assert (score is not None)==outcome["terminal_reason"].startswith("official_")
    assert all(v["command"] in v["legal"] for v in row["rows"])
    if job["foe"]=="A":
        assert row["search"]["checked"]>0
    else:
        assert not row["search"]
    return score


def cluster(values,spread):
    lo,hi=spread
    n=len(values)
    usable=[mean(x) for x in values if None not in x]
    assert all(len(x)==2 for x in values)
    bounds=[mean(mean(v if v is not None else lim for v in x) for x in values) for lim in (lo,hi)]
    ci=None
    if len(usable)>=2:
        draws=np.random.default_rng(SEED).choice(usable,size=(10000,len(usable))).mean(1)
        ci=np.quantile(draws,[.025,.975]).tolist()
    return dict(pairs=n,complete=len(usable),mean=mean(usable) if usable else None,ci=ci,bounds=bounds)


def audit(plan,pin):
    table={}
    totals=defaultdict(Counter)
    output={}
    signatures={}
    commands=0
    for j,s in jobs(plan):
        path=receipt(j)
        row=read(path)
        signatures[j["id"]]=sha(path)
        score=inspect(row,s,j,pin)
        arm,foe=j["arm"],j["foe"]
        key=(foe,j["group"],s["seat"],arm)
        assert key not in table
        table[key]=score
        if arm=="k" and foe=="K":
            # Same physical K/K fixture supplies the opposite perspective, once.
            table[(foe,j["group"],1,"k")]=None if score is None else 1-score
        t=totals[foe+"_"+arm]
        t["n"]+=1
        if row.get("technical"):
            t["technical"]+=1
            continue
        commands+=row["replay"]["commands"]
        t[{1:"win",.5:"draw",0:"loss",None:"cut"}[score]]+=1
        u=row["summary"]
        t["decisions"]+=u["commands"]
        t["changed"]+=u["changed"]
        t["changed_games"]+=int(u["changed"]>0)
        t["free"]+=u["free"]
        t["low_prior"]+=u["low_prior"]
        t["unmapped"]+=u["unmapped"]
        t["seconds"]+=row["choice_seconds"][str(j["seat"])]
        if arm!="k":
            refjob=dict(j,id=f"g{j['group']:02d}-{foe}-{j['seat'] if foe=='A' else 0}-k")
            ref=read(receipt(refjob))
            if ref.get("technical"):
                continue
            assert ref["orders"]==row["orders"]
            def trajectory(rec):
                return [(v["batch"],v["seat"],v["command"]) for v in rec["rows"]]
            a,b=trajectory(ref),trajectory(row)
            first=next(((x,y) for x,y in zip(a,b) if x!=y),None)
            if not first:
                if a==b:
                    t["same_trajectory"]+=1
                    prior=ref["outcome"]["score"]
                    if prior is not None and foe=="K" and j["seat"]==1:
                        prior=1-prior
                    assert prior==score
                else:
                    t["length_mismatch"]+=1
            else:
                x,y=first
                t["student_first" if x[1]==y[1]==j["seat"] else "other_first"]+=1
    assert len(signatures)==488
    for foe,n,arms in (("A",12,A_MODES),("K",32,K_MODES)):
        for arm in arms:
            values=[]
            diff=[]
            for i in range(n):
                q=[table[foe,i,s,arm] for s in (0,1)]
                base=[table[foe,i,s,"k"] for s in (0,1)]
                values.append(q)
                diff.append([None if a is None or b is None else a-b for a,b in zip(q,base)])
            key=foe+"_"+arm
            output[key]=dict(counts=dict(totals[key]),absolute=cluster(values,(0,1)),vs_k=cluster(diff,(-1,1)))
    return dict(at=now(),pin=pin,score=output,commands=commands,files=signatures,kk=dict(totals["K_k"]))


def pp(v):
    return "无估计" if v is None else f"{v*100:.2f}"


def interval(v):
    return "无估计" if v is None else " 至 ".join(pp(x) for x in v)


def report(plan,pin):
    data=audit(plan,pin)
    lines=["# S₀ 新阵容整局开发对照",now(),"",
           "同一阵容对交换双方策略，保持首发规则和对局随机种子。每场在官方引擎重放。对冻结 A 的主项为 Transformer 第 6 轮相对 K 的配对得分差。",
           "",f"回执共 {len(data['files'])} 份。核对正式及截尾回放指令 {data['commands']:,} 条。技术失败与截尾不作平局。"]
    for foe,modes in (("A",A_MODES),("K",K_MODES)):
        lines+=["","## 对"+("冻结 A" if foe=="A" else "原版 Kakuna"),"",
                "| 我方 | 胜/平/负 | 技术/截尾 | 完整簇得分 % | K 配对完整簇 | 相对 K 百分点 | 簇 95% 区间 | 未决边界 |",
                "|---|---:|---:|---:|---:|---:|---|---|"]
        for arm in modes:
            r=data["score"][foe+"_"+arm]
            t=Counter(r["counts"])
            v=r["vs_k"]
            lines.append(f"| {NAMES[arm]} | {t['win']}/{t['draw']}/{t['loss']} | {t['technical']}/{t['cut']} | {pp(r['absolute']['mean'])} | {v['complete']}/{v['pairs']} | {pp(v['mean'])} | {interval(v['ci'])} | {interval(v['bounds'])} |")
        lines+=["","| 我方 | 与 K 选招不同 / 可选决策 | 至少一次改招的场次 | 同轨迹 | 对手先分叉 | 平均每手毫秒 |",
                "|---|---:|---:|---:|---:|---:|"]
        for arm in modes:
            t=Counter(data["score"][foe+"_"+arm]["counts"])
            ms=1000*t["seconds"]/max(1,t["decisions"])
            lines.append(f"| {NAMES[arm]} | {t['changed']}/{t['free']} | {t['changed_games']} | {t['same_trajectory']} | {t['other_first']} | {ms:.1f} |")
    lines+=["","## 解释范围","",
        "每组两席等权。只在已完成的阵容簇上计算点估计与区间，按阵容簇重抽 10,000 次。未决边界把不完整配对分别按最差与最好差值计入。每个 K 对 K 基线只打一次，两侧取各自视角，不额外增加场数。",
        "关闭先验后仍使用冻结历史编码。对手先分叉的场次不能直接归因于学生改招。开发对局排除了已登记五人核心，但旧目录有近邻，没有新的纯受队，没有新对手家族。本报告不自动晋级或替换线上模型。"]
    save_text(BASE/"E3-整局验收.md","\n".join(lines)+"\n")
    write(OUT/"results.json",data)
    write(OUT/"complete.json",dict(at=now(),pin=pin,results=sha(OUT/"results.json")))
