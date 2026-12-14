"""Post-hoc S1 attribution audit, then the pre-registered S1R outcome accounting."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from s1r_data import *
from statistics import mean


def estimate(groups):
    keep=[mean(g) for g in groups if None not in g]
    bounds=[mean(mean(v if v is not None else x for v in g) for g in groups) for x in (-1.,1.)]
    ci=None
    if len(keep)>1:
        draws=np.random.default_rng(SEED).choice(keep,(10000,len(keep))).mean(axis=1)
        ci=np.quantile(draws,[.025,.975]).tolist()
    return dict(num=len(keep),point=mean(keep) if keep else None,ci=ci,bounds=bounds)


def pp(v):
    return "未决" if v is None else f"{v*100:+.2f}"


def band(interval):
    return "未决" if interval is None else " 至 ".join(pp(v) for v in interval)


def audit_s1():
    spec,lp=s1.verify("league")
    _,sp=s1.verify("study")
    out=read(s1.ROOT/"result.json")
    assert sha(s1.ROOT/"result.json")==read(s1.ROOT/"complete.json")["result"]
    assert out["pin"]==sp and out["trained"]==sha(s1.ROOT/"trained.json")
    games={}
    scores={}
    command_count=0
    for j in spec["eval"]:
        f=s1.dst("eval",j["id"])
        assert sha(f)==out["files"][j["id"]]
        g=read(f)
        assert g["pin"]==lp and g["job"]==j and g["trained"]==out["trained"]
        o,r=g["outcome"],g["replay"]
        assert o["score"]==r["score"] and not o["fallbacks"] and o["terminal_reason"].startswith("official_")
        assert len(g["rows"])==r["commands"] and all(q["command"] in q["legal"] for q in g["rows"])
        command_count+=r["commands"]
        s=j["spec"]["seat"]
        k=(j["rival"],j["group"],s)
        scores[k+(j["arm"],)]=o["score"]
        games.setdefault(k,{})[j["arm"]]=g
    assert len(games)==64 and len(scores)==256
    counters={}
    ledger=[]
    for (foe,i,s),arms in games.items():
        ref=arms["frozen"]
        for arm,g in arms.items():
            t=counters.setdefault(foe+"_"+arm,Counter())
            assert ref["job"]["spec"]==g["job"]["spec"]
            changes=sum(x["command"]!=x["detail"]["s0"] for x in g["rows"] if x["seat"]==s and "s0" in x["detail"])
            assert changes==g["changes"]
            t["changed"]+=changes
            t["free"]+=g["free"]
            t["win" if g["outcome"]["score"] else "loss"]+=1
            if g["orders"]!=ref["orders"]:
                assert g["orders"][s]==ref["orders"][s]
                tag="foe_lead"
            else:
                tag="same"
                for x,y in zip(g["rows"],ref["rows"]):
                    assert (x["seat"],x["batch"])==(y["seat"],y["batch"])
                    if x["command"]!=y["command"]:
                        tag="own" if x["seat"]==s else "foe"
                        break
            delta=g["outcome"]["score"]-ref["outcome"]["score"]
            t[tag]+=1
            if tag=="same":
                assert delta==0 and len(g["rows"])==len(ref["rows"])
            if delta:
                t["gain" if delta>0 else "drop"]+=1
                t[tag+"_flips"]+=1
            ledger.append(dict(id=g["job"]["id"],first=tag,delta=delta,changed=changes))
    contrast=estimate([[scores["foul",i,s,"ppo"]-scores["foul",i,s,"pair"] for s in (0,1)] for i in range(16)])
    counts=Counter()
    for job in spec["league"]:
        k=job["id"]
        if not s1.dst("pairs",k).exists():
            continue
        rec=read(s1.dst("pairs",k))
        if "error" in rec:
            counts["incomplete"]+=1
            continue
        v=read(s1.dst("public",k))
        with np.load(s1.shard(k),allow_pickle=False) as x:
            a,b=v["indices"]
            log=x["old"][v["index"]]
        positive=rec["shrink"]>0
        counts["better" if positive else "tie" if not rec["shrink"] else "worse"]+=1
        if log[a]-log[b]<=1.5:
            counts["reachable"]+=1
            if positive:
                counts["reachable_better"]+=1
    lines=["# S₁ 逐场归因复核","",f"四组开发对局共 256 场，核对 {command_count:,} 条已复播的指令、原始回执与权重指纹。冻结组是 S₀ 第 6 轮。",
        "","| 对手 | 策略 | 胜 / 负 | 对当时 S₀ 改招 / 自由决策 | 我方先改 | 对手先改含首发 | 全程一致 | 相对 S₀ 转胜 / 转负 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for rival in ("foul","k"):
        for arm in s1.MODES:
            c=counters[rival+"_"+arm]
            lines.append(f"| {'Foul Play' if rival=='foul' else 'Kakuna'} | {arm} | {c['win']} / {c['loss']} | {c['changed']} / {c['free']} | {c['own']} | {c['foe']+c['foe_lead']} | {c['same']} | {c['gain']} / {c['drop']} |")
    lines+=["",f"对 Foul Play，PPO 减配对蒸馏为 {pp(contrast['point'])} 个百分点。按 16 个阵容簇重抽 10,000 次的 95% 区间为 {band(contrast['ci'])}。每项相对 S₀ 的胜负翻转都发生在对手先改变出招或首发的场次。无法据此给更新方法排出可信的棋力顺序。",
       "","改招率按各策略实际到达的局面与 S₀ 同步比较。同一阵容上的两场如已因对手出招改变而分开，后续局面可以完全不同。保留原始成绩，另用共同历史实验复核。",
       "",f"配对标签中第二招占优 {counts['better']} 个，打平 {counts['tie']} 个，落后 {counts['worse']} 个。另有 {counts['incomplete']} 个局面无法得到四套相容配置。旧修正头每招最大移动 0.75，最多改变两招间距 1.5。可跨越的局面共 {counts['reachable']} 个，其中第二招占优 {counts['reachable_better']} 个。这里的占优仅指四套采样配置的平均结果。",
       "","## 下一阶段 S₁R","",
       "保留 S₀ 和三组 S₁，重评训练集的 452 个近分局面。每场最多两个，间隔至少五回合。仅比较前两招。以四套配置下的平均终局分差为目标，拟合带正则化的成对线性回归，平分样本也参与。预测第二招高出 0.05 以上时才改招。附加一组按训练集交叉预测的改招频率随机改招，分三档先验分差校准。",
       "","32 对全新阵容各打两席、两个对手，形成 128 种条件。每种条件比较六种策略。相同信息历史共享同一次 Foul Play 决策，第一次我方改招所在的同时决策回合也使用相同的对手响应。主项为重排相对 S₀ 的等权配对差。分报两个对手、与随机改招的差以及旧三组。不同条件下合计 768 个策略评分，完全相同的轨迹只模拟一次。此为受控开发对照，无法替代独立运行原版对手的最终盲测。"]
    save_text(BASE/"S1-逐场归因复核.md","\n".join(lines)+"\n")
    write(RUN/"s1-audit.json",dict(source=sha(s1.ROOT/"result.json"),commands=command_count,contrast=contrast,counts=counts,metrics=counters,ledger=ledger))
    return counts,contrast,command_count


def finish():
    from s1r_arena import validate_pair
    plan,_=verify("data-pin")
    _,study=verify("experiment")
    frozen=sha(RUN/"frozen.json")
    scores={}
    hashes={}
    counts={}
    simulated=commands=0
    for j in plan["dev"]:
        f=dst("dev",j["id"])
        rec=read(f)
        assert rec["study"]==study and rec["frozen"]==frozen and rec["job"]==j
        hashes[j["id"]]=sha(f)
        seat=j["spec"]["seat"]
        for model,g in rec["games"].items():
            assert g["replay"]["score"]==g["outcome"]["score"]
            assert g["replay"]["commands"]==len(g["rows"])
            assert not g["outcome"]["fallbacks"] and all(q["command"] in q["legal"] for q in g["rows"])
            commands+=g["replay"]["commands"]
            simulated+=1
        for arm in ARMS:
            t=counts.setdefault(j["foe"]+"_"+arm,Counter())
            score=None
            if arm in rec["routes"]:
                g=rec["games"][rec["routes"][arm]]
                score=g["outcome"]["score"]
                if "frozen" in rec["routes"]:
                    orig=rec["games"][rec["routes"]["frozen"]]
                    if g is not orig:
                        assert validate_pair(orig,g,seat) is not None
                        t["changed_games"]+=1
                        ref=orig["outcome"]["score"]
                        if ref is not None and score is not None:
                            t["gain" if score>ref else "drop" if score<ref else "equal"]+=1
                for row in g["rows"]:
                    if row["seat"]==seat and "votes" in row["detail"]:
                        votes=row["detail"]["votes"]
                        assert votes[arm]==row["command"]
                        t["free"]+=1
                        t["changes"]+=int(votes[arm]!=votes["frozen"])
            t[{0:"loss",1:"win",.5:"draw",None:"missing"}[score]]+=1
            scores[j["group"],seat,j["foe"],arm]=score
    def compare(a,b,foes):
        def delta(i,s,f):
            x,y=scores[i,s,f,a],scores[i,s,f,b]
            return None if None in (x,y) else x-y
        return estimate([[delta(i,s,f) for f in foes for s in (0,1)] for i in range(32)])
    results={}
    lines=["# S₁R 共同历史整局验收",now(),"",f"128 种条件，共 {simulated} 条不同对局轨迹，复播 {commands:,} 条指令。同轨迹复用终局，不增加独立样本数。",
      "","| 方法 | 对 Foul 胜/平/负 | 对 K 胜/平/负 | 未决 | 改招 / 自由决策 | 转胜 / 转负 | 对 S₀ 等权差（百分点） | 95% 阵容簇区间 | 未决边界 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        stats={k:compare(a,"frozen",foes) for k,foes in (("k",["k"]),("foul",["foul"]),("both",["k","foul"]))}
        results[a]=stats
        c=counts["k_"+a]+counts["foul_"+a]
        scores_row=[f"{t['win']}/{t['draw']}/{t['loss']}" for t in (counts["foul_"+a],counts["k_"+a])]
        v=stats["both"]
        lines.append(f"| {a} | {scores_row[0]} | {scores_row[1]} | {c['missing']} | {c['changes']}/{c['free']} | {c['gain']}/{c['drop']} | {pp(v['point'])} | {band(v['ci'])} | {band(v['bounds'])} |")
    for a,b in (("rerank","sham"),("ppo","pair")):
        d=compare(a,b,["k","foul"])
        results[a+"-"+b]=d
        lines+=["",f"{a} 减 {b} 为 {pp(d['point'])} 个百分点，95% 区间为 {band(d['ci'])}。"]
    lines+=["","主项是 rerank 相对 frozen 的两对手等权差。按完整阵容簇重抽 10,000 次，截尾和技术缺失不填平局。两招都能触发时才允许重排。对手在相同历史下共享真实搜索结果，分叉后继续独立搜索。这是开发对照，不自动上线。"]
    write(RUN/"result.json",dict(at=now(),study=study,frozen=frozen,files=hashes,counts=counts,results=results,trajectories=simulated,commands=commands))
    save_text(BASE/"S1R-整局验收.md","\n".join(lines)+"\n")
    write(RUN/"complete.json",dict(at=now(),result=sha(RUN/"result.json")))
