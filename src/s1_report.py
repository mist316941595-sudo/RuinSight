"""Independent accounting, response pairing and fixed-cluster uncertainty."""
from s1_io import *
from e3_report import cluster,pp,interval
import numpy as np
from statistics import mean


def score_ci(values):
    # Four outcomes per team pair for the combined endpoint, two for individual opponents.
    means=[mean(x) for x in values if None not in x]
    bounds=[mean(mean(d if d is not None else sign for d in x) for x in values) for sign in (-1,1)]
    ci=None
    if len(means)>=2:
        draw=np.random.default_rng(SEED).choice(means,size=(10000,len(means))).mean(1)
        ci=np.quantile(draw,[.025,.975]).tolist()
    return dict(n=len(means),mean=mean(means) if means else None,ci=ci,bounds=bounds)


def prior_review():
    plan,pin=e3.verify()
    result=read(e3.OUT/"results.json")
    assert read(e3.OUT/"complete.json")["results"]==sha(e3.OUT/"results.json")
    points={}
    for j,s in e3.jobs(plan):
        f=e3.receipt(j)
        assert sha(f)==result["files"][j["id"]]
        g=read(f)
        assert g["job"]==j and g["spec"]==s and g["pin"]==pin
        points[j["foe"],j["arm"],j["group"],j["seat"]]=g.get("outcome",{}).get("score")
    compare={}
    lines=["# S₁ 选型与配对依据","","E3 已完成 488 份回执，其中 486 场正式结算，2 场观测不完整。关闭先验仍使用冻结历史。","","| 结构 | 开先验胜负 | 关先验胜负 | 配对差（百分点） | 95% 阵容簇区间 |",
           "|---|---:|---:|---:|---:|"]
    for mode in e3.ARMS:
        rows=[]
        for i in range(32):
            on=[points["K",mode,i,s] for s in range(2)]
            off=[points["K",mode+"_hidden",i,s] for s in range(2)]
            rows.append([x-y if None not in (x,y) else None for x,y in zip(on,off)])
        val=cluster(rows,(-1,1))
        compare[mode]=val
        cells=[]
        for k in (mode,mode+"_hidden"):
            c=result["score"]["K_"+k]["counts"]
            cells.append(f"{c.get('win',0)} / {c.get('loss',0)}")
        label={"full":"Transformer","local":"逐招网络","linear":"线性"}[mode]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {pp(val['mean'])} | {interval(val['ci'])} |")
    lines+=["","逐招网络关闭先验后缺失同一阵容对的两席。表中胜负列为全部已结算对局，配对差只使用两边都齐全的 31 对。其余两组有 32 对。区间以对阵为单位重抽。",
       "","选用第 6 轮 Transformer 并保留先验。对 Kakuna 为 33 胜 31 负，2,446 次可选决策里有 31 次偏离 Kakuna。对冻结 A 为 8 胜 16 负，Kakuna 与逐招网络各 7 胜 17 负。在对 A 的同阵容对照中，Transformer 相对 Kakuna 多赢一场，得分差 +4.17 个百分点，95% 区间 −8.33 至 +16.67。24 场中有 12 场与 Kakuna 轨迹完全一致，另有 4 场是对手先改变出招。没有证据支持替换 A。",
       "","## 下一步","",
       "固定 S₀ 主干，训练受约束的动作分数修正。PPO 只用新采样决策和正式终局，配对学习只用公开信息补全的对手配置。强制换人和唯一命令不产生策略梯度。每个动作的分数修正绝对值最多 0.75，平均 KL 不高于 0.006。价值估计仅用于减少策略梯度波动。",
       "","训练 384 场。对同代贪心 S₀ 128 场、Foul Play 128 场、Kakuna 96 场、逐招网络 32 场。提前指定其中 96 场，每场最多抽一个局面，比对两个高概率动作。每个合格局面补全 4 套相容配置，后续由 S₀ 接手，两个世界对 K，另两个对贪心 S₀。未使用真实未公开信息。候选得分差向零收缩一半，未配齐不训练。",
       "","保留无更新、只用 PPO、只用配对和联合更新四组。新阵容开发验收共 256 场，16 对阵容各打两席、两个对手、四种方法。主项为联合更新对无更新的配对差，Foul Play 与 Kakuna 等权。没有独立的纯受队留出集。此次只做下一代开发，不自动上线。"]
    save_text(BASE/"S1-选型与实验.md","\n".join(lines)+"\n")
    write(ROOT/"prior-effects.json",dict(pin=pin,comparison=compare))
    return compare


def finish():
    design,pin=verify("league")
    _,policy=verify("study")
    trained=read(ROOT/"trained.json")
    assert trained["provenance"]["study"]==policy
    for arm in MODES:
        assert sha(ROOT/"models"/(arm+".pt"))==trained["models"][arm]
    ckpt=sha(ROOT/"trained.json")
    outcomes={}
    totals={}
    hashes={}
    games={}
    for job in design["eval"]:
        f=dst("eval",job["id"])
        g=read(f)
        assert g["trained"]==ckpt and g["pin"]==pin and g["job"]==job
        hashes[job["id"]]=sha(f)
        block=job["group"],job["rival"],job["spec"]["seat"]
        key=(*block,job["arm"])
        games[key]=g
        score=None
        t=totals.setdefault(job["rival"]+"_"+job["arm"],Counter())
        if not g.get("technical"):
            score=g["outcome"]["score"]
            assert score==g["replay"]["score"] and g["replay"]["terminal"]==g["outcome"]["terminal_reason"]
            assert not g["outcome"]["fallbacks"] and len(g["rows"])==g["replay"]["commands"]
            assert all(v["command"] in v["legal"] for v in g["rows"])
            t["free"]+=g["free"]
            t["changes"]+=g["changes"]
            t["commands"]+=g["replay"]["commands"]
            t[{1:"win",.5:"draw",0:"loss",None:"cut"}[score]]+=1
        else:
            t["technical"]+=1
        outcomes[key]=score
    assert len(outcomes)==len(hashes)==256
    for (i,r,s,a),g in games.items():
        if a=="frozen" or g.get("technical"):
            continue
        ref=games[(i,r,s,"frozen")]
        if ref.get("technical"):
            continue
        assert ref["job"]["spec"]==g["job"]["spec"]
        t=totals[r+"_"+a]
        if ref["orders"]!=g["orders"]:
            t["preview_first"]+=1
        else:
            for x,y in zip(ref["rows"],g["rows"]):
                if (x["batch"],x["seat"],x["command"])!=(y["batch"],y["seat"],y["command"]):
                    t["own_first" if x["seat"]==y["seat"]==s else "other_first"]+=1
                    break
    def delta(i,r,s,a):
        x,y=outcomes[i,r,s,a],outcomes[i,r,s,"frozen"]
        return None if None in (x,y) else x-y
    result={}
    body=["# S₁ 四组整局开发验收",now(),"",
          "起点为保留先验的 Transformer 第 6 轮。四组在相同阵容、相同席位与种子下关闭搜索。主项是联合更新相对无更新的得分差。","",
          "| 方法 | 对 Kakuna 胜/平/负 | 对 Foul Play 胜/平/负 | 技术与截尾 | 完整簇 | 综合差（百分点） | 簇 95% 区间 | 未决边界 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in MODES:
        stats={}
        for name,rivals in (("k",["k"]),("foul",["foul"]),("both",["k","foul"])):
            stats[name]=score_ci([[delta(i,r,s,arm) for r in rivals for s in (0,1)] for i in range(16)])
        result[arm]=stats
        both=stats["both"]
        text=[]
        missing=0
        for rival in ("k","foul"):
            c=totals[rival+"_"+arm]
            text.append(f"{c['win']}/{c['draw']}/{c['loss']}")
            missing+=c["technical"]+c["cut"]
        body.append(f"| {arm} | {text[0]} | {text[1]} | {missing} | {both['n']}/16 | {pp(both['mean'])} | {interval(both['ci'])} | {interval(both['bounds'])} |")
    body+=["","| 方法 | 对 K 差（百分点） | 对 Foul 差（百分点） | 实际改招 / 自由决策 | 对手先分叉或首发不同 |",
           "|---|---:|---:|---:|---:|"]
    for arm,stats in result.items():
        c=totals["k_"+arm]+totals["foul_"+arm]
        body.append(f"| {arm} | {pp(stats['k']['mean'])} | {pp(stats['foul']['mean'])} | {c['changes']}/{c['free']} | {c['other_first']+c['preview_first']} |")
    body+=["","K 和 Foul 等权。两席出战，按完整阵容簇重抽 10,000 次，缺失不填和。Foul Play 使用原始计时搜索，不能把对手先分叉的个案归因于学生改招。未见的对手家族与纯受队仍需单独测试。本轮无自动晋级。"]
    write(ROOT/"result.json",dict(at=now(),pin=policy,trained=ckpt,statistics=result,totals=totals,files=hashes))
    save_text(BASE/"S1-整局验收.md","\n".join(body)+"\n")
    write(ROOT/"complete.json",dict(stamp=now(),result=sha(ROOT/"result.json")))
