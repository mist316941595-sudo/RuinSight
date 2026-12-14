"""Read receipts independently. Unit=roster pair. Keep exact zeros and unresolved bounds."""

import collections
import statistics
import math
from pathlib import Path
import numpy as np
import e2_batch as ctx
from lab import read, write, sha, save_text, fingerprint, now
from statistics import mean


def audit(directory, pilot=False, complete=True):
    meta = read(
        directory / ("pilot-summary.json" if pilot else "remaining-summary.json")
    )
    expected = 8 if pilot else 56
    assert len(meta["items"]) == expected
    assert meta["pin"] == fingerprint(read(directory / "screen-pin.json"))
    pin = read(directory / "bridge-pin.json")
    digest = fingerprint(pin)
    docs = {}
    for cid, h in meta["items"].items():
        path = directory / "screen" / (cid + ".json.gz")
        assert sha(path) == h
        root = read(path)
        assert root["pin"] == meta["pin"]
        docs[cid] = root
    jobs = (
        pin["protocol"]["jobs"]
        if pilot
        else [x for g in pin["protocol"]["groups"] for x in g["jobs"]]
    )
    expected_keys = {job["key"] for job in jobs}
    assert len(expected_keys) == len(jobs)
    files = {
        x.name.split(".")[0]: x for x in (directory / "branches").glob("*.json.gz")
    }
    assert not set(files) - expected_keys
    if complete:
        assert set(files) == expected_keys
    data = collections.defaultdict(dict)
    counts = collections.Counter()
    timing = collections.defaultdict(list)
    for j in jobs:
        if j["key"] not in files:
            continue
        rec = read(files[j["key"]])
        assert rec["job"] == j and rec["pin"] == digest
        cid = j["cid"]
        r = docs[cid]
        assert all(j["action"] == r["choices"][arm] for arm in j["arms"])
        counts["returned"] += 1
        if rec.get("technical"):
            counts["technical"] += 1
            continue
        assert rec["view"] == r["view"]
        bank = read(directory / "assessment" / (cid + ".json.gz"))
        assert rec["sheet"] == bank["particles"][j["w"]]["sheetSha256"]
        assert (
            rec["sheet"]
            not in r["A_sheets"] + r["propose_sheets"] + r["confirm_sheets"]
        )
        assert (
            rec["proof"]["score"] == rec["score"]
            and rec["reason"] == rec["proof"]["reason"]
        )
        assert len(rec["trace"]) == rec["proof"]["batches"]
        assert sum(map(len, rec["trace"])) == rec["proof"]["commands"]
        assert rec["trace"][0][str(r["seat"])]["command"] == j["action"]
        assert rec["trace"][0][str(1 - r["seat"])]["command"] == rec["first"]
        assert all(a["command"] in a["legal"] for t in rec["trace"] for a in t.values())
        key = cid, j["foe"], j["w"]
        for arm in j["arms"]:
            slot = (arm, j["tail"])
            assert slot not in data[key]
            data[key][slot] = rec
        if rec["score"] is None:
            counts["censored"] += 1
        else:
            assert rec["score"] in (0, 0.5, 1) and rec["reason"].startswith("official_")
            counts["official"] += 1
        timing[j["tail"]].append(rec["seconds"])
        timing[
            "disagree" if r["choices"]["P"] != r["choices"]["W"] else "agree"
        ].append(rec["seconds"])
    cells = []
    disagreements = []
    for cid, r in sorted(docs.items()):
        usable = not r.get("unavailable")
        same = usable and r["choices"]["W"] == r["choices"]["P"]
        counts["unavailable" if not usable else "equal" if same else "differ"] += 1
        if r.get("fallback") and r["fallback"] != "no_extra":
            counts["fallback"] += 1
        if usable and not same:
            w_act, p_act = r["choices"]["W"], r["choices"]["P"]
            attribution = (
                "仅 P 改招" if w_act == r["A"] else
                "仅 W 改招" if p_act == r["A"] else "双方都改招"
            )
            disagreements.append(dict(cid=cid, turn=r["turn"], A=r["A"], P=p_act, W=w_act,
                                      attribution=attribution))
        for foe in ["kakuna", "foul"]:
            for w in [0, 1]:
                q = data[cid, foe, w]
                assert (
                    len({(v["seed"], v["first"], v["sheet"]) for v in q.values()}) <= 1
                )
                c = dict(
                    cid=cid,
                    group=int(cid.split("-")[1]),
                    same=same,
                    foe=foe,
                    world=w,
                    usable=usable,
                    degraded=bool(r.get("fallback") and r["fallback"] != "no_extra"),
                )
                if len(q) == 4 and all(v["score"] is not None for v in q.values()):
                    counts["four"] += 1
                    if not same:
                        counts["diff_four"] += 1
                for tail in "AK":
                    scores = {
                        arm: q.get((arm, tail), {}).get("score") for arm in ("W", "P")
                    }
                    delta = (
                        None if None in scores.values() else scores["W"] - scores["P"]
                    )
                    if same:
                        assert delta in (None, 0)
                    c[tail] = 0 if same else delta
                    c["scores_" + tail] = scores
                c["interaction"] = (
                    None if c["A"] is None or c["K"] is None else c["A"] - c["K"]
                )
                cells.append(c)
    assert len(cells) == expected * 4
    return dict(
        time=now(),
        pilot=pilot,
        counts=dict(counts),
        seconds={k: sum(v) for k, v in timing.items()},
        jobs=len(jobs),
        cells=cells,
        disagreements=disagreements,
    )


def arm_stats(cells, arm, foe=None, exclude_fallback=False):
    valid = [
        v for v in cells if (not foe or v["foe"] == foe)
        and (not exclude_fallback or not v["degraded"])
    ]
    groups = collections.defaultdict(list)
    for r in valid:
        groups[r["group"]].append(r[arm])
    width = 2 if foe else 4
    sizes = (width, 2 * width) if exclude_fallback else (2 * width,)
    assert all(len(q) in sizes for q in groups.values())
    if not groups:
        return None
    span = 2 if arm == "interaction" else 1
    complete = {k: mean(z) for k, z in groups.items() if None not in z}
    low, high = [
        mean(mean(v if v is not None else x for v in z) for z in groups.values())
        for x in (-span, span)
    ]
    raw = [r[arm] for r in valid if r[arm] is not None]
    a = np.array(list(complete.values()))
    ci = None
    if len(a) >= 2:
        draws = np.random.default_rng(121222).choice(a, size=(10000, len(a))).mean(1)
        ci = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(
        arm=arm,
        foe=foe,
        clusters=len(groups),
        complete=len(complete),
        usable=len(raw),
        nonzero=sum(x != 0 for x in raw),
        net=sum(raw),
        complete_mean=float(a.mean()) if len(a) else None,
        complete_ci95=ci,
        bounds=[low, high],
        missing=len(valid) - len(raw),
        nonzero_roots=len({r["cid"] for r in valid if r[arm] not in (0, None)}),
        nonzero_clusters=len({r["group"] for r in valid if r[arm] not in (0, None)}),
        n_roots=len({r["cid"] for r in valid}),
    )


def metrics(cells):
    return {
        arm + ("_" + foe if foe else ""): arm_stats(cells, arm, foe)
        for arm in ("A", "K", "interaction")
        for foe in (None, "foul", "kakuna")
    }


def render(pilot, extension=None):
    from recheck_branches import replay
    checks = [replay(ctx.FIRST)]
    if extension:
        checks.append(replay(ctx.ROOT))
    for proof, batch in zip(checks, [pilot, extension]):
        assert proof["paths"] == batch["jobs"] - batch["counts"].get("technical", 0)
    body = [
        "# RuinSight 2.0　换人提名与后续策略",
        now(),
        "",
        "W 补入名单外的主动换人，P 补入同等数量、旧先验最高的命令。两者都经过独立确认。分数为 W 减 P，胜 1、平 0.5、负 0。A 为完整冻结版，K 为原版 Kakuna。",
        "",
    ]
    all_rows = {"工程先导": pilot["cells"]}
    if extension:
        all_rows.update(
            {
                "独立续批": extension["cells"],
                "全部描述性汇总": pilot["cells"] + extension["cells"],
            }
        )
    results = {k: metrics(v) for k, v in all_rows.items()}
    sensitivity = {
        label: {k: arm_stats(rows, k, exclude_fallback=True)
                for k in ("A", "K", "interaction")}
        for label, rows in all_rows.items()
    }

    def pp(x):
        return "未估计" if x is None else f"{x * 100:+.2f}"

    def bounds(q):
        return "未估计" if q is None else " 至 ".join(pp(z) for z in q)

    for name, q in results.items():
        body.extend(
            [
                "## " + name,
                "",
                "| 后续与对手 | 完整阵容簇 | 非零配对 | 净分 | 完整簇均差（百分点） | 95% 簇区间 | 未决边界 |",
                "|---|---:|---:|---:|---:|---|---|",
            ]
        )
        for k, label in [
            ("A", "A 对两对手"),
            ("A_foul", "A 对 Foul"),
            ("A_kakuna", "A 对 Kakuna"),
            ("K", "K 对两对手"),
            ("K_foul", "K 对 Foul"),
            ("K_kakuna", "K 对 Kakuna"),
            ("interaction", "交互 A−K"),
        ]:
            v = q[k]
            body.append(
                f"| {label} | {v['complete']}/{v['clusters']} | {v['nonzero']}/{v['usable']} | {v['net']:+g} | {pp(v['complete_mean'])} | {bounds(v['complete_ci95']) if name != '工程先导' else '小样本不作推断'} | {bounds(v['bounds'])} |"
            )
        body.append("")
        a = q["A"]
        body.append(f"A 接手时，共 {a['nonzero_roots']}/{a['n_roots']} 个局面出现至少一次非零得分差，分布在 {a['nonzero_clusters']} 个阵容簇中。")
        alt = sensitivity[name]["A"]
        if alt and alt["n_roots"] < a["n_roots"]:
            body.append(
                f"敏感性分析剔除被迫回到 A 的降级局面，保留 {alt['n_roots']} 个局面。"
                f"在各簇内重算均值，完整簇 {alt['complete']}/{alt['clusters']}，"
                f"A 接手时均差 {pp(alt['complete_mean'])} 个百分点，未决边界 {bounds(alt['bounds'])}。"
            )
        body.append("")
    body.extend(
        [
            "## 审核口径",
            "",
            "只在两套方法最终命令不同的局面估计改招效果。相同命令在两个后续策略中分别记配对零差，未运行的绝对胜负没有补值。已执行的分支核对配置指纹、共同首手、随机种子、命令合法性、终局回执与登记哈希。未完成或技术缺失不计和。表中非零配对按局面、配置、对手计，不能当成独立比赛。区间按完整阵容簇重抽，未决边界将缺失按极端分值代入。",
            "",
            "首批只有一个局面出现首招分歧。E2-03-1 在第 3 回合，伽勒尔呆呆王面对晶光花，P 选择喷射火焰，W 选择换入雄伟牙。四种配置与对手组合中，K 接手时 P 得 2 分、W 得 3 分，A 接手时 P 得 4 分、W 得 2 分。不能据此直接外推整局强弱。",
            "",
        ]
    )
    body.append(
        f"独立重放通过 {sum(p['paths'] for p in checks)} 条分支，"
        f"核对 {sum(p['commands'] for p in checks):,} 条指令。只复播已存指令，不重跑对手的限时选招。"
    )
    body.append("")
    for pair in [pilot, extension] if extension else [pilot]:
        body.append("### " + ("先导成本" if pair["pilot"] else "独立续批成本"))
        c = pair["counts"]
        tim = pair["seconds"]
        body.extend(
            [
                "",
                f"不同首招 {c.get('differ', 0)} 个，同首招 {c.get('equal', 0)} 个，技术缺失局面 {c.get('unavailable', 0)} 个。实际分支 {c.get('returned', 0)}/{pair['jobs']}，正式终局 {c.get('official', 0)}，截尾 {c.get('censored', 0)}，技术失败 {c.get('technical', 0)}。",
                f"分支计时累加，不含建模和部分重建。A {tim.get('A', 0) / 60:.1f} 分钟，K {tim.get('K', 0) / 60:.1f} 分钟。相同命令 {tim.get('agree', 0) / 60:.1f} 分钟。",
                "",
            ]
        )
        if pair["disagreements"]:
            body.extend([
                "下面按局面列出 W 减 P 的净分。每列最多四对，缺失不作补分。",
                "",
                "| 局面 | 回合 | 与 A 比较 | A 原招 | P 首招 | W 首招 | A 接手净分 | K 接手净分 |",
                "|---|---:|---|---|---|---|---:|---:|",
            ])
            for d in pair["disagreements"]:
                sums = []
                for tail in ("A", "K"):
                    v = [r[tail] for r in pair["cells"] if r["cid"] == d["cid"] and r[tail] is not None]
                    sums.append(f"{sum(v):+g}（{len(v)}/4）" if v else "缺失")
                body.append(
                    f"| {d['cid']} | {d['turn']} | {d['attribution']} | {d['A']} | {d['P']} | {d['W']} | {sums[0]} | {sums[1]} |"
                )
            body.append("")
    if extension:
        main = results["独立续批"]["A"]
        v = main["complete_ci95"]
        reason = "证据不足，保留 A。"
        if (
            v
            and main["missing"] == 0
            and main["nonzero_clusters"] >= 2
            and (v[0] > 0 or v[1] < 0)
        ):
            reason = (
                "W 相对 P 有正向信号，仍需在新样本单独对比 A。"
                if v[0] > 0
                else "W 相对 P 有退步信号，暂缓优先补换人的方案。"
            )
        body.extend(
            [
                "## 判断",
                "",
                reason + " 先导与续批分开列示。没有任何一项是新模型对 A 的整局胜率。",
            ]
        )
    target = "E2-续批验收" if extension else "E2-首批复核"
    write(
        ctx.ROOT / (target + ".json"),
        dict(results=results, sensitivity=sensitivity, replay=checks, pilot=pilot, extension=extension),
    )
    save_text(ctx.BASE / (target + ".md"), "\n".join(body) + "\n")
    return results


if __name__ == "__main__":
    print(render(audit(ctx.FIRST, True))["工程先导"]["A"])
