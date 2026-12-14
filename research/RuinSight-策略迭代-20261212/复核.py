"""Read-only reanalysis of two frozen experiments. The JSON report goes to stdout."""

import os
import collections
import gzip
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent
s1 = D / "搜索教师验证-20261211"
s2 = D / "候选扩展整局盲测-20261212"
inputs = {}


def read(p):
    data = p.read_bytes()
    inputs[p.relative_to(D).as_posix()] = hashlib.sha256(data).hexdigest()
    return json.loads(gzip.decompress(data) if p.suffix == ".gz" else data)


def audit_roots():
    out = []
    roots = [r for r in read(s1 / "逐局复核.json.gz") if not r.get("supplement")]
    diff = [r for r in roots if r["choices"]["A"] != r["choices"]["B"]]
    assert len(roots) == 253 and len(diff) == 36
    for r in diff:
        cid = r["id"]
        a, b = [r["choices"][arm] for arm in "AB"]
        kt = {
            (j["sheet"], j["action"]): j
            for j in read(s1 / "kakuna" / (cid + ".json.gz"))["records"]
        }
        for j in range(2):
            f = read(s1 / "foul" / (cid + f"-{j}.json.gz"))
            if f.get("technical"):
                continue
            fr = {z["action"]: z for z in f["records"]}
            if not all((f["sheet"], x) in kt and x in fr for x in (a, b)):
                continue
            ka, kb = [kt[f["sheet"], x] for x in (a, b)]
            fa, fb = [fr[x] for x in (a, b)]
            assert (
                ka["seed"] == kb["seed"] == f["seed"]
                and ka["role"] == kb["role"] == "greedy"
            )
            if any(t["score"] is None for t in (ka, kb, fa, fb)):
                continue
            us = str(r["seat"])
            other = str(1 - r["seat"])
            assert ka["trace"][0][other] == kb["trace"][0][other]
            for action, kr, fl in [(a, ka, fa), (b, kb, fb)]:
                assert kr["trace"][0][us] == fl["trace"][0][us]["command"] == action
                assert fl["trace"][0][other]["command"] == f["first"]
            same = ka["trace"][0][other] == f["first"]
            dk = kb["score"] - ka["score"]
            df = fb["score"] - fa["score"]

            def fork(tk, tf, us=us):
                for u, v in zip(tk["trace"], tf["trace"]):
                    actual = {k: d["command"] for k, d in v.items()}
                    if u != actual:
                        return (
                            "opponent"
                            if u.get(us) == actual.get(us) and set(u) == set(actual)
                            else "other"
                        )
                return "same" if len(tk["trace"]) == len(tf["trace"]) else "unequal"

            out.append(
                {
                    "id": cid,
                    "world": j,
                    "cluster": r["cluster"],
                    "same": same,
                    "dk": dk,
                    "df": df,
                    "ka": ka["score"],
                    "kb": kb["score"],
                    "fa": fa["score"],
                    "fb": fb["score"],
                    "fork_a": fork(ka, fa),
                    "fork_b": fork(kb, fb),
                }
            )
    return out


def summarize_roots(rows):
    ret = {}
    for same in [True, False, None]:
        group = [r for r in rows if same is None or r["same"] == same]
        ret[{True: "same", False: "different", None: "all"}[same]] = {
            "worlds": len(group),
            "roots": len({x["id"] for x in group}),
            "clusters": len({x["cluster"] for x in group}),
            "one_or_both_changed": sum(
                (r["ka"], r["kb"]) != (r["fa"], r["fb"]) for r in group
            ),
            "diff_effect": sum(r["dk"] != r["df"] for r in group),
            "reversed": sum(r["dk"] * r["df"] < 0 for r in group),
            "kakuna_net": sum(r["dk"] for r in group),
            "foul_net": sum(r["df"] for r in group),
            "joint": dict(collections.Counter(str((r["dk"], r["df"])) for r in group)),
            "first_divergence": dict(
                collections.Counter(r["fork_" + a] for a in "ab" for r in group)
            ),
        }
    return ret


def audit_games():
    import subprocess

    paths = sorted(s2.glob("games/*/*-?.json.gz"))
    games = [read(p) for p in paths]
    assert len(games) == 24
    data = [{k: g[k] for k in ["spec", "orders", "outcome", "rows"]} for g in games]
    sim = Path(os.environ.get("RUINSIGHT_RELEASE", D.parent / "local" / "release")) / "showdown" / "dist" / "sim"
    replay = subprocess.run(
        ["node", str(HERE / "replay.cjs"), str(sim)],
        input=json.dumps(data).encode("utf-8"),
        stdout=subprocess.PIPE,
        check=True,
    )
    result = []

    def kind(cmd):
        return (
            "switch"
            if cmd.startswith("switch")
            else "tera"
            if "terastallize" in cmd
            else "move"
        )

    for p, g, infos in zip(paths, games, json.loads(replay.stdout), strict=True):
        logs = g["decision_log"]
        spec = g["spec"]
        own = [a for a in g["rows"] if a["seat"] == spec["seat"]]
        mode = p.name.split("-")[-1][0]
        assert len(own) == len(infos)
        for j, (r, s) in enumerate(zip(own, infos)):
            x = logs[j] if mode == "B" else None
            cmd = r["command"]
            if x:
                assert (
                    cmd == x["B"]
                    and x["A"] in r["legal"]
                    and len(r["legal"]) == x["legal"]
                )
            assert cmd in r["legal"]
            s.update(
                mode=mode,
                rival=p.parent.name,
                id=spec["id"],
                idx=j,
                action=cmd,
                score=g["outcome"]["score"],
                kind=kind(cmd),
                a_kind=kind(x["A"]) if x else None,
                changed=bool(x and cmd != x["A"]),
                new=bool(x and x.get("new")),
                expanded=bool(x and x["reason"] == "expanded"),
                seconds=r["elapsed_s"],
                free=not s["forced"] and len(r["legal"]) > 1,
                can_switch=any(u.startswith("switch") for u in r["legal"]),
            )
        for j, s in enumerate(infos):
            later = [v for v in infos[j + 1 :] if v["free"]][:2]
            s.update(
                n_follow=len(later),
                another_edit=any(v["changed"] for v in later),
                first_changed=bool(later and later[0]["changed"]),
                first_switch=bool(later and later[0]["kind"] == "switch"),
                return_old=bool(any(v["target"] == s["active"] for v in later)),
                active_next=bool(later and later[0]["active"] == s["target"]),
                target_ko=bool(
                    s["target"] and later and later[0]["sidehp"][s["target"]] == 0
                ),
            )
        result += infos
    return result


def compare_pairs():
    pairs = []
    for p in sorted(s2.glob("games/*/*-B.json.gz")):
        b = read(p)
        a = read(p.with_name(p.name.replace("-B.", "-A.")))
        assert a["spec"] == b["spec"]
        seat = b["spec"]["seat"]

        def get_batches(game):
            res = collections.defaultdict(dict)
            for row in game["rows"]:
                res[row["batch"]][row["seat"]] = row["command"]
            return res

        def who(u, v, seat=seat):
            return ["same", "own", "opponent", "both"][
                int(u.get(seat) != v.get(seat))
                + 2 * int(u.get(1 - seat) != v.get(1 - seat))
            ]

        actor = who(dict(enumerate(a["orders"])), dict(enumerate(b["orders"])))
        when = "preview" if actor != "same" else None
        if actor == "same":
            aa, bb = get_batches(a), get_batches(b)
            for step in sorted(aa.keys() | bb.keys()):
                actor = who(aa[step], bb[step])
                if actor != "same":
                    when = step
                    break
        pairs.append(
            {
                "id": b["spec"]["id"],
                "rival": p.parent.name,
                "first_divergence": actor,
                "batch": when,
                "A": a["outcome"]["score"],
                "B": b["outcome"]["score"],
                "seconds_A": a["seconds"],
                "seconds_B": b["seconds"],
            }
        )
    return pairs


def summarize_games(g, pairs):
    ret = {}
    for arm in "AB":
        rows = [x for x in g if x["mode"] == arm]
        ret[arm] = {
            "decisions": len(rows),
            "mean_s": statistics.mean(x["seconds"] for x in rows),
            "median_game_s": statistics.median(p["seconds_" + arm] for p in pairs),
            "free": sum(x["free"] for x in rows),
            "voluntary_switches": sum(
                x["free"] and x["kind"] == "switch" for x in rows
            ),
            "games_by_rival": {
                r: [p[arm] for p in pairs if p["rival"] == r]
                for r in sorted({p["rival"] for p in pairs})
            },
        }
    ret["prefix"] = dict(collections.Counter(p["first_divergence"] for p in pairs))
    ret["same_outcome"] = sum(p["A"] == p["B"] for p in pairs)
    changed = [x for x in g if x["changed"]]
    assert len(changed) == 80
    ret["edits"] = {
        "total": len(changed),
        "outside_old_menu": sum(x["new"] for x in changed),
        "expanded": sum(x["expanded"] for x in g),
        "expanded_unchanged_s": sum(
            x["seconds"] for x in g if x["expanded"] and not x["changed"]
        ),
        "all_B_s": sum(x["seconds"] for x in g if x["mode"] == "B"),
        "transition": dict(
            collections.Counter(
                ("free" if x["free"] else "other")
                + " "
                + x["a_kind"]
                + " -> "
                + x["kind"]
                for x in changed
            )
        ),
        "on_B_free_states_A_would_switch": sum(
            x["mode"] == "B" and x["free"] and x["a_kind"] == "switch" for x in g
        ),
    }
    for name, part in [
        ("all_changes", changed),
        (
            "move_to_switch",
            [
                x
                for x in changed
                if x["free"] and x["kind"] == "switch" and x["a_kind"] == "move"
            ],
        ),
    ]:
        ret[name] = dict(
            count=len(part),
            followup_length=dict(collections.Counter(str(x["n_follow"]) for x in part)),
            **{
                key: sum(x[key] for x in part)
                for key in [
                    "another_edit",
                    "first_changed",
                    "first_switch",
                    "return_old",
                    "target_ko",
                ]
            },
            return_games=dict(
                collections.Counter(
                    x["rival"] + " " + x["id"] for x in part if x["return_old"]
                )
            ),
        )
    return ret


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to verify command logs.")
    phase1 = read(s1 / "汇总.json")
    phase2 = read(s2 / "汇总.json")
    roots = audit_roots()
    games = audit_games()
    pairs = compare_pairs()
    assert len(roots) == 72 and len(pairs) == 12
    assert all(read(p)["pin"] == phase2["pin"] for p in s2.glob("games/*/*-?.json.gz"))
    inputs["replay.cjs"] = hashlib.sha256(
        (HERE / "replay.cjs").read_bytes()
    ).hexdigest()
    report = {
        "notes": [
            "事后描述性复核，非新比赛。历史截尾与技术缺失均不补成和局。",
            "第一阶段仅含非补充局面，且要求 A/B 两个动作在两个实际对手程序下均有配齐的终局。不同世界不能视作独立对局。",
            "dk 与 df 为同一配置和随机种子下 B 减 A 的终局分差，k 代表 Kakuna，f 代表 Foul Play。same 指两个对手在首步选同一命令。",
            "第二阶段仅复播本轮完成的 24 局。free 排除强制换人、转场补位和只有一条合法命令的请求。changed 在 B 实际到达的状态上比较 A 和 B。",
            "another_edit 和 return_old 查看之后至多两个自由决策。return_old 指主动换回原先在场者。多次事件可以同属一局。prefix 按同批双方命令和首发判断。",
        ],
        "phase1_registered": {
            k: phase1["tables"][k]["equal"] for k in ["B-A", "D-A", "D-B"]
        },
        "paired_worlds": summarize_roots(roots),
        "whole_games": summarize_games(games, pairs),
        "matched_games": pairs,
        "world_details": roots,
        "changed_decisions": [
            {
                k: v
                for k, v in x.items()
                if k not in ("sidehp", "weather", "duration", "hp")
            }
            for x in games
            if x["changed"]
        ],
        "sources": {
            "n_files": len(inputs),
            "sha256_of_sorted_input_hashes": hashlib.sha256(
                json.dumps(inputs, sort_keys=True).encode()
            ).hexdigest(),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
