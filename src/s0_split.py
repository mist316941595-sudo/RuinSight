"""Freeze a small K/K imitation intake. Validation is not a promotion test."""
from collections import Counter
import random
from s0_pool import OUT, SRC, SEED, cores, read, sha, write, fingerprint
from lab import BASE, save_text

QUOTAS = {
    "train": dict(stall=4, balance=128, offense=126, bulky_offense=126),
    "dev": dict(stall=2, balance=32, offense=31, bulky_offense=31),
}


def split(doc):
    rng = random.Random(SEED + 1)
    reserve = [t for t in doc["teams"] if not t["nearCatalog"]]
    seen = set(doc["protectedCores"])
    for t in reserve:
        seen.update(cores(t))
    result = {}
    pairs = []
    pool = [t for t in doc["teams"] if t["nearCatalog"]]
    rng.shuffle(pool)
    for part, quota in QUOTAS.items():
        result[part] = []
    for role in QUOTAS["dev"]:
        for part, quota in QUOTAS.items():
            n = quota[role]
            for t in pool:
                if t["style"] == role and cores(t).isdisjoint(seen):
                    result[part].append(t)
                    seen.update(cores(t))
                    n -= 1
                    if n == 0:
                        break
            assert n == 0, (role, n)
    for part, selected in result.items():
        rng.shuffle(selected)
        # Avoid games with both rare defense teams to increase coverage.
        for i in range(0, len(selected), 2):
            if selected[i]["style"] == selected[i+1]["style"] == "stall":
                j = next(k for k in range(len(selected)) if all(
                    selected[x]["style"] != "stall" for x in [k,k^1]))
                selected[i+1], selected[j] = selected[j], selected[i+1]
        for i in range(0, len(selected), 2):
            two = selected[i:i+2]
            pairs.append(dict(id=f"S0-{part}-{i//2:03}", stage=part, group=i//2,
                         seat=rng.randrange(2), teams=[t["id"] for t in two],
                         styles=[t["style"] for t in two], packs=[t["pack"] for t in two],
                         seed=[rng.randrange(65536) for _ in range(4)]))
    return dict(
        schema=1, seed=SEED+1, intake=sha(OUT/"intake.json.gz"),
        sampler=sha(SRC/"s0_split.py"), builder=sha(SRC/"s0_pool.py"),
        validation=sha(SRC/"s0_teams.cjs"),
        purpose="Bootstrapping only. Both sides frozen K, no native search. Do not use E1 or E2 data. No victory claim from play against K.",
        selection="One game per fresh pair. Exclude all historical catalog six and registered five-member families. Preserve all stricter unused families.",
        pairs=pairs, reserve_ids=[t["id"] for t in reserve],
    )


def audit(doc, registration):
    lookup = {t["id"]:t for t in doc["teams"]}
    used = set(doc["protectedCores"])
    groups = set()
    seen = set()
    counts = {p:Counter() for p in QUOTAS}
    for r in registration["reserve_ids"]:
        assert not lookup[r]["nearCatalog"]
        used.update(cores(lookup[r]))
    for pair in registration["pairs"]:
        assert pair["id"] not in groups and len(pair["teams"]) == 2
        groups.add(pair["id"])
        for name, pack, style in zip(pair["teams"],pair["packs"],pair["styles"],strict=True):
            t = lookup[name]
            assert t["id"] not in seen and t["pack"] == pack and t["style"] == style
            assert t["nearCatalog"] and len(set(t["base"])) == 6
            assert cores(t).isdisjoint(used)
            used.update(cores(t))
            seen.add(t["id"])
            counts[pair["stage"]][style] += 1
    assert counts == QUOTAS
    return counts


def prepare():
    data = read(OUT / "intake.json.gz")
    assert sha(SRC / "s0_teams.cjs") == data["code"]
    new = split(data)
    audit(data, new)
    target = OUT / "rosters.json"
    if not target.exists():
        write(target, new)
    assert read(target) == new
    lines = [
        "# S₀ 训练与开发阵容登记", "",
        "本登记只分配队伍。实际轨迹、监督样本和权重另行记录。", "",
        f"本机归档内共 {data['raw']:,} 份配置。过滤旧目录同六人、已登记的 {data['reserved']} 套阵容的五人核心并做 Gen 9 OU 合法性校验后，剩余 {len(data['teams']):,} 套不同阵容。按物种基础形态归并后，每套所选阵容与其余已选阵容最多共享四个物种。", "",
        "| 分区 | 受队 | 平衡 | 进攻 | 耐久进攻 | 阵容总数 | 计划对局 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for part, counts in QUOTAS.items():
        n = sum(counts.values())
        lines.append("| " + ("训练" if part == "train" else "开发验证") + " | " +
                     " | ".join(map(str, counts.values())) + f" | {n} | {n//2} |")
    lines.extend([
        "", "队型按回复手段、特性及强化招式粗分，受队很少，不能据此评判对受队的泛化。",
        "", f"旧目录共 {data['excluded']:,} 套。只有 {len(new['reserve_ids'])} 套新阵容与整个旧目录也无五人核心重合，全部保留。入选训练和开发验证的队伍在整个旧目录中都有近邻。开发验证只检验本批次内部的迁移，不是封存赛。无法核实上游 Kakuna 的全部预训练重合。",
        "", "两席计划采用冻结 K 策略采集轨迹。只使用己方视角与公开记录学习基础动作和合法性。K 的标签只用于初始化。E1、E2 的局面与评分均禁止进入训练。",
        "", f"登记文件 [rosters.json](runs/S0-20261212/rosters.json)　SHA-256 `{sha(target)}`",
    ])
    save_text(BASE/"S0-分区登记.md", "\n".join(lines)+"\n")
    print("Validated",len(new["pairs"]),"pairs,",len(new["reserve_ids"]),"untouched.",fingerprint(new))


if __name__ == "__main__":
    prepare()
