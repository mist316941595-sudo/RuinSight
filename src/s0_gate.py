"""Local E2 to S0 dependency. No trajectories or E2 labels are exported to training."""
from s0_io import ROOT, SRC, BASE, RELEASE, E2, ARMS, EPOCHS, BATCH, SEED, MANIFEST
from s0_io import read, write, sha, fingerprint, save_text, verify_gate, now
import e2_batch as b
import e2_metrics as m
from s0_split import audit as audit_rosters


def policy(metrics, cells):
    a,k,i=metrics["A"],metrics["K"],metrics["interaction"]
    def sign(v):
        ci=v["complete_ci95"]
        if not ci or v["nonzero_clusters"]<2:
            return 0
        return 1 if min(ci[0],v["bounds"][0])>0 else -1 if max(ci[1],v["bounds"][1])<0 else 0
    reversals=sum(1 for r in cells if r["interaction"] is not None and r["A"]*r["K"]<0)
    if sign(a)>0:
        decision="优先换人的提名有正向信号，仍需在新局面直接对比冻结 A。"
    elif sign(a)<0:
        decision="优先换人的提名出现负向信号，暂停扩大这类教师数据。"
    else:
        decision="未确认换人提名的稳定收益，停止扩充本批教师数据。"
    if sign(i)!=0 or (a["net"]*k["net"]<0) or (k["net"]>0 and sign(a)!=1):
        decision+="后续优先用真实出战策略重评有分歧的动作，保留纵向策略交互检验。"
        followup="paired_actual_policy"
    elif sign(a)>0:
        decision+="后续先做换人方案与 A 的直接对照。"
        followup="direct_A"
    else:
        decision+="后续先检验独立策略的整局表现。"
        followup="student_games"
    # Neither arm measures W vs A. Direct training from this development set is never authorized.
    decision+="本轮只做独立基础策略训练，不加换人奖励，不将 K 的终局差当作 A 的动作价值。"
    return dict(decision=decision,next_experiment=followup,opposite_cells=reversals,
                q_weight=0,swap_bonus=0,teacher_data=False,value_stop_gradient=True)


def plan():
    reg=read(MANIFEST)
    intake=ROOT/"intake.json.gz"
    assert reg["intake"]==sha(intake) and reg["sampler"]==sha(SRC/"s0_split.py")
    assert reg["validation"]==sha(SRC/"s0_teams.cjs") and reg["builder"]==sha(SRC/"s0_pool.py")
    audit_rosters(read(intake),reg)
    assert len(reg["pairs"])==240 and len(set(z["id"] for z in reg["pairs"]))==240
    assert all(p["stage"] in ("train","dev") and p["id"].startswith("S0-"+p["stage"]+"-") for p in reg["pairs"])
    root=next((RELEASE/"releases").rglob("neural_tree_actor.py")).parent
    sources=[SRC/name for name in (
        "s0_pool.py","s0_teams.cjs","s0_split.py","s0_gate.py","s0_features.py","s0_io.py",
        "s0_collect.py","s0_network.py","s0_train.py","s0_control.py","decision.py","lab.py","sources_v2.py")]
    sources+=[MANIFEST,intake,RELEASE/"judge.cjs",RELEASE/"replay.cjs",RELEASE/"app/player.py",
              RELEASE/"app/run.py",RELEASE/"support/score.py",RELEASE/"support/private_inputs.py",
              RELEASE/"weights/actor/actor-manifest.json",RELEASE/"weights/foundation-v2/calibrated/reference.pt",
              root/"live_neural_search.py",root/"neural_tree_actor.py",root/"framework_ab_player.py",
              b.lab.BLIND/"arena.py",E2/"bridge-pin.json",E2/"registration.json"]
    return dict(files={str(p):sha(p) for p in sources},manifest=sha(MANIFEST),
                prereg=dict(arms=list(ARMS),epochs=EPOCHS,batch=BATCH,seed=SEED,
                source="K vs K. Two disjoint S0 partitions. No stored E1 or E2 samples.",
                selection="Equal weight normal and prior-hidden dev CE. No automatic promotion.",
                gate="E2 closed and audited. Never infer W vs A or a Q label from W vs P."))


def register():
    current=plan()
    path=ROOT/"queue.json"
    if not path.exists():
        write(path,current)
    assert read(path)==current, "S0 inputs differ from the queued run"
    return current


def validate():
    assert E2==b.ROOT
    complete=read(E2/"complete.json")
    b.validate_original()
    b.verify("screen")
    assert b.verify("bridge")==complete["pin"]
    path=E2/"E2-续批验收.json"
    assert sha(path)==complete["results"]
    results=read(path)
    pilot=m.audit(b.FIRST,True)
    ext=m.audit(E2)
    for root,batch,stored,proof in zip([b.FIRST,E2],[pilot,ext],
                [results["pilot"],results["extension"]],results["replay"],strict=True):
        assert batch["counts"]==stored["counts"] and batch["cells"]==stored["cells"]
        assert batch["counts"].get("returned",0)==batch["jobs"]
        assert proof["registration"]==fingerprint(read(root/"bridge-pin.json"))
        assert proof["referee"]==sha(b.lab.TERMINAL/"particle.cjs")
        items={}
        for f in (root/"branches").glob("*.json.gz"):
            if not read(f).get("technical"):
                items[f.name]=sha(f)
        assert proof["paths"]==len(items) and proof["signature"]==fingerprint(items)
    c=ext["counts"]
    assert ext["jobs"]==c.get("differ",0)*16
    assert c.get("equal",0)+c.get("differ",0)+c.get("unavailable",0)==56
    metrics=m.metrics(ext["cells"])
    assert metrics==results["results"]["独立续批"]
    return ext,metrics,complete


def open_gate():
    record=register()
    ext,metrics,complete=validate()
    decision=policy(metrics,ext["cells"])
    gate=dict(record,receipt=complete["results"],counts=ext["counts"],
              primary=metrics["A"],secondary=metrics["K"],interaction=metrics["interaction"],**decision)
    file=ROOT/"gate.json"
    if not file.exists():
        write(file,gate)
    assert read(file)==gate
    verify_gate()
    def pp(key):
        x=metrics[key]["complete_mean"]
        return "未估计" if x is None else f"{x*100:+.2f} 个百分点"
    save_text(BASE/"E2转S0.md",
        "# E2 验收与 S₀ 训练决定\n\n"+now()+"\n\n"
        f"独立续批有 {ext['jobs']} 条已登记续局，已复核终局回执、重放签名、阵容簇统计及缺失边界。"
        f"完整簇 W 减 P 在 A 接手时为 {pp('A')}，在 K 接手时为 {pp('K')}。"
        f"两种接手结果严格反向的配对有 {decision['opposite_cells']} 个。\n\n"+
        decision["decision"]+"\n\n[完整 E2 结果](E2-续批验收.md) · [训练进度](S0-进度.html)\n")
    return gate
