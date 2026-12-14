"""A finite, local queue. No chat callbacks, server, recurring timer or shutdown."""

import os, sys, time, subprocess, statistics, html, traceback, datetime
from pathlib import Path
import psutil
from lab import RUN, SRC, BASE, save_text, write, read, sha, now, guard, Pause

STOP = RUN / "PAUSE"


def load(p):
    try:
        return read(p)
    except (OSError, ValueError):
        return {}


def owner():
    with guard("manager") as free:
        return not free


def active(stage):
    with guard(stage) as free:
        return not free


def snapshot(label, note=""):
    source = list((RUN / "sources").glob("*.json.gz"))
    sel = list((RUN / "screen").glob("E1-*.json.gz"))
    pilot = list((RUN / "screen").glob("E2-*.json.gz"))
    branch = list((RUN / "branches").glob("*.json.gz"))
    design = load(RUN / "bridge-pin.json").get("protocol", {})
    limit = len(design.get("jobs", [])) if design else None
    rows = [
        ("开发对局与复播", len(source), 48),
        ("E1 · 五组候选筛查", len(sel), 64),
        ("E2 · 首批局面封存", len(pilot), 8),
        ("E2 · 物理续局回执", len(branch), limit),
    ]
    state = load(RUN / "state" / (label + ".json"))
    audit = load(RUN / "prefixes.json").get("audit", {})
    root = load(RUN / "fixture.json").get("first", {})
    scores = load(RUN / "bridge-summary.json") or load(RUN / "bridge-progress.json")
    lines = [
        f"RuinSight 2.0     {now()}",
        f"本机 RTX 4060    {label}    " + str(state.get("phase", "")),
    ]
    if note:
        lines.append(note)
    if STOP.exists() and label not in ("已暂停", "已结束", "需检查"):
        lines.append("已收到暂停请求，正在安全收尾。")
    if state:
        cur = "   ".join(
            str(state[k]) for k in ["current", "id", "foe", "tail"] if k in state
        )
        if "batch" in state:
            cur += f"   第 {state['batch'] + 1} 批指令"
        if cur:
            lines.append("当前  " + cur)
    for name, x, y in rows:
        lines.append(f"{name}    {x} / {y if y is not None else '待去重'}")
    if root:
        lines.append("r164 回退复核    " + root["command"])
    if audit:
        lines.append(
            f"历史 24 局已复播    新开发 {audit['decisions']} 次决策    快路径原生搜索 {audit['native_calls']} 次"
        )
    if sel:
        recs = [load(f) for f in sel]
        lines.append(
            f"筛查技术缺失 {sum(bool(x.get('unavailable')) for x in recs)}    模拟降级 {sum(bool(x.get('fallback') == 'simulation_rejected') for x in recs)}"
        )
    if scores:
        cnt = scores.get("counts", {})
        lines.append(
            f"正式结算 {cnt.get('valid', 0)}    截尾 {cnt.get('censored', 0)}    技术失败 {cnt.get('technical', 0)}    已配齐四格 {len(scores['paired'])}"
        )
    if len(sel) >= 3 and len(sel) < 64:
        times = [load(f).get("seconds", 0) for f in sel]
        minutes = sum(times) / len(times) * (64 - len(sel)) / 60
        lines.append(f"E1 按当前均速约剩 {minutes:.0f} 分钟。后续 A 续局成本另计。")
    lines += [
        "首批至多 128 条逻辑分支。两种候选相同则共用结果。回执数不等于有效比赛数。",
        "本轮到首批验收即止，不自动扩到 1,024 条。私服和冻结包不变，不关机。",
    ]
    save_text(BASE / "实时进度.txt", "\n".join(lines) + "\n")
    write(
        RUN / "status.json",
        dict(
            at=now(),
            stage=label,
            pid=os.getpid(),
            counts=rows,
            note=note,
            progress=state,
        ),
    )
    refresh = (
        ""
        if label in ("已暂停", "已结束", "需检查")
        else '<meta http-equiv="refresh" content="15">'
    )
    bars = "".join(
        f'<p>{n} <b>{x} / {y if y is not None else "待去重"}</b></p><progress max="{max(1, y or 128)}" value="{x}"></progress>'
        for n, x, y in rows
    )
    extra = "<br>".join(
        html.escape(t) for t in lines if t and not any(t.startswith(r[0]) for r in rows)
    )
    save_text(
        BASE / "进度.html",
        f"""<!doctype html><html lang=zh-CN><meta charset=utf-8>{refresh}<meta name=viewport content="width=device-width, initial-scale=1"><title>RuinSight 2.0 · {label}</title><style>body{{margin:0;background:#f2f6f7;color:#183447;font:16px/1.8 Microsoft Yahei,sans-serif}}main{{margin:5vh auto;padding:4vw;max-width:760px;background:white;border-radius:18px}}p{{margin:18px 0 3px}}b{{float:right;color:#007469}}progress{{width:100%;height:15px;accent-color:#007469}}article{{margin-top:28px;padding:16px;background:#e8f4ef;border-radius:10px;font-size:14px;overflow-wrap:anywhere}}small{{font-size:13px;color:#506475}}a{{color:#007469}}</style><main><small>GEN 9 OU · LOCAL 4060</small><h1>RuinSight 2.0　{label}</h1>{bars}<article>{extra}</article><p><small>运行时每 15 秒刷新。双击同目录的「实验控制.cmd」可暂停或恢复。<br>显示的是程序最近一次写入的时间。遇到系统重启，请打开控制菜单核对。</small></p></main></html>""",
    )


def summarize():
    logs = []
    for name in ["E1-summary", "pilot-summary", "bridge-summary"]:
        logs.append(read(RUN / (name + ".json")))
    summary, screen, pilot = logs
    records = [read(x) for x in sorted((RUN / "screen").glob("E1-*.json.gz"))]
    states = [a for a in records if not a.get("unavailable")]
    out = [
        "# 本机第一轮工程验收",
        now(),
        "",
        "## E1 候选机制",
        f"64 个登记局面，{len(states)} 个返回了可执行结果。各组未做独立终局评分，不能按改招数排名棋力。",
        "",
        "| 策略 | 实际改招 |",
        "|---|---:|",
    ]
    for name in ["P", "R", "W", "F"]:
        out.append(f"| {name} | {sum(a['choices'][name] != a['A'] for a in states)} |")
    pairs = pilot["paired"]
    cnt = pilot["counts"]
    out.extend(
        [
            "",
            f"五组提名和确认合计耗时 {summary['elapsed_s'] / 60:.1f} 分钟。W 和 P 首招有 {summary['counts'].get('WP_disagree', 0)} 处分歧。",
            "",
            "## E2 四格工程先导",
            f"8 个自然局面，4 个阵容簇。首招不同 {screen['counts'].get('WP_disagree', 0)} 处。去重后计划 {pilot['max_jobs']} 条实际分支，正式终局 {cnt.get('valid', 0)} 条，截尾 {cnt.get('censored', 0)} 条，技术问题 {cnt.get('technical', 0)} 条。另有 {len(pilot['skipped'])} 个局面未运行分支。",
            f"配齐四格 {len(pairs)} 组。每组为一个局面、一个配置和一个对手，不能作为独立阵容数。",
            f"实际 K 续局用时 {pilot['seconds'].get('K', 0) / 60:.1f} 分钟，A 续局用时 {pilot['seconds'].get('A', 0) / 60:.1f} 分钟。",
            "",
            "首批仅核验成本和归因管线，保留完整配对明细。任何缺失或零分歧均如实登记。本轮停止，不自动扩量。",
        ]
    )
    save_text(BASE / "首批验收.md", "\n".join(out) + "\n")


def stage(task, label, receipt):
    if (RUN / receipt).exists():
        return
    while active(task):
        snapshot(label, "正在接续已启动的后台进程。")
        time.sleep(8)
    if (RUN / receipt).exists():
        return
    if STOP.exists():
        raise Pause()
    snapshot(label, "正在启动本地工作进程。")
    logdir = RUN / "logs"
    logdir.mkdir(exist_ok=True)
    dest = logdir / f"{task}.log"
    with dest.open("ab", buffering=0) as out:
        p = subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", str(SRC / "launch.py"), task],
            cwd=BASE,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        write(
            RUN / "worker.json", dict(pid=p.pid, name=task, time=now(), log=str(dest))
        )
        while p.poll() is None:
            current = label
            if task == "screen" and (RUN / "E1-summary.json").exists():
                current = "pilot"
            snapshot(current)
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                pass
    if p.returncode == 75 or STOP.exists():
        raise Pause()
    if p.returncode or not (RUN / receipt).exists():
        raise RuntimeError(f"{task} 返回 {p.returncode}，详见 {dest}")


def manage():
    with guard("manager") as ok:
        if not ok:
            return
        try:
            stage("sources_v2", "E0", "prefixes.json")
            stage("screen", "E1", "pilot-summary.json")
            if (RUN / "bridge-probe.json").exists() and read(RUN / "bridge-probe.json")[
                "engine"
            ] != sha(SRC / "bridge.py"):
                raise RuntimeError("需要重新验证更新后的续局代码")
            stage("bridge_check", "validate", "bridge-probe.json")
            stage("bridge", "E2", "bridge-summary.json")
            summarize()
            snapshot("已结束", "已生成首批验收.md。程序已退出。")
        except Pause:
            snapshot("已暂停", "已保存完整回执，恢复时从未完成的工作继续。")
        except BaseException as exc:
            save_text(RUN / "failure.txt", traceback.format_exc())
            snapshot("需检查", str(exc))
            raise


def control(verb):
    if verb == "manager":
        return manage()
    if verb == "start":
        with guard("user-control") as ok:
            if not ok or owner():
                print("后台管理器已在运行。")
                return
            if (RUN / "bridge-summary.json").is_file():
                print("首批已结束，不会重复运行。")
                return
            STOP.unlink(missing_ok=True)
            snapshot("启动", "正在检查可复用的结果。")
            with (RUN / "controller.log").open("ab") as out:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-X",
                        "utf8",
                        "-u",
                        str(Path(__file__).resolve()),
                        "manager",
                    ],
                    cwd=BASE,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=out,
                    creationflags=subprocess.CREATE_NO_WINDOW
                    | subprocess.CREATE_NEW_PROCESS_GROUP,
                )
            print("已启动后台管理器", child.pid)
    elif verb == "pause":
        STOP.touch()
        print("已发出暂停请求。等当前计算安全退出后再恢复。")
    elif verb == "status":
        print("后台管理器运行中" if owner() else "后台管理器未运行")
        p = BASE / "实时进度.txt"
        if p.exists():
            print(p.read_text("utf-8-sig"))
    else:
        raise ValueError(verb)


if __name__ == "__main__":
    control(sys.argv[1])
