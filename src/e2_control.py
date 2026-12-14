"""Finite local queue for the registered continuation. No server, scheduler, or external service."""

import ctypes
import html
import os
from pathlib import Path
import sys
import time
import subprocess
import traceback
import psutil
import e2_batch as b
import lab

ROOT = b.ROOT
BASE = b.BASE
STOP = ROOT / "PAUSE"


def busy(lock):
    with b.guard(lock) as free:
        return not free


def read_if(path):
    if not path.exists():
        return {}
    return b.read(path)


def state(tag):
    return read_if(ROOT / "state" / (tag + ".json"))


def count_progress():
    choices = [b.read(x) for x in sorted((ROOT / "screen").glob("E2-*.json.gz"))]
    valid = [r for r in choices if not r.get("unavailable")]
    disagree = sum(r["choices"]["P"] != r["choices"]["W"] for r in valid)
    returns = [b.read(x) for x in (ROOT / "branches").glob("*.json.gz")]
    technical = sum(r.get("technical", False) for r in returns)
    real = sum(r.get("score") is not None for r in returns)
    due = 16 * disagree
    return dict(
        screened=len(choices),
        disagree=disagree,
        same=len(valid) - disagree,
        unavailable=len(choices) - len(valid),
        degraded=sum(r.get("fallback") == "simulation_rejected" for r in valid),
        seconds=sum(r["seconds"] for r in choices),
        jobs=due,
        returned=len(returns),
        technical=technical,
        official=real,
        censored=len(returns) - technical - real,
        skipped=8 * (len(valid) - disagree),
    )


def publish(stage, note="", lanes=()):
    x = count_progress()
    finished = stage in ["已结束", "已暂停", "需检查"]
    lines = [
        f"RuinSight 2.0    {b.now()}",
        f"本机 RTX 4060    {stage}",
        note,
        "首批已完成    E1 64 / 64    E2 先导 8 / 8    56 条实际续局全部正式结算",
        f"独立续批    {x['screened']} / 56 个局面    连同先导 {8 + x['screened']} / 64",
        f"首招不同 {x['disagree']}    相同 {x['same']}    局面技术缺失 {x['unavailable']}    模拟降级 {x['degraded']}",
        f"实际续局回执 {x['returned']} / {x['jobs'] if x['screened'] == 56 else '待筛查结束'}    正式终局 {x['official']}    技术失败 {x['technical']}    截尾 {x['censored']}",
    ]
    if not finished and STOP.exists():
        lines.append("已请求安全暂停，当前分支将保存回执。")
    if stage == "候选筛查":
        s = state("remaining")
        lines.append(f"当前    {s.get('phase', '启动中')}    {s.get('current', '')}")
        if 2 <= x["screened"] < 56:
            dur = x["seconds"] / x["screened"]
            lines.append(
                f"筛查均速 {dur:.1f} 秒/局面，预计还需 {(56 - x['screened']) * dur / 60:.0f} 分钟。另计终局实验。"
            )
        lines.append(f"按已出现的分歧需要 {x['jobs']} 条续局，筛查后锁定。")
    if stage == "配对续局":
        for lane in lanes:
            s = state(lane)
            lines.append(
                "通道 "
                + lane[-1]
                + "    "
                + str(s.get("phase", "加载中"))
                + "   "
                + "   ".join(
                    str(s[k]) for k in ("id", "world", "foe", "tail", "batch") if k in s
                )
            )
        if x["returned"] >= 6:
            start = read_if(ROOT / "throughput.json")
            n = x["returned"] - start.get("base", 0)
            if n >= 6:
                lines.append(
                    "按本次运行实测粗估还需 %.1f 小时，长局会使估计波动。"
                    % (
                        (time.time() - start["time"])
                        / n
                        * (x["jobs"] - x["returned"])
                        / 3600
                    )
                )
    lines += [
        "相同命令保留配对零差，未运行的绝对胜负不填。按整组计量。",
        "本次仅完成余下的开发实验。停止后不自动开下一批、关机或修改私服。",
    ]
    lines = [s for s in lines if s]
    b.write(
        ROOT / "status.json",
        dict(
            at=b.now(), pid=os.getpid(), phase=stage, note=note, lanes=list(lanes), **x
        ),
    )
    lab.save_text(BASE / "实时进度.txt", "\n".join(lines) + "\n")
    bars = [
        ("E1 · 候选筛查", 64, 64),
        ("E2 · 首批验收", 8, 8),
        ("E2 · 独立续批筛查", x["screened"], 56),
        ("E2 · 实际续局", x["returned"], x["jobs"] if x["screened"] == 56 else None),
    ]
    textbars = "".join(
        f'<p>{k}<b>{i} / {n if n is not None else "待定"}</b></p><progress max="{max(1, n or 1)}" value="{i}"></progress>'
        for k, i, n in bars
    )
    detail = "<br>".join(html.escape(z) for z in lines)
    refresh = "" if finished else '<meta http-equiv="refresh" content="15">'
    dest = "E2-续批验收.md" if (BASE / "E2-续批验收.md").exists() else "E2-首批复核.md"
    lab.save_text(
        BASE / "进度.html",
        f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RuinSight 2.0 · {stage}</title><style>body{{color:#153847;font:16px/1.85 "Microsoft Yahei",sans-serif;background:#f2f6f8;margin:0}}
main{{max-width:800px;background:white;margin:4vh auto;padding:clamp(16px,4vw,48px);border-radius:18px}}h1{{font-size:clamp(23px,4vw,32px)}}p{{margin:13px 0 0}}b{{float:right;color:#007468}}progress{{width:100%;height:14px;accent-color:#008576}}section{{margin:20px 0;background:#ecf6f3;padding:18px;border-radius:8px;font-size:14px;overflow-wrap:anywhere}}small{{color:#536b78}}a{{color:#006d64}}</style>
<main><small>GEN 9 OU · RTX 4060 · 02</small><h1>RuinSight 2.0　{stage}</h1>{textbars}<section>{detail}</section><small>运行中每 15 秒刷新。使用同目录「实验控制.cmd」暂停或恢复。若电脑重启，请以控制菜单为准。</small><br><a href="{dest}">查看已完成的复核</a>　<a href="实时进度.txt">纯文本进度</a></main></html>""",
    )


def may_parallel():
    class M(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (t, ctypes.c_uint64)
            for t in (
                "phys",
                "free",
                "commit",
                "reserve",
                "virtual",
                "avail",
                "extended",
            )
        ]

    try:
        m = M()
        m.length = ctypes.sizeof(m)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        gpu = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            .decode()
            .splitlines()[0]
        )
        return (
            m.free > 3000 * 1048576
            and m.reserve > 5500 * 1048576
            and gpu > 3400
            and psutil.cpu_count() >= 12
        )
    except Exception:
        return False


def screen():
    while busy("remaining"):
        publish("候选筛查", "已接续独立筛查进程。")
        time.sleep(12)
    b.check()
    if (ROOT / "remaining-summary.json").exists():
        return
    p = b.launch("e2_entry.py", "screen-resume", "screen")
    while p.poll() is None:
        publish("候选筛查")
        try:
            p.wait(timeout=12)
        except subprocess.TimeoutExpired:
            pass
    b.check()
    if p.returncode or not (ROOT / "remaining-summary.json").exists():
        raise RuntimeError("筛查中止。请检查第二批 logs/screen-resume.log")


def run_games(plan):
    while busy("lane0") or busy("lane1"):
        publish("配对续局", "接续上次进程。", ("lane0", "lane1"))
        time.sleep(12)
    b.check()
    x = count_progress()
    if x["returned"] == x["jobs"]:
        return
    b.write(ROOT / "throughput.json", dict(time=time.time(), base=x["returned"]))
    procs = {"lane0": b.launch("e2_entry.py", "lane0", "lane0")}
    started = time.monotonic()
    added = False
    failed = []
    while procs:
        for k, p in list(procs.items()):
            if p.poll() is not None:
                procs.pop(k)
                if p.returncode and p.returncode != 75:
                    failed.append(k)
        if not procs:
            break
        if (
            not STOP.exists()
            and not failed
            and not added
            and time.monotonic() - started > 90
            and state("lane0").get("id")
        ):
            x = count_progress()
            if x["jobs"] - x["returned"] >= 8 and may_parallel():
                procs["lane1"] = b.launch("e2_entry.py", "lane1", "lane1")
                added = True
        publish(
            "配对续局",
            "每组由同一进程执行，两个通道不共享临时状态。"
            if len(procs) > 1
            else "按实际可用内存和剩余分组安排并发。",
            tuple(procs),
        )
        time.sleep(12)
    b.check()
    x = count_progress()
    if x["returned"] < x["jobs"]:
        raise RuntimeError(f"有未完成分支，检查续批日志 {failed}，可恢复。")


def main():
    with b.guard("manager") as ok:
        if not ok:
            return
        try:
            b.register()
            screen()
            from e2_play import seal
            from e2_metrics import audit, render

            design, pin = seal()
            publish("配对续局", "已封存 56 个局面的两种选择。")
            run_games(design)
            publish("复核", "逐条校验回执并按阵容簇汇总。")
            pilot = audit(b.FIRST, True)
            ext = audit(ROOT)
            render(pilot, ext)
            b.write(
                ROOT / "complete.json",
                dict(stamp=b.now(), pin=pin, results=b.sha(ROOT / "E2-续批验收.json")),
            )
            publish("已结束", "已写入 E2-续批验收.md。")
        except b.Pause:
            publish("已暂停", "已保存续局与断点，恢复时核对登记。")
        except BaseException as ex:
            lab.save_text(ROOT / "failure.txt", traceback.format_exc())
            publish("需检查", str(ex))
            raise


def ctl(verb):
    if verb == "manager":
        return main()
    if verb == "status":
        print("后台管理器运行中" if busy("manager") else "后台管理器未运行")
        if (BASE / "实时进度.txt").exists():
            print((BASE / "实时进度.txt").read_text("utf-8-sig"))
    elif verb == "pause":
        if busy("manager") or busy("remaining") or busy("lane0") or busy("lane1"):
            STOP.touch()
            print("已请求安全暂停。")
        else:
            print("没有进行中的任务。")
    elif verb == "start":
        with b.guard("user-control") as ok:
            if not ok or busy("manager"):
                print("已在运行。")
                return
            if (ROOT / "complete.json").exists():
                print("已完成，不重复运行。")
                return
            STOP.unlink(missing_ok=True)
            with (ROOT / "manager.log").open("ab") as f:
                p = subprocess.Popen(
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
                    stdout=f,
                    stderr=f,
                    creationflags=subprocess.CREATE_NO_WINDOW
                    | subprocess.CREATE_NEW_PROCESS_GROUP,
                )
            print("续批管理器", p.pid)
    else:
        raise ValueError(verb)


if __name__ == "__main__":
    ctl(sys.argv[1])
