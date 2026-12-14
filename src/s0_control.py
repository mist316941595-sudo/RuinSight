"""One finite local dependency: E2 verification, independent intake, matched training, stop."""
import sys
import subprocess
import html
import time
import traceback
from s0_io import *
import e2_control as previous
from s0_gate import register, open_gate


def optional(path):
    return read(path) if path.is_file() else {}


def confirmed():
    if not (ROOT/"trained.json").exists():
        return False
    done=read(ROOT/"trained.json")
    assert done["gate"]==verify_gate() and done["dataset"]==sha(ROOT/"dataset.json")
    assert done["comparison"]==sha(ROOT/"comparison.json")
    results=read(ROOT/"comparison.json")
    assert set(results)==set(ARMS)
    for arm,row in results.items():
        assert row["epochs"]==EPOCHS and row["selected"]==sha(ROOT/"models"/arm/"selected.pt")
    return True


def publish(stage,note="",finished=False):
    e=optional(E2/"status.json")
    w=optional(ROOT/"worker.json")
    games=sum(1 for p in (ROOT/"games").glob("*/*.json.gz"))
    epochs={a:len(optional(ROOT/"models"/a/"history.json")) for a in ARMS}
    lines=[now(),stage,note,
           f"E2 独立续批    {e.get('returned',0)}/{e.get('jobs',128)} 条   正式终局 {e.get('official',0)}   技术失败 {e.get('technical',0)}   截尾 {e.get('censored',0)}",
           f"S₀ 采集回执    {games}/240 场    训练 192 场，开发验证 48 场",
           "S₀ 训练轮次    "+ "    ".join(f"{a} {n}/{EPOCHS}" for a,n in epochs.items())]
    if stage=="等待 E2 验收":
        lines+=["E2 正在占用计算资源。通过回执、重放和统计核对后，自动采集 K 对 K 轨迹并训练。"]
    if w and not finished:
        lines.append("当前    "+"  ".join(str(w[k]) for k in ("phase","current","arm","epoch","at") if k in w))
        if w.get("decisions"):
            lines.append(f"已采集 {w['decisions']} 次决策，技术失败 {w.get('errors',0)} 场。")
    if (ROOT/"gate.json").exists():
        lines.append(read(ROOT/"gate.json")["decision"])
    if STOP.exists() and not finished:
        lines.append("请求已收到，等待安全暂停。")
    lines+=["训练与开发验证单独分区。模型不自动上线，不关机，不启动下一代。"]
    lines=[z for z in lines if z]
    plain="\n".join(lines)+"\n"
    save_text(BASE/"S0-状态.txt",plain)
    write(ROOT/"status.json",dict(stamp=now(),pid=os.getpid(),stage=stage,note=note,e2=e.get("returned"),games=games,epochs=epochs,finished=finished))
    bars=[("E2 独立续局",e.get("returned",0),e.get("jobs",128)),("S₀ 采集回执",games,240),("S₀ 三组训练",sum(epochs.values()),EPOCHS*len(ARMS))]
    controls="".join(f"<p>{k}<strong>{i} / {n}</strong></p><progress max='{max(1,n)}' value='{i}'></progress>" for k,i,n in bars)
    links="　".join(f"<a href='{name}'>{text}</a>" for name,text in (
        ("E2-首批复核.md","先导复核"),("E2-续批验收.md","E2 结果"),("E2转S0.md","训练决定"),
        ("S0-分区登记.md","数据分区"),("S0-训练验收.md","训练结果"),("S0-状态.txt","纯文本")) if (BASE/name).exists())
    refresh="" if finished else '<meta http-equiv="refresh" content="15">'
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RuinSight 2.0 · {stage}</title><style>
body{{background:#f2f7f9;color:#143342;font:16px/1.75 "Microsoft YaHei",sans-serif;margin:0}}
main{{max-width:810px;margin:4vh auto;background:white;padding:clamp(16px,4vw,46px);border-radius:18px}}
h1{{font-size:clamp(23px,4vw,32px)}}strong{{float:right;color:#007464}}
progress{{width:100%;accent-color:#007464;height:15px}}p{{margin-bottom:0}}a{{color:#06685c}}
section{{margin:24px 0;background:#eff6f4;padding:18px;border-radius:10px;white-space:pre-wrap;font-size:14px;overflow-wrap:anywhere}}
</style><main><small>GEN 9 OU　·　RTX 4060　·　E2 → S₀</small>
<h1>{html.escape(stage)}</h1>{controls}<section>{html.escape(plain)}</section>
<small>运行中每 15 秒自动刷新。使用「实验控制.cmd」暂停或恢复。</small><br>{links}</main></html>"""
    save_text(BASE/"S0-进度.html",page)
    if (E2/"complete.json").exists() and not previous.busy("manager"):
        save_text(BASE/"进度.html",page)
        save_text(BASE/"实时进度.txt",plain)


def wait_e2():
    idle=0
    while True:
        check()
        if (E2/"PAUSE").exists():
            raise Paused()
        if previous.busy("manager") or previous.busy("lane0") or previous.busy("lane1"):
            idle=0
        elif (E2/"complete.json").exists():
            return
        else:
            idle+=1
            if idle>=3:
                raise RuntimeError("E2 已中断且没有完整验收，未启动 S₀。请检查 E2 日志。")
        publish("等待 E2 验收")
        time.sleep(15)


def launch(kind,phase):
    check()
    log=ROOT/"logs"/(kind+".log")
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("ab",buffering=0) as fd:
        proc=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(SRC/("s0_"+kind+".py"))],
                  cwd=RELEASE,env=worker_env("S0-"+kind),stdin=subprocess.DEVNULL,
                  stdout=fd,stderr=fd,creationflags=subprocess.CREATE_NO_WINDOW)
        write(ROOT/(kind+"-pid.json"),dict(pid=proc.pid,at=now()))
        while proc.poll() is None:
            publish(phase)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode==75:
            raise Paused()
        if proc.returncode:
            raise RuntimeError("子进程失败，见 "+str(log))
    check()


def manager():
    with guard("manager") as ok:
        if not ok:
            return
        try:
            register()
            wait_e2()
            publish("核验 E2 回执及统计")
            gate=open_gate()
            print(now(),"E2 validated",gate["receipt"],gate["decision"],flush=True)
            while busy("collect") or busy("train"):
                check()
                publish("接续已有计算进程")
                time.sleep(10)
            if not (ROOT/"dataset.json").exists():
                launch("collect","S₀ 采集与复播")
            assert read(ROOT/"dataset.json")["pin"]==verify_gate()
            if not confirmed():
                launch("train","S₀ 训练与开发验证")
            assert confirmed()
            publish("已完成","训练报告已写入 S0-训练验收.md。",True)
        except Paused:
            publish("已暂停","保留已完成的对局与训练轮次。",True)
        except BaseException as exc:
            save_text(ROOT/"failure.txt",traceback.format_exc())
            publish("需检查",str(exc) or type(exc).__name__,True)
            raise


def ctl(verb):
    if verb=="manager":
        return manager()
    if verb=="status":
        print("S₀ 后台队列运行中" if busy() else "S₀ 队列未运行")
        if (BASE/"S0-状态.txt").exists():
            print((BASE/"S0-状态.txt").read_text("utf-8-sig"))
        if not (E2/"complete.json").exists():
            previous.ctl("status")
        return
    if verb=="pause":
        if busy() or busy("collect") or busy("train"):
            STOP.touch()
        if not (E2/"complete.json").exists():
            previous.ctl("pause")
        print("已请求安全暂停。")
        return
    if verb in ("arm","start"):
        with guard("control") as ok:
            if not ok or busy():
                print("队列已在运行。")
                return
            if confirmed():
                print("S₀ 已完成，不重复运行。")
                return
            if not (E2/"complete.json").exists() and not previous.busy("manager"):
                if verb=="arm":
                    raise RuntimeError("E2 未运行，不能排队")
                previous.ctl("start")
            STOP.unlink(missing_ok=True)
            register()
            with (ROOT/"manager.log").open("ab",buffering=0) as f:
                proc=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(SRC/"s0_control.py"),"manager"],
                     cwd=BASE,stdout=f,stderr=f,stdin=subprocess.DEVNULL,
                     creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
                print("S₀ 队列",proc.pid)
        return
    raise ValueError(verb)


if __name__=="__main__":
    ctl(sys.argv[1])
