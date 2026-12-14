"""Bounded local queue for S1R. Attach to a running labeler without spawning a second actor."""
from pathlib import Path
import sys,html
sys.path.insert(0,str(Path(__file__).resolve().parent))
from s1r_data import *
import s1r_report

WORK=("labels","fit","eval")


def register():
    p,source=verify("data-pin")
    s1.verify("league")
    s1.verify("study")
    files=[SRC/("s1r_"+k+".py") for k in ("data","fit","arena","foul","report","control")]
    files+=[RUN/"data-pin.json",arena.RESEARCH/"counterfactual/framework_foul_seat.py",
             arena.RESEARCH/"counterfactual/framework_foul_benchmark.py",BLIND/"arena.py",
             arena.HIST/"suite-v2/upstream-source.json"]
    seal("experiment",files,dict(source=source,arms=list(ARMS),primary="rerank - frozen",
        method="Antisymmetric ridge 4. Include ties. Equal game weight. Top two at gap <= 1.5 only. Take 2nd when predicted advantage > .05. Sham calibrated by 6-fold grouped-by-game OOF rates in three margin bins.",
        controls="Use the same Foul Play response on identical observation histories, including opening and the simultaneous divergence turn. Shared trajectories count once. Upstream 500ms, 4 workers. K via the original actor. No opponent id supplied to policies.",
        scoring="Equal-rival paired delta, both seats. Resample complete roster clusters 10000 times. Worst/best missing bounds. No deployment or automatic second generation."))
    return p


class Status:
    def __init__(self,plan):
        self.plan=plan
        self.roots={}
        self.trials={}

    def refresh(self):
        for t in self.plan["roots"]:
            k=t["id"]
            f=dst("pairs",k)
            if k not in self.roots and f.exists():
                r=read(f)
                self.roots[k]=(r["seconds"],int("error" in r),int(bool(r.get("shrink"))))
        for j in self.plan["dev"]:
            k=j["id"]
            f=dst("dev",k)
            if k not in self.trials and f.exists():
                r=read(f)
                outcomes={a:r["games"][v]["outcome"]["score"] for a,v in r["routes"].items()}
                self.trials[k]=(j["foe"],outcomes,len(r["games"]),r["wall"])

    def display(self,phase,extra="",stopped=False):
        self.refresh()
        states={}
        for name in WORK:
            f=RUN/"state"/(name+".json")
            if busy(name) and f.is_file():
                states[name]=read(f)
        n=len(self.roots)
        m=len(self.trials)
        bad=sum(v[1] for v in self.roots.values())
        directional=sum(v[2] for v in self.roots.values())
        actual=sum(v[2] for v in self.trials.values())
        model=RUN/"frozen.json"
        lines=[now(),phase,extra,
           f"公开配对 {n}/452    已配齐 {n-bad}    有方向 {directional}    缺失 {bad}",
           f"重排权重 {'已冻结' if model.exists() else '待训练'}    对照条件 {m}/128    不同轨迹 {actual}"]
        if n>=4 and n<452:
            hours=sum(v[0] for v in self.roots.values())*(452-n)/n/3600
            lines.append(f"按重评已用时间估算，本阶段还需 {hours:.1f} 小时。训练和整局开发赛另计。")
        if 8<=m<128:
            remaining=0.
            for foe in ("k","foul"):
                t=[v[3] for v in self.trials.values() if v[0]==foe]
                if t:
                    remaining+=sum(t)/len(t)*(64-len(t))
            lines.append(f"按不同对手实测均速，整局开发赛约余 {remaining/3600:.1f} 小时。")
        for name,st in states.items():
            lines.append(name+"    "+"    ".join(str(st[k]) for k in ("phase","case","arm","time") if k in st))
        if PAUSE.exists() and not stopped:
            lines.append("已请求暂停，等待当前分支结束。")
        lines.append("相同历史共享对手搜索。每组 128 个评分条件，重复轨迹只计算一次。无自动上线或关机。")
        body="\n".join(q for q in lines if q)+"\n"
        totals={}
        table=[]
        for arm in ARMS:
            vals=[]
            for foe in ("foul","k"):
                c=Counter({0:"负",.5:"平",1:"胜",None:"未决"}[s.get(arm)] for r,s,_,_ in self.trials.values() if r==foe)
                totals[foe+"_"+arm]=dict(c)
                vals.append(f"<td>{c['胜']} / {c['平']} / {c['负']}　({c['未决']})</td>")
            table.append("<tr><td>"+arm+"</td>"+"".join(vals)+"</tr>")
        write(RUN/"status.json",dict(at=now(),pid=os.getpid(),phase=phase,note=extra,workers=states,
              roots=n,unresolved=bad,directional=directional,frozen=model.exists(),cases=m,actual=actual,
              results=totals,stopped=stopped))
        refresh="" if stopped else '<meta http-equiv="refresh" content="15">'
        links="　".join(f'<a href="{path}">{label}</a>' for path,label in (("S1-逐场归因复核.md","S₁ 逐场归因"),("S1-整局验收.md","S₁ 原始成绩"),("S1R-整局验收.md","新对照结果"),("实时进度.txt","文本状态")) if (BASE/path).exists())
        page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RuinSight S₁R</title><style>body{{margin:0;background:#edf2f4;color:#183846;font:16px/1.65 "Microsoft YaHei",sans-serif}}main{{max-width:820px;background:white;border-radius:18px;padding:clamp(15px,4vw,35px);margin:3vh auto}}progress{{width:100%;accent-color:#02736c}}section{{white-space:pre-wrap;overflow-wrap:anywhere;padding:16px;background:#edf7f4;border-radius:12px;font-size:14px}}table{{border-collapse:collapse;width:100%;margin:18px 0}}td,th{{border-bottom:1px solid #ccdedf;font-size:14px;text-align:right;padding:6px 4px}}td:first-child,th:first-child{{text-align:left}}a{{color:#007366}}small{{color:#526d77}}h1{{margin:5px 0;font-size:26px}}</style>
<main><small>RUINSIGHT　·　S₁R　·　本机 RTX 4060</small><h1>{html.escape(phase)}</h1><p>公开局面重评　{n} / 452<progress value="{n}" max="452"></progress></p>
<p>共同历史整局对照　{m} / 128<progress value="{m}" max="128"></progress></p>
<section>{html.escape(body)}</section><table><thead><tr><th>策略</th><th>Foul Play</th><th>Kakuna</th></tr></thead><tbody>{''.join(table)}</tbody></table>
<small>胜 / 平 / 负（未决）。frozen 为 S₀，ppo、pair、joint 沿用 S₁，rerank 为重排，sham 为随机改招。运行时每 15 秒刷新。</small><p>{links}</p></main></html>"""
        save_text(BASE/"实时进度.txt",body)
        for name in ("S1R-进度.html","进度.html"):
            save_text(BASE/name,page)


def supervise():
    with lock("manager") as ok:
        if not ok:
            return
        status=Status(register())
        active=None
        try:
            for name,file,args,title in [
              ("labels","s1r_data.py",("labels",),"公开局面重评"),
              ("fit","s1r_fit.py",(),"训练两招重排模型"),
              ("eval","s1r_arena.py",(),"共同历史整局对照")]:
                def done():
                    status.refresh()
                    return {"labels":len(status.roots)==452,"fit":(RUN/"frozen.json").is_file(),
                            "eval":len(status.trials)==128}[name]
                check()
                active=None
                if not busy(name):
                    if done():
                        continue
                    active=launch(name,file,*args)
                    print(now(),"launched",name,active.pid,flush=True)
                else:
                    print(now(),"attached",name,flush=True)
                while (active is not None and active.poll() is None) or busy(name):
                    status.display(title)
                    time.sleep(12)
                check()
                if (active is not None and active.returncode!=0) or not done():
                    raise RuntimeError(f"{name} 未正常结束，检查 logs/{name}.log")
            check()
            status.display("逐场验收与归因")
            s1r_report.finish()
            status.display("已完成","已写入 S1R-整局验收.md。",True)
        except lab.Pause:
            status.display("已暂停","恢复后会核对已保存的回执。",True)
        except BaseException as ex:
            PAUSE.touch()
            save_text(RUN/"failure.txt",traceback.format_exc())
            status.display("需检查",str(ex) or type(ex).__name__,True)
            raise


def main(cmd):
    if cmd=="manager":
        return supervise()
    if cmd=="status":
        print("S₁R 队列运行中" if busy("manager") else "S₁R 队列未运行")
        if (RUN/"status.json").exists():
            print((BASE/"实时进度.txt").read_text("utf-8-sig"))
        return
    if cmd=="pause":
        if any(busy(k) for k in WORK+("manager",)):
            PAUSE.touch()
            print("已请求安全暂停。")
        return
    assert cmd=="start"
    with lock("control") as ok:
        if not ok or busy("manager"):
            print("已在运行。")
            return
        if (RUN/"complete.json").exists():
            print("已完成。")
            return
        register()
        PAUSE.unlink(missing_ok=True)
        with (RUN/"manager.log").open("ab",buffering=0) as out:
            p=subprocess.Popen([sys.executable,"-B","-u","-X","utf8",str(SRC/"s1r_control.py"),"manager"],
                cwd=BASE,stdin=subprocess.DEVNULL,stdout=out,stderr=out,
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        print("S₁R 后台队列",p.pid)


if __name__=="__main__":
    main(sys.argv[1])
