"""Run one bounded S1 generation; no external actions or further training on completion."""
from pathlib import Path
import sys,html,ctypes,time,traceback
sys.path.insert(0,str(Path(__file__).resolve().parent))
from s1_io import *
import s1_report

WORK=("league0","pairs0","pairs1","train","eval")


def enroll():
    spec,pin=verify("league")
    assert register()==pin
    files=[SRC/f for f in ("s1_io.py","s1_play.py","s1_pairs.py","s1_train.py","s1_arena.py","s1_report.py","s1_control.py")]
    engine=next((RELEASE/"releases").rglob("expert_public_particles.py")).parent
    files+=[ROOT/"league-pin.json",TERMINAL/"particle.cjs",TERMINAL/"score_io.py",
            engine/"expert_public_particles.py",engine/"public_position.py",engine/"ue_guarded_particles.cjs",
            PHASE1/"foul_worker.py",SRC/"e3_report.py"]
    seal("study",files,dict(league=pin,primary="joint-frozen",updates=list(MODES),epochs=4,
          logit_bound=.75,mean_forward_kl_cap=.006,clip=.10,paired_temperature=.35,
          public="Top two actions, 4 compatible public worlds. In each world common opening reply and RNG. S0 greedy tail. Opponents S0 and K balanced.",
          limits="At least 360 usable policy games across all four rivals; at least 12 valid public states and one nonzero label. If evidence is insufficient, halt with explicit diagnostics.",
          test="Disjoint five-member cores, 16 team pairs, 2 seats, K and historical Foul, 4 variants. No winner is deployed."))
    return spec


def headroom():
    class Mem(ctypes.Structure):
        _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[
            (key,ctypes.c_uint64) for key in ("ram","free","total","available","virtual","unused","other")]
    try:
        m=Mem()
        m.length=ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return False
        if m.free<2250*1048576 or m.available<5350*1048576:
            return False
        v=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
            timeout=6,creationflags=subprocess.CREATE_NO_WINDOW)
        return int(v.splitlines()[0])>2900
    except Exception:
        return False


def optional(path):
    return read(path) if path.is_file() else {}


class Progress:
    def __init__(self,spec):
        self.spec=spec
        self.cache={}
        self.league_ids=[j["id"] for j in spec["league"]]
        self.eval_ids=[j["id"] for j in spec["eval"]]
        self.refresh()

    def fetch(self,folder,key):
        path=dst(folder,key)
        if path not in self.cache and path.is_file():
            r=read(path)
            if folder=="pairs":
                self.cache[path]=dict(error=bool(r.get("error")),gain=bool(r.get("shrink")),wall=r.get("seconds",0))
            else:
                self.cache[path]=dict(error=bool(r.get("technical")),foe=r["job"]["rival"],arm=r["job"].get("arm"),
                    score=r.get("outcome",{}).get("score"),free=r.get("free",0),changes=r.get("changes",0),
                    public=bool(r.get("public")),wall=r.get("wall",0))
        return self.cache.get(path)

    def refresh(self):
        self.lg={i:v for i in self.league_ids if (v:=self.fetch("league",i))}
        self.roots=[i for i,v in self.lg.items() if v["public"]]
        self.pr={i:v for i in self.roots if (v:=self.fetch("pairs",i))}
        self.dev={i:v for i in self.eval_ids if (v:=self.fetch("eval",i))}

    def describe(self,phase,note="",finished=False):
        self.refresh()
        trials=self.lg.values()
        info={n:optional(ROOT/"state"/(n+".json")) for n in WORK if busy(n)}
        arms=optional(ROOT/"updates.json").get("results",{})
        lines=[now(),phase,note,
            f"新训练对局    {len(self.lg)}/384    正式终局 {sum(v['score'] is not None for v in trials)}    技术缺失 {sum(v['error'] for v in trials)}",
            f"自由采样决策    {sum(v['free'] for v in trials):,}    偏离最高概率 {sum(v['changes'] for v in trials):,}",
            f"公开配对    {len(self.pr)}/{len(self.roots)} 个已产生的局面    有方向的标签 {sum(v['gain'] for v in self.pr.values())}    缺失 {sum(v['error'] for v in self.pr.values())}",
            f"冻结候选    {len(arms)}/4    新阵容对照    {len(self.dev)}/256"]
        if len(trials)>=12 and len(trials)<384:
            avg=sum(v["wall"] for v in trials)/len(trials)
            speeds={}
            for foe in ("foul","k","s0","local"):
                samples=[v["wall"] for v in trials if v["foe"]==foe and not v["error"]]
                speeds[foe]=sum(samples)/len(samples) if samples else avg
            remaining=sum(speeds[j["rival"]] for j in self.spec["league"] if j["id"] not in self.lg)
            lines.append(f"按不同对手的实测均速，采集阶段约余 {remaining/3600:.1f} 小时。续局、训练和对照另计。")
        if len(self.dev)>=16 and len(self.dev)<256:
            remaining=sum(v["wall"] for v in self.dev.values())/len(self.dev)*(256-len(self.dev))
            lines.append(f"按当前进度，整局验收约余 {remaining/3600:.1f} 小时。")
        for n,d in info.items():
            lines.append(n+"    "+"  ".join(str(d[k]) for k in ("phase","game","foe","arm","epoch","time") if k in d))
        if not finished and STOP.exists():
            lines.append("已请求暂停，等待当前程序释放。")
        lines.append("只在独立新阵容上比较四组。训练对局不计入战绩。完成后停止，不自动发版、关机或开启 S₂。")
        lines=[z for z in lines if z]
        standings={}
        rows=[]
        for rival,label in (("k","Kakuna"),("foul","Foul Play")):
            for arm in MODES:
                c=Counter("缺失" if v["error"] else {0:"负",.5:"平",1:"胜",None:"截尾"}[v["score"]]
                          for v in self.dev.values() if v["arm"]==arm and v["foe"]==rival)
                standings[rival+"_"+arm]=dict(c)
                rows.append(f"<tr><td>{label} · {arm}</td><td>{sum(c.values())}/32</td><td>{c['胜']}/{c['平']}/{c['负']}</td><td>{c['缺失']+c['截尾']}</td></tr>")
        write(ROOT/"status.json",dict(at=now(),stage=phase,note=note,pid=os.getpid(),workers=info,
              league=len(trials),roots=len(self.roots),pairs=len(self.pr),arms=list(arms),dev=len(self.dev),stats=standings,finished=finished))
        text="\n".join(lines)+"\n"
        save_text(BASE/"实时进度.txt",text)
        refresh="" if finished else '<meta http-equiv="refresh" content="15">'
        bars="".join(f"<p>{name}<b>{v} / {n}</b></p><progress value='{v}' max='{max(1,n)}'></progress>"
             for name,v,n in [("联赛新对局",len(trials),384),("已选公开局面续局",len(self.pr),len(self.roots)),("训练对照",len(arms),4),("新阵容开发验收",len(self.dev),256)])
        links="　".join(f'<a href="{name}">{label}</a>' for name,label in (("S1-选型与实验.md","选型依据"),("E3-整局验收.md","E3 原始结果"),("S1-整局验收.md","S₁ 验收"),("实时进度.txt","文本状态")) if (BASE/name).exists())
        page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RuinSight · S₁</title><style>body{{background:#edf3f5;color:#163945;font:16px/1.6 "Microsoft YaHei",sans-serif;margin:0}}main{{max-width:840px;background:white;border-radius:18px;padding:clamp(14px,4vw,36px);margin:2vh auto}}progress{{width:100%;accent-color:#01766a;height:15px}}b{{float:right;color:#00776b}}h1{{font-size:clamp(22px,4vw,30px);margin:4px 0}}section{{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf6f3;padding:14px;border-radius:12px;margin:16px 0;font-size:14px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:7px 3px;border-bottom:1px solid #cee0e0;text-align:right}}td:first-child,th:first-child{{text-align:left}}a{{color:#007063}}p{{margin:8px 0 0}}small{{color:#52717f}}</style>
<main><small>RUINSIGHT　·　S₁　·　RTX 4060</small><h1>{html.escape(phase)}</h1>{bars}<section>{html.escape(text)}</section>
<table><thead><tr><th>对手 · 更新方法</th><th>进度</th><th>胜/平/负</th><th>未决</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p><small>frozen 沿用 S₀，ppo 只做强化，pair 只做配对学习，joint 合用。运行时每 15 秒刷新。</small></p><p>{links}</p></main></html>"""
        save_text(BASE/"S1-进度.html",page)
        save_text(BASE/"进度.html",page)


def manage():
    with lock("manager") as ok:
        if not ok:
            return
        p=Progress(enroll())
        workers={}
        launched=set()
        def start(name,file,*args):
            check()
            workers[name]=spawn(name,file,*args)
            launched.add(name)
            print(now(),"started",name,workers[name].pid,flush=True)
        def poll():
            check()
            for name,proc in list(workers.items()):
                code=proc.poll()
                if code is None:
                    continue
                del workers[name]
                if code==75:
                    raise lab.Pause()
                if code:
                    raise RuntimeError(f"通道 {name} 失败，检查 logs/{name}.log")
        def one(name,script,title,end):
            check()
            if (ROOT/end).exists():
                return
            if not busy(name):
                start(name,script)
            while name in workers or busy(name):
                p.describe(title)
                time.sleep(8)
                poll()
        try:
            # An already running collector holds the same OS lock. Attach to it without a second model.
            if len(p.lg)<384 and not busy("league0"):
                start("league0","s1_play.py","league0")
            else:
                launched.add("league0")
            while True:
                poll()
                p.refresh()
                collecting=busy("league0") or "league0" in workers
                if not collecting and len(p.lg)<384:
                    raise RuntimeError("采集未齐，请查 league0.log")
                backlog=len(p.roots)-len(p.pr)
                if not collecting and not backlog and not any(busy(n) or n in workers for n in ("pairs0","pairs1")):
                    break
                if backlog>0 and "pairs0" not in launched and not busy("pairs0") and (
                   not collecting or (backlog>=6 and headroom())):
                    start("pairs0","s1_pairs.py","pairs0")
                if not collecting and backlog>=8 and busy("pairs0") and "pairs1" not in launched and not busy("pairs1"):
                    s=optional(ROOT/"state"/"pairs0.json")
                    if s.get("game") and headroom():
                        start("pairs1","s1_pairs.py","pairs1","--reverse")
                if not collecting and backlog and "pairs0" in launched and not any(
                        busy(n) or n in workers for n in ("pairs0","pairs1")):
                    raise RuntimeError("未完成所有合格配对，请查 pairs0.log")
                p.describe("S₁ 联赛采集" if collecting else "S₁ 公开信念续局","内存允许时重叠采集和配对。最多有 96 个候选局面。")
                time.sleep(15)
            check()
            assert len(p.lg)==384 and len(p.pr)==len(p.roots)
            one("train","s1_train.py","S₁ 训练与约束校验","trained.json")
            assert (ROOT/"trained.json").exists()
            one("eval","s1_arena.py","S₁ 整局配对验收","complete.json")
            check()
            p.describe("核验配对与统计")
            s1_report.finish()
            p.describe("已完成","已写入 S1-整局验收.md。",True)
        except lab.Pause:
            while any(busy(n) for n in WORK):
                p.describe("正在安全暂停")
                time.sleep(5)
            p.describe("已暂停","恢复时只重跑没有回执的对局、分支或未完成的训练批次。",True)
        except BaseException as exc:
            STOP.touch()
            save_text(ROOT/"failure.txt",traceback.format_exc())
            p.describe("需检查",str(exc) or type(exc).__name__,True)
            raise


def ctl(cmd):
    if cmd=="manager":
        return manage()
    if cmd=="status":
        print("S₁ 队列运行中" if busy("manager") else "S₁ 队列未运行")
        f=BASE/"实时进度.txt"
        if f.is_file():
            print(f.read_text("utf-8-sig"))
        return
    if cmd=="pause":
        if busy("manager") or any(busy(n) for n in WORK):
            STOP.touch()
            print("已请求安全暂停。")
        return
    assert cmd=="start"
    with lock("control") as ok:
        if not ok or busy("manager"):
            print("已在运行。")
            return
        if (ROOT/"complete.json").exists():
            print("已完成，不重复运行。")
            return
        enroll()
        STOP.unlink(missing_ok=True)
        with (ROOT/"manager.log").open("ab",buffering=0) as f:
            proc=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(SRC/"s1_control.py"),"manager"],
                    cwd=BASE,stdout=f,stderr=f,stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
            print("S₁ 队列",proc.pid)


if __name__=="__main__":
    ctl(sys.argv[1])
