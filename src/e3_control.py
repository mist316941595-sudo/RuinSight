"""Finite two-lane development controller with a shared progress page. No scheduler."""
import sys,subprocess,traceback,ctypes,html,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from e3_design import *
import e3_report as reporting

LANES=("fast","a0","a1")


def peek(path):
    return read(path) if path.exists() else {}


def headroom():
    class Status(ctypes.Structure):
        _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[
            (k,ctypes.c_uint64) for k in ("ram","free","total","available","virtual","unused","extra")]
    try:
        m=Status()
        m.length=ctypes.sizeof(m)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                       timeout=7,creationflags=subprocess.CREATE_NO_WINDOW).decode().splitlines()[0])
        return m.free>1750*1048576 and m.available>4000*1048576 and free>2900
    except Exception:
        return False


class Ledger:
    def __init__(self,plan,pin):
        self.pin=pin
        self.all=jobs(plan)
        self.cache={}
        self.goal=Counter(j["foe"] for j,s in self.all)
        self.sizes=Counter(j["foe"]+"_"+j["arm"] for j,s in self.all)
        self.refresh()
        self.base=self.n.copy()
        self.started={}
        self.durations=Counter()

    def refresh(self):
        for j,spec in self.all:
            path=receipt(j)
            if j["id"] in self.cache or not path.is_file():
                continue
            row=read(path)
            score=reporting.inspect(row,spec,j,self.pin)
            key="technical" if row.get("technical") else {1:"win",.5:"draw",0:"loss",None:"censored"}[score]
            self.cache[j["id"]]=(j["foe"],j["arm"],key,row.get("seconds"),row.get("lane"))
        self.n=Counter()
        self.stats={k:Counter() for k in self.sizes}
        self.counts=Counter()
        for foe,arm,key,sec,lane in self.cache.values():
            self.n[foe]+=1
            self.counts[key]+=1
            self.stats[foe+"_"+arm].update([key,"returned"])

    def remain(self,foe):
        return self.goal[foe]-self.n[foe]

    def publish(self,stage,procs=(),note="",finished=False):
        self.refresh()
        lines=[now(),stage,note,
            f"Kakuna 对照    {self.n['K']}/{self.goal['K']} 场（含 32 场独立 K 对 K 基准）",
            f"冻结 A 对照    {self.n['A']}/{self.goal['A']} 场",
            f"官方终局 {sum(self.counts[k] for k in ['win','draw','loss'])}    技术缺失 {self.counts['technical']}    截尾 {self.counts['censored']}"]
        running={}
        for name in procs:
            d=peek(OUT/"state"/(name+".json"))
            running[name]=d
            lines.append("通道 "+name+"　"+"　".join(str(d.get(k,"")) for k in ("stage","job","batch","at")))
        if not finished:
            for foe in ("K","A"):
                new=self.n[foe]-self.base[foe]
                if self.remain(foe)>0 and foe in self.started and new>=(10 if foe=="K" else 4):
                    remaining=(time.monotonic()-self.started[foe])/new*self.remain(foe)
                    lines.append(f"{foe} 组按本次平均进度还需约 {remaining/3600:.1f} 小时，长局和并发变化会影响估计。")
        detail=[]
        for foe,modes in (("A",A_MODES),("K",K_MODES)):
            for arm in modes:
                title=("冻结 A" if foe=="A" else "Kakuna")+"　"+reporting.NAMES[arm]
                t=self.stats[foe+"_"+arm]
                detail.append(f"<tr><td>{title}</td><td>{t['returned']}/{self.sizes[foe+'_'+arm]}</td><td>{t['win']}/{t['draw']}/{t['loss']}</td><td>{t['technical']}/{t['censored']}</td></tr>")
        lines+=[ "中途胜负未做阵容配对，不能据此选版本。所有学生关闭搜索。", "完成后写入 E3-整局验收.md，不自动发布、开启下一代或关机。"]
        text="\n".join(s for s in lines if s)+"\n"
        write(OUT/"status.json",dict(at=now(),stage=stage,pid=os.getpid(),lanes=running,n=self.n,goal=self.goal,
              counts=self.counts,stats=self.stats,note=note,finished=finished))
        save_text(BASE/"实时进度.txt",text)
        refresh="" if finished else '<meta http-equiv="refresh" content="15">'
        page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RuinSight · E3 整局对照</title><style>body{{background:#eef4f6;color:#153748;font:16px/1.6 "Microsoft YaHei",sans-serif;margin:0}}main{{max-width:850px;background:white;border-radius:20px;padding:clamp(14px,4vw,40px);margin:3vh auto}}progress{{width:100%;accent-color:#08776c;height:15px}}strong{{float:right;color:#00776b}}h1{{font-size:clamp(22px,4vw,30px)}}section{{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf6f3;padding:15px;border-radius:12px;margin:18px 0;font-size:14px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:8px 3px;border-bottom:1px solid #cee0e0;text-align:right}}td:first-child,th:first-child{{text-align:left}}a{{color:#007063}}small{{color:#547585}}</style>
<main><small>GEN 9 OU　·　E3　·　RTX 4060</small><h1>新阵容整局对照 <strong>{len(self.cache)} / {len(self.all)}</strong></h1>
<progress value="{len(self.cache)}" max="{len(self.all)}"></progress><section>{html.escape(text)}</section>
<table><thead><tr><th>对手　我方策略</th><th>进度</th><th>胜/平/负</th><th>技术/截尾</th></tr></thead><tbody>{''.join(detail)}</tbody></table>
<p><small>运行时每 15 秒刷新。用同目录「实验控制.cmd」暂停和恢复。各组使用相同首发规则、阵容和种子。</small></p>
<a href="S0-训练验收.md">训练报告</a>　<a href="E2-续批验收.md">E2 报告</a>　<a href="实时进度.txt">文本状态</a>
{'<a href="E3-整局验收.md">整局验收</a>' if (BASE/'E3-整局验收.md').exists() else ''}</main></html>"""
        save_text(BASE/"进度.html",page)
        save_text(BASE/"E3-进度.html",page)


def spawn(lane):
    d=OUT/"logs"
    d.mkdir(parents=True,exist_ok=True)
    with (d/(lane+".log")).open("ab",buffering=0) as handle:
        p=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(SRC/"e3_play.py"),lane],
                env=env(lane),cwd=RELEASE,stdin=subprocess.DEVNULL,stdout=handle,stderr=handle,
                creationflags=subprocess.CREATE_NO_WINDOW)
    write(OUT/"state"/(lane+"-pid.json"),dict(pid=p.pid,at=now()))
    return p


def manager():
    with lock("manager") as acquired:
        if not acquired:
            return
        plan,pin=verify()
        ledger=Ledger(plan,pin)
        procs={}
        errors=[]
        started={}
        launched=set()

        def start(lane):
            launched.add(lane)
            procs[lane]=spawn(lane)
            started[lane]=time.monotonic()
            ledger.started.setdefault("K" if lane=="fast" else "A",started[lane])
            print(now(),"start",lane,procs[lane].pid,flush=True)

        try:
            while any(active(k) for k in LANES):
                ledger.publish("接续先前计算",note="等待此前通道释放。")
                time.sleep(12)
            while True:
                ledger.refresh()
                for name,p in list(procs.items()):
                    if p.poll() is None:
                        continue
                    del procs[name]
                    print(now(),"exit",name,p.returncode,flush=True)
                    if p.returncode not in (0,75):
                        errors.append(name)
                if STOP.exists() or errors:
                    if errors:
                        STOP.touch()
                    if not procs:
                        if errors:
                            raise RuntimeError("请检查通道日志 "+str(errors))
                        raise lab.Pause()
                    ledger.publish("正在暂停",procs,"停止派发新对局，保留全部已完成回执。")
                    time.sleep(5)
                    continue
                if not procs:
                    if not (ledger.remain("A") or ledger.remain("K")):
                        break
                    if ledger.remain("A") and "a0" not in launched:
                        start("a0")
                    elif ledger.remain("K") and "fast" not in launched:
                        start("fast")
                    else:
                        raise RuntimeError("仍有空缺回执，请检查日志并恢复。")
                if len(procs)==1:
                    other=next(iter(procs))
                    warmed=time.monotonic()-started[other]>30 and peek(OUT/"state"/(other+".json")).get("batch") is not None
                    if warmed and "fast" not in launched and ledger.remain("K") and headroom():
                        start("fast")
                    elif warmed and other=="a0" and not ledger.remain("K") and "a1" not in launched and ledger.remain("A")>=3 and headroom():
                        start("a1")
                ledger.publish("整局对照进行中",procs,"在内存与显存允许时使用双通道。")
                time.sleep(10)
            ledger.publish("按整对阵容复核")
            assert verify()[1]==pin
            reporting.report(plan,pin)
            ledger.publish("已完成",note="已生成 E3-整局验收.md。",finished=True)
        except lab.Pause:
            ledger.publish("已暂停",note="未完成的局按相同阵容与种子重开，已完成的局不会重跑。",finished=True)
        except BaseException as exc:
            STOP.touch()
            save_text(OUT/"failure.txt",traceback.format_exc())
            ledger.publish("需检查",procs,str(exc),True)
            raise


def ctl(cmd):
    if cmd=="manager":
        return manager()
    if cmd=="status":
        print("E3 管理器运行中" if active("manager") else "E3 管理器未运行")
        if (BASE/"实时进度.txt").exists():
            print((BASE/"实时进度.txt").read_text("utf-8-sig"))
        return
    if cmd=="pause":
        if active("manager") or any(active(k) for k in LANES):
            STOP.touch()
            print("正在安全暂停。")
        else:
            print("无正在运行的对局。")
        return
    assert cmd=="start"
    with lock("control") as ok:
        if not ok or active("manager"):
            print("已在运行。")
            return
        if (OUT/"complete.json").is_file():
            print("已完成。")
            return
        record_plan()
        STOP.unlink(missing_ok=True)
        with (OUT/"manager.log").open("ab",buffering=0) as f:
            p=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(SRC/"e3_control.py"),"manager"],
               cwd=BASE,stdin=subprocess.DEVNULL,stdout=f,stderr=f,
               creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        print("E3 队列",p.pid)


if __name__=="__main__":
    ctl(sys.argv[1])
