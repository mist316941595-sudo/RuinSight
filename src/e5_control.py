"""Local handoff. Does not restart services or change power settings."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import html
from e5_plan import *
import e5_report as report

def launch(script,args,log,worker=False):
    with (RUN/log).open('ab',buffering=0) as stream:
        proc=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(SRC/script),*args],
                    env=env() if worker else None,cwd=RELEASE if worker else BASE,
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
    print(now(),script,proc.pid,flush=True)
    return proc

class Monitor:
    def __init__(self,rec,pin):
        self.rec,self.pin=rec,pin
        self.cache={}
    def refresh(self):
        for j in self.rec['jobs']:
            k=j['id']
            p=dst('games',k)
            if k not in self.cache and p.exists():
                data=read(p)
                assert data['job']==j and data['pin']==self.pin
                self.cache[k]=report.compact(data)
    def show(self,phase,extra='',stopped=False):
        self.refresh()
        parent=read(sr.RUN/'status.json')
        parent_text=f"S₁R　公开重评 {parent['roots']}/452　整局对照 {parent['cases']}/128　{parent['phase']}"
        trial=list(self.cache.values())
        n=len(trial);total=len(self.rec['jobs'])
        h='启动后预计约 11～21 小时，长局和实际改招数会影响用时。'
        if n>=6:
            seconds=0
            for name in FOES:
                times=[v['wall'] for v in trial if v['foe']==name]
                seconds+=sum(times)/len(times)*(2*N-len(times))
            h=f'按各对手实测均速估计剩余 {seconds/3600:.1f} 小时，前几组波动较大。'
        lines=[now()+'　'+phase,parent_text,extra,
               f"正式条件 {n}/{total}　实跑轨迹 {sum(r['games'] for r in trial)}　公开复核 {sum(r['reviews'] for r in trial)}　复核不足 {sum(r['bad'] for r in trial)}　实战异常 {sum(r['tech'] for r in trial)}",
               h if not stopped else '']
        if (RUN/'worker.json').exists():
            v=read(RUN/'worker.json')
            lines.append('　'.join(str(v[key]) for key in ['at','stage','case','arm'] if key in v)+
                        (f"　第 {v['turn']} 回合" if 'turn' in v else '')+(f"　世界 {v['world']}/4" if 'world' in v else ''))
        if PAUSE.exists() and not stopped:lines.append('已请求安全暂停。')
        rows=[]
        for a in ARMS:
            cells=[report.wdl([i for i in trial if i['foe']==name],a) for name in FOES]
            labels=dict(ref='冻结版',A='A 分差 · 前二',B='B 风险 · 前二',C='C 分差 · 针对',D='D 风险 · 针对')
            rows.append('<tr><td>'+labels[a]+'</td><td>'+'</td><td>'.join(cells)+'</td></tr>')
        note='\n'.join(x for x in lines if x)+'\n'
        save_text(BASE/'E5-状态.txt',note)
        refresh='' if stopped else '<meta http-equiv="refresh" content="20">'
        more='<a href="E5-终局验收.md">验收结果</a>' if (RUN/'complete.json').exists() else ''
        page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RuinSight · E5</title><style>body{{background:#e9f0f0;color:#143443;font:16px/1.7 "Microsoft YaHei",sans-serif}}main{{max-width:880px;margin:5vh auto;padding:clamp(14px,4vw,40px);background:white;border-radius:20px}}small,a{{color:#047168}}section{{background:#eef7f3;padding:14px;white-space:pre-wrap;overflow-wrap:anywhere;border-radius:12px}}progress{{width:100%;accent-color:#077469}}table{{width:100%;border-collapse:collapse;margin:12px 0}}th,td{{text-align:right;padding:9px 3px;font-size:14px;border-bottom:1px solid #d6e4e7}}td:first-child,th:first-child{{text-align:left}}h1{{font-size:26px}}</style>
<main><small>RUINSIGHT　/　E5　/　本机 4060</small><h1>战略风险与候选招的四组对照</h1><section>{html.escape(note)}</section>
<p>前置 S₁R</p><progress max="580" value="{parent['roots']+parent['cases']}"></progress>
<p>E5　{n} / {total}</p><progress max="{total}" value="{n}"></progress>
<table><tr><th>策略</th><th>Kakuna</th><th>Foul Play</th><th>Kadabra4</th></tr>{''.join(rows)}</table>
<p>胜 / 和 / 负 / 未决。共享相同轨迹，按阵容对统计，每组至多改一次。Kadabra4 不参与内部续局。</p>
<small>运行期间每 20 秒刷新。不会自动上线、关机或启动下一轮。</small><p><a href="S1R-进度.html">S₁R 实时进度</a>　<a href="E5-同局重复复核.md">同局重复复核</a>　<a href="E5-状态.txt">文本状态</a>　{more}</p></main></html>"""
        save_text(BASE/'E5-进度.html',page)
        write(RUN/'status.json',dict(at=now(),phase=phase,pid=os.getpid(),pin=self.pin,stopped=stopped,complete=n,scheduled=total,
               parent=dict(phase=parent['phase'],roots=parent['roots'],cases=parent['cases']),details=trial))
def manager():
    with lock('manager') as ok:
        if not ok:return
        st=Monitor(*verify())
        try:
            check()
            while not ready():
                check()
                st.show('等待 S₁R 正常完成','前置任务已暂停或异常，恢复并完成后会继续等待验收。' if sr.PAUSE.exists() else '等待期间不加载模型。')
                for _ in range(10):
                    check()
                    time.sleep(2)
            check()
            rec,pin=verify()
            assert pin==st.pin
            st.refresh()
            evidence=dict(parent=sha(sr.RUN/'result.json'),pin=pin)
            if (RUN/'handoff.json').exists():assert read(RUN/'handoff.json')['checks']==evidence
            else:write(RUN/'handoff.json',dict(at=now(),checks=evidence))
            active=None
            if len(st.cache)<6*N and not busy('worker'):
                active=launch('e5_play.py',[],'worker.log',True)
            while (active is not None and active.poll() is None) or busy('worker'):
                st.show('整局配对实验进行中')
                time.sleep(15)
            check()
            st.refresh()
            if (active is not None and active.returncode) or len(st.cache)<6*N:
                raise RuntimeError('工作进程未正常结束，请检查 runs/E5-20261213/worker.log')
            st.show('逐局核验与阵容簇统计')
            report.finish()
            st.show('已完成','已生成 E5-终局验收.md。',True)
        except lab.Pause:
            st.show('已暂停','安全暂停，恢复后复用完整对局。',True)
        except BaseException as ex:
            PAUSE.touch()
            save_text(RUN/'failure.txt',traceback.format_exc())
            st.show('需检查',str(ex) or type(ex).__name__,True)
            raise

def main(cmd):
    if cmd=='manager':return manager()
    if cmd=='status':
        print('E5 本机队列运行中' if busy('manager') else 'E5 本机队列未运行')
        if (BASE/'E5-状态.txt').exists():print((BASE/'E5-状态.txt').read_text('utf-8-sig'))
        return
    if cmd=='pause':
        if busy('manager') or busy('worker'):
            PAUSE.touch()
            print('仅暂停 E5，S₁R 不受影响。')
        return
    assert cmd=='start'
    with lock('control') as ok:
        if not ok or busy('manager'):
            print('已在运行。')
            return
        if (RUN/'complete.json').exists():
            print('已完成。')
            return
        register()
        PAUSE.unlink(missing_ok=True)
        launch('e5_control.py',['manager'],'manager.log')
if __name__=='__main__':main(sys.argv[1])
