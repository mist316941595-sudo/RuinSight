"""Score actual branches. Identical actions have one receipt. No pseudo-replication of public samples."""
from e5_plan import *
import numpy as np
from statistics import mean
EFFECTS={'D-A':{'D':1,'A':-1},'D-ref':{'D':1,'ref':-1},'A-ref':{'A':1,'ref':-1},
         'B-A':{'B':1,'A':-1},'C-A':{'C':1,'A':-1},'D-C':{'D':1,'C':-1},'D-B':{'D':1,'B':-1},
         'risk':{'B':.5,'D':.5,'A':-.5,'C':-.5},'proposal':{'C':.5,'D':.5,'A':-.5,'B':-.5},
         'interaction':{'D':1,'C':-1,'B':-1,'A':1}}
def compact(r):
    j=r['job']
    def result(k):
        g=r['games'].get(r['routes'][k])
        return g['outcome']['score'] if g else None
    scores={k:result(k) for k in ARMS}
    equal={k for v in r['reviews'] if 'error' not in v for k in v['triggers']}=={'risk','gap'}
    return dict(group=j['group'],id=j['id'],seat=j['seat'],foe=j['foe'],style=j['teams'][1-j['seat']]['role'],equal=equal,
                scores=scores,games=len(r['games']),routes=r['routes'],wall=r['wall'],tech=len(r['errors']),
                reviews=len(r['reviews']),bad=sum('error' in v for v in r['reviews']))
def wdl(rows,k):
    c=Counter(r['scores'][k] for r in rows)
    return '/'.join(str(c[x]) for x in (1,.5,0,None))
def contrast(rows,coef):
    clusters={}
    lo=[];hi=[]
    for r in rows:
        y=r['scores']
        value=sum(c*y[k] for k,c in coef.items() if y[k] is not None)
        absent=[c for k,c in coef.items() if y[k] is None]
        lo.append(value+sum(min(0,c) for c in absent))
        hi.append(value+sum(max(0,c) for c in absent))
        clusters.setdefault(r['group'],[]).append(None if absent else value)
    keep=[mean(v) for v in clusters.values() if None not in v]
    point=mean(keep) if keep else None
    ci=loo=None
    if len(keep)>1:
        ci=np.quantile(np.random.default_rng(SEED).choice(keep,(10000,len(keep))).mean(axis=1),[.025,.975]).tolist()
        leave=[(sum(keep)-v)/(len(keep)-1) for v in keep]
        loo=[min(leave),max(leave)]
    return dict(point=point,complete=len(keep),ci=ci,leave_one=loo,bounds=[mean(lo),mean(hi)])
def pp(v):return '未决' if v is None else f'{v*100:+.2f}'
def band(v):return '未决' if not v else ' ～ '.join(pp(x) for x in v)
def finish():
    from e5_play import options,confirm,compare,select
    rec,pin=verify()
    parent=sha(sr.RUN/'result.json')
    rows=[];files={};reviews=[];diagnostics=Counter();flags=Counter();events=[]
    for j in rec['jobs']:
        check()
        k=j['id'];s=j['seat']
        path=dst('games',k)
        r=read(path)
        assert r['pin']==pin and r['parent']==parent and r['job']==j
        files[k]=sha(path)
        mapping=options(r['reviews'])
        base=r['games'].get('ref')
        for arm,g in r['games'].items():
            confirm(g)
            if arm!='ref':compare(base,g,s,mapping[arm])
        for a,target in r['routes'].items():
            if target is not None:
                assert mapping[a]==mapping[target]
            if target:
                own=[v['detail'] for v in r['games'][target]['rows'] if v['seat']==s]
                diagnostics[a+'_repeats']+=own[-1]['repeats']
                diagnostics[a+'_actions']+=len(own)
        short=compact(r)
        rows.append(short)
        for v in r['reviews']:
            reviews.append(v)
            flags.update(v['alert']['flags'])
            if 'error' not in v:
                assert len(v['proof'])==4 and sha(dst('banks',v['key']))==v['bank']
                combined={c:[] for c in v['scores']}
                for w,h in enumerate(v['proof']):
                    f=dst('proofs',v['key']+'-'+str(w))
                    assert sha(f)==h
                    proof=read(f)
                    assert proof['source']==v['bank']
                    for z in proof['rows']:combined[z['action']].append(z['score'])
                assert combined==v['scores']
                for mode in ('plain','target'):
                    assert v['picks'][mode]==select(v['anchor'],v['ranked'],v['alert'][mode],v['scores'])
            for gate in v['triggers']:
                diagnostics[gate+'_attempt']+=1
                fallback=(v['gap']>1.5 if gate=='gap' else not v['alert']['flags'])
                diagnostics[gate+'_backstop']+=int(fallback)
                diagnostics[gate+'_valid']+=int('error' not in v)
                diagnostics[gate+'_new']+=int(bool(set(v['alert']['target'])-set(v['alert']['plain'])))
                diagnostics[gate+'_spent_slots']+=12
                for arm,mode in zip(('A','C') if gate=='gap' else ('B','D'),('plain','target')):
                    pick=v['picks'][mode]
                    diagnostics[arm+'_switch']+=int(pick!=v['anchor'])
                    diagnostics[arm+'_outside']+=int(pick!=v['anchor'] and pick not in v['alert']['plain'])
                    public_delta=None
                    if 'error' not in v:public_delta=(sum(v['scores'][pick])-sum(v['scores'][v['anchor']]))/4
                    events.append(dict(job=k,arm=arm,t=v['turn'],flags=v['alert']['flags'],forced_review=fallback,
                        original=v['anchor'],command=pick,estimated=public_delta,actual=short['scores'][arm],base=short['scores']['ref']))
    assert len(rows)==6*N
    results={}
    for name,subset in [('all',rows)]+[(f,[r for r in rows if r['foe']==f]) for f in FOES]:
        results[name]={title:contrast(subset,c) for title,c in EFFECTS.items()}
    roles={v:contrast([r for r in rows if r['style']==v],EFFECTS['D-A']) for v in sorted({i['style'] for i in rows})}
    matched=[r for r in rows if r['equal']]
    sensitivity={k:contrast(matched,c) for k,c in EFFECTS.items()} if matched else {}
    lines=['# E5 战略风险与针对性候选终局验收','',
           f'{len(rows)} 个条件，{N} 对新阵容，双方换边。独立模拟轨迹 {sum(r["games"] for r in rows)} 条。相同路径只运行一次。公开重评 {len(reviews)} 个不同局面，未取得完整续局证据 {sum(r["bad"] for r in rows)} 个。','',
           'ref 为冻结版最终动作。A 分差与原前二，B 风险与原前二，C 分差与针对候选，D 风险与针对候选。每组仅能改一次，之后由原冻结版打到终局。','',
           '| 组 | Kakuna | Foul Play | Kadabra4 | 改招 | 采用前二之外的新招 | 较冻结版得分升 / 降 |','|---|---|---|---|---:|---:|---:|']
    for arm in ARMS:
        vals=[wdl([r for r in rows if r['foe']==f],arm) for f in FOES]
        diff=[r['scores'][arm]-r['scores']['ref'] for r in rows if r['scores'][arm] is not None and r['scores']['ref'] is not None]
        lines.append('| '+' | '.join([arm,*vals,str(diagnostics[arm+'_switch']),str(diagnostics[arm+'_outside']),f'{sum(x>0 for x in diff)} / {sum(x<0 for x in diff)}'])+' |')
    lines+=['','各列为胜 / 和 / 负 / 未决。主项 D−A，另看 D−ref。下表为终局得分差，单位为百分点。完整阵容对按簇重抽 10,000 次，另列缺失分数取极值的范围。','',
            '| 对比 | 总体 | 95% 区间 | 完整簇 | 缺失上下界 | Kakuna | Foul Play | 外部 Kadabra4 |','|---|---:|---|---:|---|---:|---:|---:|']
    for k,m in results['all'].items():
        lines.append('| '+' | '.join([k,pp(m['point']),band(m['ci']),str(m['complete']),band(m['bounds']),*[pp(results[f][k]['point']) for f in FOES]])+' |')
    lines+=['','risk 为风险触发的平均贡献，proposal 为候选生成的平均贡献。interaction 为两者共同作用减去各自单独作用。仅 D−A 是主比较。','',
            'D−A 每次去掉一个完整阵容簇后为 '+band(results['all']['D-A']['leave_one'])+'。','',
            '按对手队伍机制拆分的 D−A，仅供诊断。'+'，'.join(f"{k} {pp(m['point'])}" for k,m in roles.items())+'。','']
    if matched:
        lines+=['两种触发都完成等额复核的条件有 '+str(len(matched))+' 个，D−A 为 '+pp(sensitivity['D-A']['point'])+'，风险触发贡献为 '+pp(sensitivity['risk']['point'])+'，候选生成贡献为 '+pp(sensitivity['proposal']['point'])+'。此子集受到局长及重建成功率筛选，主结论仍看全体。','']
    for name,k in [('分差','gap'),('风险','risk')]:
        lines.append(f"{name}触发共 {diagnostics[k+'_attempt']} 次，含到达第 {CAP} 回合后的兜底 {diagnostics[k+'_backstop']} 次，完整 {diagnostics[k+'_valid']} 次，提出前二之外的候选 {diagnostics[k+'_new']} 次。")
    lines+=['','两类触发均有同等预算上限，终局前没有机会触发的局按原动作计。未通过公开重评时保留原招。实战截尾和技术故障不填平局。公开模拟收益经过择优，只用于诊断，不能用来证明胜率提高。不同机制样本可能重叠，未包含独立纯受队层。','',
        '每局仅有一次干预，本轮不能证明多回合规划已经解决。保持开发对照身份，不自动晋级，不更换线上策略。']
    result=dict(pin=pin,parent=parent,files=files,summary=rows,results=results,roles=roles,equal_subset=sensitivity,diag=dict(diagnostics),flags=dict(flags),events=events,at=now())
    write(RUN/'result.json',result)
    save_text(BASE/'E5-终局验收.md','\n'.join(lines)+'\n')
    write(RUN/'complete.json',dict(at=now(),result=sha(RUN/'result.json')))
