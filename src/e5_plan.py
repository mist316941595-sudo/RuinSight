"""Finite pre-registered 2x2. S1R must finish before either inference or trial execution."""
import sys,os,random,time,json,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
from contextlib import contextmanager,ExitStack
import lab,s1r_data as sr
from lab import BASE,SRC,RELEASE,TERMINAL,BLIND,read,write,now,sha,save_text,arena,fingerprint
from e5_memory import HAZ,HEAL,SETUP,PIVOT,STOP,CLEAR,species
RUN=BASE/'runs/E5-20261213'
PAUSE=RUN/'PAUSE'
SEED=12131952
N=20
FOES=('k','foul','kadabra4')
ARMS=('ref','A','B','C','D')
PIN=RUN/'registration.json'
DEX=RUN/'dex.json.gz'
EXCLUDE=RUN/'exclusions.json'
CAP=24
@contextmanager
def scope():
    old=lab.RUN
    lab.RUN=RUN
    try:yield
    finally:lab.RUN=old
@contextmanager
def lock(k):
    with scope(),lab.guard(k) as acquired:yield acquired
def busy(k):
    with lock(k) as free:return not free
def dst(kind,k):
    return RUN/kind/(k+'.json.gz')
def check():
    if PAUSE.exists():raise lab.Pause()
def tick(stage,**kw):
    write(RUN/'worker.json',dict(at=now(),pid=os.getpid(),stage=stage,**kw))
def env():
    with scope():e=lab.environment('e5')
    e.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',PYTHONHASHSEED='12131952',PYTHONIOENCODING='utf-8',
             CUBLAS_WORKSPACE_CONFIG=':4096:8',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    return e

def dex():
    js="""const {Dex} = require(process.env.SHOWDOWN_SIM)
    const out={chart:{},moves:{},species:{}}
    for (const t of Dex.types.all()) {
      out.chart[t.name]=Object.fromEntries(Object.entries(t.damageTaken).map(([k,v])=>[k,[1,2,0.5,0][v]]))
    }
    for (const m of Dex.moves.all()) out.moves[m.id]=[m.type,m.category,m.basePower,m.priority]
    for (const m of Dex.species.all()) out.species[m.id]=m.types
    process.stdout.write(JSON.stringify(out))"""
    x=json.loads(subprocess.check_output(['node','-e',js],env=env(),cwd=RELEASE))
    assert x['chart']['Ghost']['Normal']==0 and x['moves']['rapidspin'][0]=='Normal'
    return x

def roles(t):
    mons=[m.split('|') for m in t['pack'].split(']')]
    moves=[set(m[4].lower().split(',')) for m in mons]
    def n(keys):return sum(bool(x.intersection(keys)) for x in moves)
    abilities=[m[3].lower() for m in mons]
    sustain=n(HEAL)+sum(a in ('regenerator','poisonheal','unaware') for a in abilities)
    return dict(sustain=sustain,setup=n(SETUP),pivot=n(PIVOT),field=n(HAZ)+n(CLEAR),
                tempo=n({'stickyweb','reflect','auroraveil','lightscreen','tailwind','trickroom'})+
                sum(a in ('drizzle','drought','sandstream','snowwarning') for a in abilities))
def schedule():
    s=sr.s1
    pool=read(s.e3.TRAIN/'intake.json.gz')
    prev=read(s.e3.TRAIN/'rosters.json')
    known={t['id']:t for t in pool['teams']}
    avoid={t for j in prev['pairs'] for t in j['teams']}|set(prev['reserve_ids'])
    avoid.update(t for j in s.e3.verify()[0]['blocks'] for t in j['rosters'])
    avoid.update(t for j in s.verify('league')[0]['eval']+sr.verify('data-pin')[0]['dev'] for t in j['teams'])
    used=set(pool['protectedCores'])
    for k in avoid:used.update(s.cores(known[k]))
    for row in read(EXCLUDE):
        used.update(s.cores(dict(base=[species(x.split('-')[0]) for x in row])))
        used.update(s.cores(dict(base=[species(x) for x in row])))
    cand=[t for t in known.values() if not used.intersection(s.cores(t))]
    rng=random.Random(SEED)
    rng.shuffle(cand)
    for t in cand:t['r']=roles(t)
    def take(kind):
        def suitable(t):
            r=t['r']
            return {'sustain':r['sustain']>=3,'setup':r['setup']>=3,'field':r['field']>=3,
                    'pivot':r['pivot']>=2,'tempo':r['tempo']>=1 or t['style']=='offense'}[kind]
        def priority(t):
            if kind=='sustain':return (int(t['style']=='balance'),t['r']['sustain'])
            if kind=='tempo':return (int(t['style']=='offense'),t['r']['tempo'])
            return (min(4,t['r'][kind]),)
        choice=max((t for t in cand if suitable(t) and not used.intersection(s.cores(t))),key=priority)
        used.update(s.cores(choice))
        return dict(id=choice['id'],role=kind,counts=choice['r'],style=choice['style'])
    baskets={k:[take(k) for _ in range(8)] for k in ('sustain','tempo','field','pivot','setup')}
    ks=list(baskets)
    groups=[(a,b) for a in ks for b in ks if a!=b]
    rng.shuffle(groups)
    jobs=[]
    for i,(a,b) in enumerate(groups):
        teams=[baskets[a].pop(),baskets[b].pop()]
        seed=[rng.randrange(65536) for _ in range(4)]
        for seat in (0,1):
            foes=list(FOES)
            rng.shuffle(foes)
            for foe in foes:
                k=f"e5g{i:02d}-{seat}-{foe}"
                order=list(ARMS[1:])
                rng.shuffle(order)
                jobs.append(dict(id=k,group=i,seat=seat,foe=foe,teams=teams,order=order,
                    spec=dict(id=k,seat=seat,seed=seed,packs=[known[t['id']]['pack'] for t in teams])))
    assert len(jobs)==N*6==len({j['id'] for j in jobs})
    return jobs

def register():
    if PIN.exists():return verify()
    a,b=sr.verify('experiment')
    assert a['source']==sr.verify('data-pin')[1]
    write(DEX,dex())
    cases=schedule()
    files=[DEX,EXCLUDE,sr.RUN/'experiment.json',sr.RUN/'data-pin.json',sr.s1.BASELINE,RELEASE/'judge.cjs',
           RELEASE/'app/player.py',RELEASE/'support/private_inputs.py',RELEASE/'pinned/registration.json',
           BLIND/'arena.py',BLIND/'external/kadabra4-policy_epoch_50.pt',TERMINAL/'particle.cjs']
    files+=[SRC/(k+'.py') for k in ('e5_plan','e5_memory','e5_play','e5_report','e5_control','s1_pairs','s1_play','s0_features','s0_collect','e3_play','lab','s1r_arena','s1r_foul')]
    rec=dict(jobs=cases,seed=SEED,parent=b,hashes={str(p):sha(p) for p in files},
       design='ref frozen RuinSight 1.0.0. A gap/plain B risk/plain C gap/target D risk/target. Once per trajectory, first ordinary S0 logit gap <=1.5 or public strategic alarm, shared backstop at first eligible turn >=24. No review if over. No future selection. One variable command then frozen policy. No updating or auto promotion.',
       budget='Two candidate slots plus actual frozen reference per gate, 4 unique public sheets, S0 and K replies, common seeds. Charge equal slots; reuse exact duplicates. No extra attempts on missing worlds. Real outcomes only against external players.',
       decision='Replace only on strict net gain >=1 in 4 paired returns and no net decline in either reply stratum. Equal-best proposals use S0 rank. Unavailable reviews hold frozen move. Censored official outcomes missing.',
       inference='D minus A primary. D minus frozen, B minus A, C minus A, D minus B, D minus C, averaged main effects and interaction. Both seats, equal opponents, complete roster group bootstrap 10000. Report separate external Kadabra4 and group leave-out sensitivity. No claim from coverage or search returns alone.')
    write(PIN,rec)
    return verify()

def verify():
    rec=read(PIN)
    assert len(rec['jobs'])==6*N
    for p,h in rec['hashes'].items():assert sha(Path(p))==h,p
    assert rec['parent']==sr.verify('experiment')[1]
    return rec,fingerprint(rec)

def ready():
    if sr.PAUSE.exists() or not (sr.RUN/'complete.json').is_file():return False
    if any(sr.busy(k) for k in ('manager','eval','labels','fit')):return False
    status=read(sr.RUN/'status.json')
    if not status['stopped'] or status['phase']!='已完成':return False
    assert status['roots']==452 and status['cases']==128
    result=sr.RUN/'result.json'
    assert read(sr.RUN/'complete.json')['result']==sha(result)
    summary=read(result)
    assert summary['study']==read(PIN)['parent']
    assert summary['frozen']==sha(sr.RUN/'frozen.json')
    assert set(summary['files'])=={j['id'] for j in sr.verify('data-pin')[0]['dev']}
    for k,h in summary['files'].items():assert sha(sr.dst('dev',k))==h
    return True
