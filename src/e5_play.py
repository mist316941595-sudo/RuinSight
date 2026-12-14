"""Fork one real move per arm. Official judge and history verification for every distinct trajectory."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from copy import deepcopy
import numpy as np
from e5_plan import *
from e5_memory import Memory
from s0_features import Public
from s0_collect import conditional_prior
from s1r_arena import CoupledFoul
import s1_pairs as pairs
import s1_play

def select(anchor,ranked,slots,scores):
    def quality(c):
        d=[s-t for s,t in zip(scores[c],scores[anchor])]
        return sum(d) if min(sum(d[0::2]),sum(d[1::2]))>=0 else -1
    best=max(slots,key=lambda c:(quality(c),-ranked.index(c)))
    return best if quality(best)>=1 else anchor

def gates(gap,flags,turn,spent):
    return [k for k,condition in (('gap',gap<=1.5),('risk',bool(flags))) if k not in spent and (condition or turn>=CAP)]

def notice(actor,p,cmd,view,commands):
    from private_inputs import own_packet
    seat,h=actor.seat,actor.history
    clean=own_packet({k:p[k] for k in ('lines','req','legal','own','preview') if k in p},seat)
    n=len(h.prefix[seat])
    frame=dict(clean,seat=seat,game='e5public',id=n,arenaBatch=n)
    raw=[]
    def capture(module,args,output):raw.append(output[0,0].detach().float().cpu().numpy().copy())
    hook=actor.eng.actor.net.register_forward_hook(capture)
    try:row,=h.observe([frame])
    finally:hook.remove()
    assert row['node'].original_observation_sha==view
    assert np.allclose(raw[-1][:13],row['prior'],rtol=2e-5,atol=1e-7)
    mask,mass,peaks,_=conditional_prior(row)
    ok={k for k,v in mask.items() if v and k in commands}
    x=actor.public.encode(clean,raw[-1][13:],mass,peaks,ok)
    detail={}
    if int(x['kind'])==0 and int(x['mask'].sum())>=2 and cmd in ok:
        _,l,_=s1_play.evaluate(actor.eng,x)
        ix=[int(j) for j in np.argsort(-l,kind='stable') if x['mask'][j]]
        legal=clean['legal']
        ranked=[legal[i] for i in ix]
        assert set(ranked)<=ok
        gap=float(l[ix[0]]-l[ix[1]])
        turn=actor.public.turn
        assert turn==actor.memory.turn
        alert=actor.memory.decide(clean['req'],ranked,cmd)
        triggers=gates(gap,alert['flags'],turn,actor.spent)
        detail=dict(alert=alert,gap=gap,triggers=triggers)
        if triggers:
            actor.spent.update(triggers)
            actor.roots.append(dict(view_sha256=view,index=n,seat=seat,turn=turn,at=p['arenaBatch'],
                                     history=deepcopy(h.prefix[seat]),current=deepcopy(clean),anchor=cmd,
                                     ranked=ranked,**detail))
    h.commit(row,cmd,False)
    return detail

class Actor:
    def __init__(self,eng,dex,fork=None,previous=None):
        self.eng,self.ref,self.dex=eng,eng.champion,dex
        self.fork=fork
        self.prior=previous
        self.roots=[]
        self.spent=set()
        self.applied=False
    def begin(self,spec,seat,preview):
        self.seat=seat
        self.memory=Memory(seat,self.dex)
        if not self.fork:
            self.history=self.eng.new_history(seat)
            self.public=Public(seat)
        return self.ref.begin(spec,seat,preview)
    def turn(self,p):
        check()
        cmd,info=self.ref.turn(p)
        row,pending=self.ref.room.pending
        assert cmd==pending
        view=row['node'].original_observation_sha
        commands=set(row['node'].commands.values())
        info.update(view=view,original_final=cmd)
        self.memory.feed(p['lines'])
        b=p['arenaBatch']
        if not self.fork:
            info.update(notice(self,p,cmd,view,commands))
        elif b<=self.fork[0]:
            old=self.prior[b]
            assert old['detail']['view']==view and old['legal']==p['legal']
            cmd=old['command']
            if b==self.fork[0]:
                assert self.fork[1]!=cmd
                cmd=self.fork[1]
                self.applied=True
            assert cmd in commands and cmd in p['legal']
            self.ref.room.pending=(row,cmd)
        info.update(turn=self.memory.turn,failures=self.memory.invalid,repeats=self.memory.repeats)
        return cmd,info
    def end(self,finished):
        self.ref.end(finished)

def confirm(g):
    o,r=g['outcome'],g['replay']
    assert not o['fallbacks'] and o['score']==r['score'] and o['terminal_reason']==r['terminal']
    assert r['commands']==len(g['rows']) and all(v['command'] in v['legal'] for v in g['rows'])

def compare(g,branch,seat,fork):
    assert g['orders']==branch['orders']
    def prefix(m):
        return {(r['batch'],r['seat']):r for r in m['rows'] if r['batch']<=fork[0]}
    a,b=prefix(g),prefix(branch)
    assert a.keys()==b.keys() and (fork[0],seat) in a and (fork[0],1-seat) in a
    for k,x in a.items():
        y=b[k]
        assert x['legal']==y['legal']
        for key in ('view','history'):
            assert x['detail'].get(key)==y['detail'].get(key)
        if k==(fork[0],seat):
            assert x['command']!=y['command']==fork[1]
        else:
            assert x['command']==y['command'],'changed before intervention or different simultaneous opponent reply'

def evaluate_root(eng,svc,root,case,stamp):
    # Called only after the original trajectory ends. No judge, real opponent, score, or future in root.
    choices=list(dict.fromkeys([root['anchor']]+root['alert']['plain']+root['alert']['target']))
    assert len(choices)<=4 and set(choices)<=set(root['ranked'])
    player={k:root[k] for k in ('current','history','seat','view_sha256','turn','index')}
    player.update(id='own',choices=choices)
    digest=fingerprint([stamp,player])
    path=dst('banks',digest)
    record=dict(triggers=root['triggers'],at=root['at'],turn=root['turn'],view=root['view_sha256'],
                gap=root['gap'],alert=root['alert'],anchor=root['anchor'],ranked=root['ranked'],key=digest,
                picks={k:root['anchor'] for k in ('plain','target')},proof=[])
    tick('公开信念采样',case=case,turn=root['turn'])
    try:
        if not path.exists():pairs.public_bank(eng,player,path)
        bank=read(path)
        assert bank['player']['view_sha256']==player['view_sha256'] and len(set(i['sheetSha256'] for i in bank['particles']))==4
        record['bank']=sha(path)
        scores={c:[] for c in choices}
        for world in range(4):
            check()
            tick('配对续局到终局',case=case,turn=root['turn'],world=world+1)
            f=dst('proofs',digest+'-'+str(world))
            if not f.exists():
                pair=pairs.pair(eng,*svc,player,path,world)
                write(f,dict(pair,source=record['bank']))
            r=read(f)
            assert r['world']==world and r['source']==record['bank']
            assert [v['action'] for v in r['rows']]==choices
            enemy=str(1-root['seat'])
            for v in r['rows']:
                assert v['trace'][0][enemy]==r['rows'][0]['trace'][0][enemy]
                assert v['proof']['score']==v['score']
                if v['score'] is None:raise ValueError('censored terminal')
                scores[v['action']].append(v['score'])
            record['proof'].append(sha(f))
        record.update(scores=scores,picks={k:select(root['anchor'],root['ranked'],root['alert'][k],scores) for k in ('plain','target')})
    except (ValueError,KeyError,IndexError,RuntimeError) as ex:
        if any(x in str(ex).lower() for x in ('cuda','child closed','device','memory','broken pipe','winerror')):raise
        record['error']=repr(ex)[:320]
        traceback.print_exc()
    return record

def options(reviews):
    mapping=dict.fromkeys(ARMS)
    for r in reviews:
        for gate in r['triggers']:
            for arm,kind in zip(('A','C') if gate=='gap' else ('B','D'),('plain','target')):
                if r['picks'][kind]!=r['anchor']:mapping[arm]=(r['at'],r['picks'][kind])
    return mapping

def run_one(job,eng,foe,svc,dex,pin):
    k,s=job['id'],job['seat']
    def play(actor):
        players=[None,None]
        players[s]=actor
        players[1-s]=foe
        g=arena.match(players,job['spec'],overlap_rival=job['foe']=='foul')
        confirm(g)
        return g
    tick('冻结版实战与触发记录',case=k)
    actor=Actor(eng,dex)
    base=play(actor)
    # No actor history is open during public sampling. The engine can reuse its two auxiliary pages.
    assert len(actor.roots)<=2
    own={r['batch']:r for r in base['rows'] if r['seat']==s}
    reviews=[]
    for root in actor.roots:
        assert root['anchor']==own[root['at']]['command']
        reviews.append(evaluate_root(eng,svc,root,k,pin))
    mapping=options(reviews)
    games={'ref':base}
    routes={'ref':'ref'}
    shared={None:'ref'}
    errors={}
    for arm in job['order']:
        check()
        fork=mapping[arm]
        if fork not in shared:
            tick('实际改招后整局验证',case=k,arm=arm,batch=fork[0])
            alt=Actor(eng,dex,fork,own)
            try:
                g=play(alt)
                assert alt.applied
                compare(base,g,s,fork)
                games[arm]=g
                shared[fork]=arm
            except Exception as ex:
                if not recoverable(ex):raise
                traceback.print_exc()
                shared[fork]=None
                errors[arm]=repr(ex)[:320]
        routes[arm]=shared[fork]
    return dict(games=games,routes=routes,errors=errors,reviews=reviews)

def recoverable(ex):
    return s1_play.known_error(ex) or any(s in str(ex).lower() for s in
        ('public-state tracking failed','without exercising the frozen search','kadabra4 has no legal model action'))

def resources(stack):
    from foul_worker import historical
    import expert_public_particles as sampler
    from unittest.mock import patch
    stack.enter_context(patch.object(pairs,'check',check))
    eng=s1_play.Engine(stack)
    sampler.initialize(eng.P.native.bank)
    io=historical()
    svc=tuple(stack.enter_context(io.Process(['node',str(TERMINAL/'particle.cjs')])) for _ in range(2))+(io,)
    return eng,svc

def evaluate():
    with scope(),lock('worker') as free,ExitStack() as stack:
        assert free and ready()
        rec,pin=verify()
        key=sha(sr.RUN/'result.json')
        tick('加载冻结版、S₀ 与裁判')
        dex=read(DEX)
        eng,svc=resources(stack)
        opponents={}
        failure=0
        missing=0
        for job in rec['jobs']:
            check()
            path=dst('games',job['id'])
            if path.exists():
                old=read(path)
                assert old['pin']==pin and old['job']==job and old['parent']==key
                continue
            name=job['foe']
            if name not in opponents:
                if name=='k':opponents[name]=s1_play.Fast(eng,'k')
                elif name=='foul':
                    opponents[name]=CoupledFoul()
                    stack.callback(opponents[name].external.close)
                else:opponents[name]=arena.Kadabra(eng.device,eng.preview)
            t=time.monotonic()
            try:
                r=run_one(job,eng,opponents[name],svc,dex,pin)
                failure=0
            except Exception as ex:
                if not recoverable(ex):raise
                traceback.print_exc()
                r=dict(games={},routes=dict.fromkeys(ARMS),errors=dict(ref=repr(ex)[:320]),reviews=[])
                failure+=1
            for v in r['reviews']:
                missing=missing+1 if 'error' in v else 0
            write(path,dict(r,pin=pin,job=job,parent=key,at=now(),wall=time.monotonic()-t))
            print(now(),job['id'],r['routes'],r['errors'],flush=True)
            if failure>=3 or missing>=8:raise RuntimeError('连续无有效样本，已保护现场')
        tick('全部实战结束')
if __name__=='__main__':
    try:evaluate()
    except lab.Pause:sys.exit(75)
