"""Transport and one public branch on an old training seed only. Never creates an E5 result."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from e5_play import *
from player import NodePipe
import e5_play
def main():
    with scope(),ExitStack() as stack:
        spec=sr.s1.verify('league')[0]['league'][0]['spec']
        seat=spec['seat']
        print(now(),'start test',spec['id'],seat,flush=True)
        eng,svc=resources(stack)
        d=dex()
        opp=arena.Kadabra(eng.device,eng.preview)
        e5_play.CAP=1
        print(now(),'loaded',flush=True)
        prior={}
        for i in (0,1):
            sim=NodePipe(RELEASE/'judge.cjs')
            actor=Actor(eng,d,None if i==0 else change,prior)
            try:
                header=sim.ask(spec)
                players=[None,None]
                players[seat]=actor
                players[1-seat]=opp
                orders=[players[s].begin(spec,s,p) for s,p in enumerate(header['previews'])]
                sim.send(dict(orders=orders))
                frame=sim.receive()
                cmds={}
                for p in frame['packets']:
                    s=p['seat']
                    cmd,detail=players[s].turn(p)
                    cmds[str(s)]=cmd
                    if s==seat and i==0:
                        r=actor.roots[0]
                        prior[0]=dict(command=cmd,detail=detail,legal=p['legal'])
                        change=(0,next(c for c in r['ranked'] if c!=cmd))
                    elif s==seat:assert actor.applied and cmd==change[1]
                print(now(),'branch',i,cmds,flush=True)
                if i:assert prev[str(1-seat)]==cmds[str(1-seat)]
                prev=cmds
                sim.send(dict(batch=0,actions=cmds))
                sim.receive()
                actor.end(True)
                opp.end(True)
            finally:
                if sim.proc.poll() is None:sim.proc.terminate()
                sim.close()
        f=RUN/'fixture/old-training-view.json.gz'
        pairs.public_bank(eng,r,f)
        print(now(),'compatible sheets',len(read(f)['particles']),flush=True)
        trial=dict(r,choices=[prior[0]['command'],change[1]])
        g=pairs.pair(eng,*svc,trial,f,0)
        print(now(),'verified',len(g['rows']),[v['proof']['commands'] for v in g['rows']],flush=True)
if __name__=='__main__':main()
