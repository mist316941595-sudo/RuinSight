"""Replay saved terminal orders from disk in a fresh official referee. No model decisions."""
import json
import subprocess
import sys
from pathlib import Path
import e2_batch as b
from lab import TERMINAL, now, sha, read, write, fingerprint, environment

def replay(root):
    digest=fingerprint(read(root/'bridge-pin.json'))
    items=[]
    for f in sorted((root/'branches').glob('*.json.gz')):
        r=read(f)
        assert r['pin']==digest
        if r.get('technical'):continue
        j=r['job']
        src=root/'assessment'/(j['cid']+'.json.gz')
        assert sha(src)==read(root/'screen'/(j['cid']+'.json.gz'))['assessment_sha']
        msg={'op':'replay','path':str(src),'world':j['w'],'action':j['action']}
        msg.update({k:r[k] for k in ('view','sheet','seed','trace','reason','score')})
        items.append((f,r['proof'],json.dumps(msg,ensure_ascii=True)))
    audited={}
    if items:
        req=('\n'.join(v for f,r,v in items)+'\n').encode()
        proc=subprocess.run(['node',str(TERMINAL/'particle.cjs')],input=req,stdout=subprocess.PIPE,
                env=environment('independent-replay'),creationflags=subprocess.CREATE_NO_WINDOW,check=True)
        for (f,proof,_),line in zip(items,proc.stdout.splitlines(),strict=True):
            response=json.loads(line)
            if response.get('ok')!=proof:raise ValueError((f.name,proof,response))
            audited[f.name]=sha(f)
    summary=dict(at=now(),registration=digest,paths=len(items),commands=sum(p['commands'] for f,p,s in items),
        signature=fingerprint(audited),referee=sha(TERMINAL/'particle.cjs'))
    write(b.ROOT/('replayed-'+root.name+'.json'),summary)
    return summary

if __name__=='__main__':
    print(replay(b.ROOT if '--new' in sys.argv else b.FIRST))
